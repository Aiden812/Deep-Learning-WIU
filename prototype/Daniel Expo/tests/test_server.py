"""Accounts, history, costs, questions and access rules, against the real server.py.

The models aren't loaded: prototype/Daniel/server.py is replaced by a small stand-in.
Run from anywhere:  python -m unittest discover -s "prototype/Daniel Expo/tests" -p "test_*.py"
"""

import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
import zipfile
from pathlib import Path

from PIL import Image

APP = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="smilecheck-test-"))
os.environ["PROTO_USERDATA"] = str(TMP)
os.environ["LLM_PROVIDER"] = "none"  # never call an outside AI service from a test
os.environ.pop("PROTO_RECON_DEMO", None)


def load_server():
    from fastapi import File, UploadFile

    real = importlib.util.spec_from_file_location

    def health():
        return {"ok": True}

    def meta():
        return {"task": "binary", "recon": False}

    async def predict(files: list[UploadFile] = File(...)):
        return {"files": len(files)}

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.health, module.meta, module.predict, module.RECON_META = health, meta, predict, None

    def fake(name, location=None, **kw):
        if name == "smilecheck_proto":
            return importlib.util.spec_from_loader(name, Loader())
        return real(name, location, **kw)

    importlib.util.spec_from_file_location = fake
    try:
        spec = real("smilecheck_expo_server", APP / "server.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        importlib.util.spec_from_file_location = real


server = load_server()
accounts, history = sys.modules["accounts"], sys.modules["history"]
from fastapi.testclient import TestClient  # noqa: E402

PASSWORD = "correct horse"
_n = 0


def jpeg(size=(2400, 1200), gps=True) -> bytes:
    im, buf, exif = Image.new("RGB", size, "#caa"), io.BytesIO(), Image.Exif()
    exif[0x010F] = "SecretCameraMaker"
    if gps:
        exif.get_ifd(0x8825)[1] = "N"
    im.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


class ServerTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def setUp(self):
        accounts._failures.clear()
        self.c = TestClient(server.app)

    def account(self):
        global _n
        _n += 1
        email = f"user{_n}@example.com"
        r = self.c.post("/api/auth/sign-up", json={"name": "Mei Lin", "email": email, "password": PASSWORD})
        self.assertEqual(r.status_code, 200, r.text)
        return email, {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["recovery_code"]

    def save(self, h, key="calculus", client_id="client-0001", **over):
        data = {"record": json.dumps({"key": key, "kicker": "Looks most like"}), "client_id": client_id, "consent": "yes"} | over
        return self.c.post("/api/history", headers=h, data=data, files={"photo": ("x.jpg", jpeg(), "image/jpeg")})

    # ---------------------------------------------------------- access
    def test_everything_private_needs_sign_in(self):
        for method, path in [("POST", "/api/predict"), ("POST", "/api/estimate"), ("POST", "/api/ask"), ("GET", "/api/ask/suggestions"),
                             ("GET", "/api/history"), ("GET", "/api/me"), ("POST", "/api/me/export"), ("POST", "/api/recon"),
                             ("GET", "/api/recon/abc/status"), ("DELETE", "/api/history")]:
            self.assertEqual(self.c.request(method, path).status_code, 401, path)
        self.assertEqual(self.c.get("/api/health").status_code, 200)
        self.assertEqual(self.c.get("/api/meta").json()["features"], {"cost": True, "ask": True})
        self.assertEqual(self.c.get("/recon-demo/sample").status_code, 404)

    def test_401_carries_cors_headers(self):
        r = self.c.get("/api/me", headers={"Origin": "http://localhost:8081"})
        self.assertEqual((r.status_code, r.headers.get("access-control-allow-origin")), (401, "http://localhost:8081"))
        r = self.c.options("/api/history/x", headers={"Origin": "http://localhost:8081", "Access-Control-Request-Method": "DELETE",
                                                      "Access-Control-Request-Headers": "authorization"})
        self.assertEqual(r.status_code, 200)

    def test_predict_works_when_signed_in(self):
        _, h, _ = self.account()
        r = self.c.post("/api/predict", headers=h, files=[("files", ("a.jpg", jpeg(), "image/jpeg"))])
        self.assertEqual(r.json(), {"files": 1})

    # ---------------------------------------------------------- accounts
    def test_sign_up_validation_and_duplicates(self):
        email, _, _ = self.account()
        up = lambda **k: self.c.post("/api/auth/sign-up", json={"name": "A", "email": "new@example.com", "password": PASSWORD} | k).status_code  # noqa: E731
        self.assertEqual(up(email="nope"), 400)
        self.assertEqual(up(password="short"), 400)
        self.assertEqual(up(name="   "), 400)
        self.assertEqual(up(email=email.upper()), 409)

    def test_sign_in_and_out(self):
        email, _, _ = self.account()
        r = self.c.post("/api/auth/sign-in", json={"email": f" {email.upper()} ", "password": PASSWORD})
        h = {"Authorization": f"Bearer {r.json()['token']}"}
        self.assertEqual(self.c.get("/api/me", headers=h).json()["email"], email)
        self.c.post("/api/auth/sign-out", headers=h)
        self.assertEqual(self.c.get("/api/me", headers=h).status_code, 401)

    def test_secrets_are_not_stored(self):
        email, h, code = self.account()
        raw = (TMP / "smilecheck.db").read_bytes()
        for secret in (PASSWORD, h["Authorization"].split()[1], code):
            self.assertNotIn(secret.encode(), raw)

    def test_failed_sign_ins_are_slowed(self):
        email, _, _ = self.account()
        bad = [self.c.post("/api/auth/sign-in", json={"email": email, "password": "wrong password"}).status_code for _ in range(6)]
        self.assertEqual(bad, [401] * 5 + [429])
        r = self.c.post("/api/auth/sign-in", json={"email": email, "password": PASSWORD})
        self.assertEqual(r.status_code, 429)
        self.assertIn("retry-after", r.headers)

    def test_expired_session(self):
        _, h, _ = self.account()
        with accounts.db() as con:
            con.execute("UPDATE sessions SET expires_at = ? WHERE token_hash = ?",
                        (time.time() - 1, accounts._sha(h["Authorization"].split()[1])))
        self.assertEqual(self.c.get("/api/me", headers=h).status_code, 401)

    def test_recovery_code_works_once(self):
        email, old, code = self.account()
        body = {"email": email, "code": code.lower().replace("-", " "), "password": "a new password"}
        r = self.c.post("/api/auth/recover", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotEqual(r.json()["recovery_code"], code)
        self.assertEqual(self.c.get("/api/me", headers=old).status_code, 401)
        self.assertEqual(self.c.post("/api/auth/recover", json=body).status_code, 401)
        self.assertEqual(self.c.post("/api/auth/sign-in", json={"email": email, "password": "a new password"}).status_code, 200)

    def test_profile_and_password(self):
        email, h, _ = self.account()
        r = self.c.patch("/api/me", headers=h, json={"name": "New Name", "prefs": {"tier": "blue"}})
        self.assertEqual((r.json()["name"], r.json()["prefs"]), ("New Name", {"tier": "blue"}))
        self.assertEqual(self.c.patch("/api/me", headers=h, json={"prefs": {"tier": "gold"}}).status_code, 400)
        other = {"Authorization": "Bearer " + self.c.post("/api/auth/sign-in", json={"email": email, "password": PASSWORD}).json()["token"]}
        self.assertEqual(self.c.post("/api/me/password", headers=h, json={"current": "nope nope", "password": "another one"}).status_code, 403)
        self.assertEqual(self.c.post("/api/me/password", headers=h, json={"current": PASSWORD, "password": "another one"}).status_code, 200)
        self.assertEqual(self.c.get("/api/me", headers=h).status_code, 200)
        self.assertEqual(self.c.get("/api/me", headers=other).status_code, 401)

    # ---------------------------------------------------------- history
    def test_save_and_read_back(self):
        _, h, _ = self.account()
        saved = self.save(h).json()
        self.assertTrue(saved["has_photo"])
        self.assertEqual(self.c.get("/api/history", headers=h).json()["screenings"], [saved])
        photo = self.c.get(f"/api/history/{saved['id']}/photo", headers=h)
        im = Image.open(io.BytesIO(photo.content))
        self.assertEqual(im.size, (1280, 640))
        self.assertEqual(len(im.getexif()), 0)
        self.assertNotIn(b"SecretCameraMaker", photo.content)
        self.assertEqual(self.save(h).json()["id"], saved["id"], "a retry must not save twice")

    def test_save_rules(self):
        _, h, _ = self.account()
        self.assertEqual(self.save(h, consent="").status_code, 400)
        self.assertEqual(self.save(h, key="cancer").status_code, 400)
        self.assertEqual(self.save(h, record=json.dumps({"key": "caries", "demo": True})).status_code, 400)
        self.assertEqual(self.save(h, record="[" * 5000).status_code, 400)
        r = self.c.post("/api/history", headers=h, data={"record": '{"key":"caries"}', "client_id": "client-0002", "consent": "yes"},
                        files={"photo": ("x.jpg", b"not a photo", "image/jpeg")})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.c.get("/api/history", headers=h).json()["screenings"], [])

    def test_people_cannot_reach_each_other(self):
        _, mine, _ = self.account()
        _, other, _ = self.account()
        sid = self.save(mine).json()["id"]
        for method, path in [("GET", ""), ("GET", "/photo"), ("DELETE", "")]:
            self.assertEqual(self.c.request(method, f"/api/history/{sid}{path}", headers=other).status_code, 404)
        self.assertEqual(self.c.delete("/api/history", headers=other).json(), {"deleted": 0})
        self.assertEqual(self.c.get(f"/api/history/{sid}/photo", headers=mine).status_code, 200)

    def test_delete_one_and_all(self):
        _, h, _ = self.account()
        a, b = self.save(h).json()["id"], self.save(h, client_id="client-0002").json()["id"]
        folder = next((TMP / "photos").glob(f"*/{a}.jpg")).parent
        self.assertEqual(self.c.delete(f"/api/history/{a}", headers=h).status_code, 200)
        self.assertEqual([p.stem for p in folder.iterdir()], [b])
        self.assertEqual(self.c.delete("/api/history", headers=h).json(), {"deleted": 1})
        self.assertFalse(folder.exists())

    def test_delete_account(self):
        email, h, _ = self.account()
        sid = self.save(h).json()["id"]
        self.assertEqual(self.c.post("/api/me/delete", headers=h, json={"password": "wrong password"}).status_code, 403)
        self.assertEqual(self.c.post("/api/me/delete", headers=h, json={"password": PASSWORD}).status_code, 200)
        self.assertEqual(self.c.get("/api/me", headers=h).status_code, 401)
        self.assertEqual(list((TMP / "photos").glob(f"*/{sid}.jpg")), [])
        with accounts.db() as con:
            self.assertEqual(con.execute("SELECT COUNT(*) FROM screenings WHERE id = ?", (sid,)).fetchone()[0], 0)

    def test_export_link_works_once(self):
        _, h, _ = self.account()
        sid = self.save(h).json()["id"]
        url = self.c.post("/api/me/export", headers=h).json()["url"]
        z = zipfile.ZipFile(io.BytesIO(self.c.get(url).content))
        self.assertEqual(sorted(z.namelist()), [f"photos/{sid}.jpg", "smilecheck.json"])
        self.assertNotIn("password", z.read("smilecheck.json").decode())
        self.assertEqual(self.c.get(url).status_code, 404)

    # ---------------------------------------------------------- costs and questions
    def test_estimate(self):
        _, h, _ = self.account()
        est = lambda **k: self.c.post("/api/estimate", headers=h, json={"condition": "calculus"} | k)  # noqa: E731
        self.assertLess(est(tier="blue").json()["likely"]["total"]["pay_min"], est().json()["likely"]["total"]["pay_min"])
        for key in history.CONDITIONS:
            self.assertEqual(est(condition=key).status_code, 200, key)
        self.assertTrue(est(condition="check").json()["routine_visit"])
        self.assertEqual(est(condition="nonsense").status_code, 400)

    def test_ask(self):
        _, h, _ = self.account()
        ask = lambda q: self.c.post("/api/ask", headers=h, json={"question": q, "condition": "calculus"}).json()  # noqa: E731
        good = ask("Can I remove tartar at home?")
        self.assertEqual(good["route"], "answer")
        self.assertTrue(good["citations"])
        self.assertEqual(ask("My face is swollen and I can't breathe")["route"], "emergency")
        self.assertIn("cost", ask("How much does a cleaning cost?"))
        self.assertEqual(self.c.get("/api/ask/suggestions?condition=calculus", headers=h).json()["uses_ai"], False)


if __name__ == "__main__":
    unittest.main()
