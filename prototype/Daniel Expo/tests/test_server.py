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
os.environ["SMILECHECK_AI_KEY"] = ""
os.environ["LLM_PROVIDER"] = "none"  # never call an outside AI service from a test
os.environ.pop("PROTO_RECON_DEMO", None)
os.environ["RECON_JOBS"] = str(TMP / "recon")  # never touch the real 3D builds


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

    def consent(self, h, version=None, **choice):
        return self.c.post("/api/me/consent", headers=h, json={"version": version or accounts.CONSENT_VERSION} | choice)

    def account(self, save=True):
        global _n
        _n += 1
        email = f"user{_n}@example.com"
        r = self.c.post("/api/auth/sign-up", json={"name": "Mei Lin", "email": email, "password": PASSWORD,
                                                       "terms": accounts.CONSENT_VERSION})
        self.assertEqual(r.status_code, 200, r.text)
        if save:
            self.consent({"Authorization": f"Bearer {r.json()['token']}"}, history=True)
        return email, {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["recovery_code"]

    def save(self, h, key="calculus", client_id="client-0001", **over):
        data = {"record": json.dumps({"key": key, "kicker": "Looks most like"}), "client_id": client_id} | over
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
        up = lambda **k: self.c.post("/api/auth/sign-up", json={"name": "A", "email": "new@example.com", "password": PASSWORD, "terms": accounts.CONSENT_VERSION} | k).status_code  # noqa: E731
        self.assertEqual(up(email="nope"), 400)
        self.assertEqual(up(password="short"), 400)
        self.assertEqual(up(name="   "), 400)
        self.assertEqual((up(terms=""), up(terms="old")), (400, 409))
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

    # ---------------------------------------------------------- consent
    def test_sign_up_covers_checks_until_withdrawn(self):
        _, h, _ = self.account(save=False)
        check = lambda: self.c.post("/api/predict", headers=h, files=[("files", ("a.jpg", jpeg(), "image/jpeg"))]).status_code  # noqa: E731
        me = lambda: self.c.get("/api/me", headers=h).json()["consent"]  # noqa: E731
        self.assertEqual([check(), check()], [200, 200])
        self.assertEqual((me()["check"], me()["history"]), (True, False))
        self.consent(h, check=False)
        self.assertEqual(me(), {"check": False, "check_at": None, "history": False, "history_asked": False})
        self.assertEqual(check(), 403)
        self.assertEqual(self.consent(h, history=True).status_code, 400)
        self.assertEqual(self.consent(h, version="old", check=True).status_code, 409)
        self.assertEqual(self.consent(h, check=True).status_code, 200)
        self.assertEqual(check(), 200)
        self.consent(h, history=True)
        self.assertEqual(self.consent(h, version="old", check=False).status_code, 200, "withdrawing must always work")
        self.assertEqual((check(), me()["history"]), (403, False))

    def test_save_question_is_asked_once(self):
        for answer in (True, False):
            _, h, _ = self.account(save=False)
            asked = lambda: self.c.get("/api/me", headers=h).json()["consent"]["history_asked"]  # noqa: E731
            self.assertFalse(asked())
            self.assertEqual(self.consent(h, history=answer).json()["consent"]["history"], answer)
            self.assertTrue(asked())

    def test_saving_is_optional(self):
        _, h, _ = self.account(save=False)
        self.assertEqual(self.save(h).status_code, 403)
        self.assertEqual(self.save(h, save_once="yes").status_code, 200)
        self.assertEqual(self.save(h, client_id="client-0002").status_code, 403, "saving one result isn't saving them all")
        self.consent(h, history=True)
        self.assertEqual(self.save(h, client_id="client-0002").status_code, 200)
        self.consent(h, history=False)
        self.assertEqual(self.save(h, client_id="client-0003").status_code, 403)
        self.assertEqual(len(self.c.get("/api/history", headers=h).json()["screenings"]), 2)

    def test_new_wording_asks_again(self):
        from unittest.mock import patch
        _, h, _ = self.account()
        with patch.object(accounts, "CONSENT_VERSION", "later"):
            self.assertFalse(self.c.get("/api/me", headers=h).json()["consent"]["check"])
        app = (APP / "src/components/Consent.tsx").read_text(encoding="utf-8")
        self.assertIn(f'CONSENT_VERSION = "{accounts.CONSENT_VERSION}"', app)

    def test_consent_changes_are_recorded(self):
        _, h, _ = self.account()
        self.consent(h, check=True)  # no change, so no new row
        self.consent(h, check=False)
        z = zipfile.ZipFile(io.BytesIO(self.c.get(self.c.post("/api/me/export", headers=h).json()["url"]).content))
        log = json.loads(z.read("smilecheck.json"))["consents"]
        self.assertEqual([(c["kind"], c["agreed"]) for c in log], [("check", True), ("history", True), ("check", False), ("history", False)])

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

    TRACK = {"kind": "video", "label": "Video", "shown": True, "video": {"w": 4, "h": 3, "start": 0.5, "frames": [{"t": 0.5, "boxes": []}]}}

    @staticmethod
    def mp4() -> bytes:
        """The boxes of a phone's MP4, with where it was filmed in both places phones put it."""
        box = lambda kind, body: (8 + len(body)).to_bytes(4, "big") + kind + body  # noqa: E731
        trak = box(b"trak", box(b"tkhd", b"rotation") + box(b"udta", b"+1.3521+103.8198/"))
        moov = box(b"moov", box(b"mvhd", b"length") + trak + box(b"udta", b"+1.3521+103.8198/") + box(b"meta", b"+1.3521+103.8198/"))
        return box(b"ftyp", b"isom") + moov + box(b"mdat", b"the pictures, udta and all")

    def send_video(self, h, sid, n=0, name="clip.mp4", data=None, track=None):
        return self.c.post(f"/api/history/{sid}/media/{n}", headers=h, data={"track": json.dumps(track or self.TRACK)},
                           files={"file": (name, self.mp4() if data is None else data, "video/mp4")})

    def test_saved_video(self):
        _, h, _ = self.account()
        saved = self.save(h).json()
        self.assertEqual(saved["media"], [])
        long = self.TRACK | {"note": "x" * 2_000_000}  # past the usual 1 MB for a text field
        self.assertEqual(self.send_video(h, saved["id"], track=long).json()["media"], [0])
        self.assertEqual(self.send_video(h, saved["id"], name="clip.MOV").json()["media"], [0], "a retry replaces it")
        self.assertEqual(self.c.get("/api/history", headers=h).json()["screenings"][0]["media"], [0])
        url = f"/api/history/{saved['id']}/media/0"
        self.assertEqual(self.c.get(url + "/track", headers=h).json(), self.TRACK)
        r = self.c.get(url, headers=h)
        self.assertEqual(r.headers["content-type"], "video/quicktime")
        self.assertEqual(len(r.content), len(self.mp4()), "offsets into the file must stay right")
        self.assertNotIn(b"103.8198", r.content)
        for part in (b"rotation", b"length", b"the pictures, udta and all"):
            self.assertIn(part, r.content)
        self.assertEqual(self.c.get(url, headers=h | {"Range": "bytes=0-3"}).status_code, 206)
        z = zipfile.ZipFile(io.BytesIO(self.c.get(self.c.post("/api/me/export", headers=h).json()["url"]).content))
        self.assertIn(f"media/{saved['id']}-0.mov", z.namelist())

    def test_saved_photos(self):
        import base64
        _, h, _ = self.account()
        sid = self.save(h).json()["id"]
        track = {"kind": "image", "label": "Photo 2", "shown": False, "skipped": "It's too dark."}
        self.assertEqual(self.send_video(h, sid, n=1, name="x.png", data=jpeg(), track=track).json()["media"], [1])
        r = self.c.post(f"/api/history/{sid}/media/0", headers=h, data={
            "track": json.dumps(track), "data": "data:image/jpeg;base64," + base64.b64encode(jpeg((720, 360))).decode()})
        self.assertEqual(r.json()["media"], [0, 1])
        for n, size in ((0, (720, 360)), (1, (1280, 640))):
            photo = self.c.get(f"/api/history/{sid}/media/{n}", headers=h)
            self.assertEqual(photo.headers["content-type"], "image/jpeg")
            self.assertEqual(Image.open(io.BytesIO(photo.content)).size, size)
            self.assertNotIn(b"SecretCameraMaker", photo.content)
        self.assertEqual(self.c.get(f"/api/history/{sid}/media/1/track", headers=h).json(), track)
        self.assertEqual(self.send_video(h, sid, n=2, data=b"not a photo", track=track).status_code, 400)
        self.assertEqual(self.c.post(f"/api/history/{sid}/media/2", headers=h, data={"track": json.dumps(track)}).status_code, 400)

    def test_saved_video_rules(self):
        _, h, _ = self.account()
        _, other, _ = self.account()
        sid = self.save(h).json()["id"]
        self.assertEqual(self.send_video(other, sid).status_code, 404)
        self.assertEqual(self.send_video(h, sid, name="page.html").status_code, 400)
        self.assertEqual(self.send_video(h, sid, data=b"").status_code, 400)
        self.assertEqual(self.send_video(h, sid, n=history.MAX_MEDIA).status_code, 400)
        self.assertEqual(self.send_video(h, sid, track=[1]).status_code, 400)
        self.assertEqual(self.send_video(h, sid, data=b"not really an mp4").status_code, 200, "odd files are kept as they are")
        for path in ("", "/track"):
            self.assertEqual(self.c.get(f"/api/history/{sid}/media/0{path}", headers=other).status_code, 404)
        self.assertEqual(self.c.get(f"/api/history/{sid}/media/0").status_code, 401)

    def test_videos_are_deleted_with_their_screening(self):
        for path, body in [("DELETE one", None), ("DELETE all", None), ("account", {"password": PASSWORD})]:
            _, h, _ = self.account()
            sid = self.save(h).json()["id"]
            self.send_video(h, sid)
            folder = next((TMP / "media").glob(f"*/{sid}"))
            if body:
                self.c.post("/api/me/delete", headers=h, json=body)
            else:
                self.c.delete(f"/api/history/{sid}" if path == "DELETE one" else "/api/history", headers=h)
            self.assertFalse(folder.exists(), path)

    # ---------------------------------------------------------- 3D views
    def recon_on(self):
        """3D views on, with a stand-in for the service that queues builds without running them."""
        def start_from(video, fast=False):
            job = history.jobs.new_job()
            (job / "video.mp4").write_bytes(video.read_bytes())
            history.jobs.write_meta(job, status="queued", queued_at=time.time(), fast=fast)
            return job.name
        history.recon = types.SimpleNamespace(start_from=start_from)
        self.addCleanup(setattr, history, "recon", None)

    def job(self, status="done", age=0):
        job = history.jobs.new_job()
        (job / "video.mp4").write_bytes(b"video")
        (job / "out" / "mesh.glb").write_bytes(b"model")
        (job / "out" / "boxes.json").write_text("{}")
        history.jobs.write_meta(job, status=status, queued_at=time.time() - age)
        return job

    def link(self, h, sid, job, name="clip.mp4"):
        return self.c.post(f"/api/history/{sid}/models", headers=h, json={"job_id": job.name, "name": name})

    def test_saved_3d_view(self):
        self.recon_on()
        _, h, _ = self.account()
        _, other, _ = self.account()
        sid, second, theirs = self.save(h).json()["id"], self.save(h, client_id="client-0002").json()["id"], self.save(other).json()["id"]
        job = self.job(age=9999)
        self.assertEqual(self.link(h, sid, job).json()["models"], [{"job": job.name, "name": "clip.mp4"}])
        self.assertEqual(self.link(h, sid, job).status_code, 200)  # a retry
        self.assertEqual(self.link(h, second, job).status_code, 409)
        self.assertEqual(self.link(other, theirs, job).status_code, 409)
        self.assertEqual(self.link(other, sid, job).status_code, 404)
        self.assertEqual(self.c.post(f"/api/history/{sid}/models", headers=h, json={"job_id": "../../photos"}).status_code, 422)
        z = zipfile.ZipFile(io.BytesIO(self.c.get(self.c.post("/api/me/export", headers=h).json()["url"]).content))
        self.assertEqual(z.read(f"models/{sid}-{job.name}.glb"), b"model")
        # The clean-up keeps it and drops one nobody saved.
        loose = self.job(age=9998)
        history.jobs.gc_jobs(keep=0)
        self.assertFalse(loose.exists())
        self.assertTrue((job / "out" / "mesh.glb").is_file() and (job / "out" / "boxes.json").is_file())
        self.assertFalse((job / "video.mp4").exists())
        self.c.delete(f"/api/history/{second}", headers=h)
        self.assertTrue(job.exists())
        self.c.delete(f"/api/history/{sid}", headers=h)
        self.assertFalse(job.exists())

    def test_3d_views_go_with_history_and_account(self):
        self.recon_on()
        for method, path, body in (("DELETE", "/api/history", None), ("POST", "/api/me/delete", {"password": PASSWORD})):
            _, h, _ = self.account()
            sid = self.save(h).json()["id"]
            done, busy = self.job(), self.job("running")
            for job in (done, busy):
                self.assertEqual(self.link(h, sid, job).status_code, 200)
            history.recon = None  # also while 3D views are off
            self.assertEqual(self.c.request(method, path, headers=h, json=body).status_code, 200)
            self.recon_on()
            self.assertFalse(done.exists())
            self.assertTrue(busy.exists())  # the worker is still writing there
            self.assertIsNone(history.jobs.job_dir(busy.name))

    def test_3d_view_from_a_saved_video(self):
        _, h, _ = self.account()
        sid = self.save(h).json()["id"]
        self.send_video(h, sid, name="clip.mp4", data=self.mp4())
        build = lambda: self.c.post(f"/api/history/{sid}/models/build", headers=h)  # noqa: E731
        self.assertEqual(build().status_code, 503)
        self.recon_on()
        first = build().json()["models"]
        self.assertEqual(len(first), 1)
        self.assertEqual(build().json()["models"], first)  # not twice
        self.assertFalse(history.jobs.read_meta(history.jobs.job_dir(first[0]["job"]))["fast"])
        again = self.save(h, client_id="client-0002").json()["id"]
        self.send_video(h, again, name="clip.mp4", data=self.mp4())
        self.assertEqual(self.c.post(f"/api/history/{again}/models/build?method=slow", headers=h).status_code, 422)
        fast = self.c.post(f"/api/history/{again}/models/build?method=fast", headers=h).json()["models"][0]["job"]
        self.assertTrue(history.jobs.read_meta(history.jobs.job_dir(fast))["fast"])
        self.assertTrue((history.jobs.job_dir(first[0]["job"]) / history.jobs.KEEP).exists())

    def test_save_rules(self):
        _, h, _ = self.account()
        self.assertEqual(self.save(h, key="cancer").status_code, 400)
        self.assertEqual(self.save(h, record=json.dumps({"key": "caries", "demo": True})).status_code, 400)
        self.assertEqual(self.save(h, record="[" * 5000).status_code, 400)
        r = self.c.post("/api/history", headers=h, data={"record": '{"key":"caries"}', "client_id": "client-0002"},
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

    def test_chat(self):
        from unittest.mock import patch
        _, h, _ = self.account()
        turn = {"question": "Can I remove tartar at home? Call 91234567", "answer": "Ask about scaling."}
        with patch.dict(os.environ, SMILECHECK_AI_KEY="test"), patch("requests.post") as post:
            post.return_value.json.return_value = {"choices": [{"message": {"content": "<think>private</think>Ask a dentist about scaling. [1]"}}]}
            body = {"question": "Will it hurt?", "history": [turn]}
            result = self.c.post("/api/ask", headers=h, json=body).json()
            self.assertEqual(result["mode"], "llm")
            self.assertNotIn("private", result["answer"])
            self.assertEqual(post.call_args.args[0], "http://192.168.1.148:8080/v1/chat/completions")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["reasoning_effort"], "medium")
            self.assertEqual(payload["model"], "qwen3.8-flash-next-uncensored-radiance")
            self.assertIn("remove tartar", str(payload))
            self.assertNotIn("91234567", str(payload))
            post.side_effect = TimeoutError()
            self.assertEqual(self.c.post("/api/ask", headers=h, json=body).json()["mode"], "extractive")
            self.assertEqual(self.c.post("/api/ask", headers=h, json={"question": "I can't breathe"}).json()["route"], "emergency")
            self.assertEqual(post.call_count, 3)

    def test_greeting(self):
        from unittest.mock import patch
        _, h, _ = self.account()
        body = {"question": "hi", "condition": "discolouration"}
        send = lambda: self.c.post("/api/ask", headers=h, json=body).json()
        self.assertIn("tooth staining", send()["answer"])
        with patch.dict(os.environ, SMILECHECK_AI_KEY="test"), patch("requests.post") as post:
            post.return_value.json.return_value = {"choices": [{"message": {"content": "Hello! How can I help?"}}]}
            self.assertEqual(send()["mode"], "llm")
            self.assertIn("tooth staining", str(post.call_args.kwargs["json"]))
            body["question"] = "Hi, I can't breathe"
            post.return_value.json.return_value = {"choices": [{"message": {"content": "[EMERGENCY] Call 995 now."}}]}
            self.assertEqual(send()["route"], "emergency")
            self.assertEqual(post.call_count, 2)

    def test_off_topic_after_greeting(self):
        from unittest.mock import patch
        _, h, _ = self.account()
        body = {"question": "explain how cpus work", "condition": "discolouration",
                "history": [{"question": "hi", "answer": "Hi! Ask me about tooth staining."}]}
        with patch.dict(os.environ, SMILECHECK_AI_KEY="test"), patch("requests.post") as post:
            send = lambda: self.c.post("/api/ask", headers=h, json=body).json()
            for reply in ["I'm better with teeth than chips!", "Still curious about processors? I stick to dental care."]:
                post.return_value.json.return_value = {"choices": [{"message": {"content": reply}}]}
                result = send()
                self.assertEqual(result["mode"], "llm")
                self.assertEqual(result["answer"], reply)
                self.assertIn(body["history"][-1]["answer"], str(post.call_args.kwargs["json"]))
                body["history"].append({"question": body["question"], "answer": reply})
            body["question"] = "Can you diagnose me?"
            post.return_value.json.return_value = {"choices": [{"message": {"content": "I cannot diagnose you or suggest a dose."}}]}
            self.assertEqual(send()["answer"], "I cannot diagnose you or suggest a dose.")
            prompts = [call.kwargs["json"]["messages"][0] for call in post.call_args_list]
            self.assertEqual(len(prompts), 3)
            self.assertTrue(all(prompt == prompts[0] for prompt in prompts))
            post.side_effect = TimeoutError()
            body["question"] = "Explain how CPUs work"
            self.assertIn("Can a cleaning remove stains?", send()["answer"])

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
