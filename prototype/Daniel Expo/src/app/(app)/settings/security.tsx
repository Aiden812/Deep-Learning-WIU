import { useRouter } from "expo-router";
import { useState } from "react";
import { api, errorText } from "../../../api";
import { MIN_PASSWORD } from "../../../components/AuthPage";
import { CodeCard } from "../../../components/CodeCard";
import { Confirm, Field, Message } from "../../../components/forms";
import { Page } from "../../../components/Shell";
import { Btn, Card, CardTitle, T } from "../../../components/ui";
import { C } from "../../../theme";

export default function Security() {
  const router = useRouter();
  const [current, setCurrent] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ tone: "good" | "error"; text: string } | null>(null);
  const [asking, setAsking] = useState(false);
  const [code, setCode] = useState<string | null>(null);

  const change = async () => {
    if (busy) return;
    if (!current) return setNote({ tone: "error", text: "Enter your current password." });
    if (password.length < MIN_PASSWORD) return setNote({ tone: "error", text: `Use a new password of at least ${MIN_PASSWORD} characters.` });
    setBusy(true);
    try {
      await api("POST", "/api/me/password", { current, password });
      setCurrent("");
      setPassword("");
      setNote({ tone: "good", text: "Password changed. Your other devices have been signed out." });
    } catch (e) {
      setNote({ tone: "error", text: errorText(e) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <Page title="Password and recovery" width={560} back={() => (router.canGoBack() ? router.back() : router.replace("/account"))}>
      {(layout) => (
        <>
          <Card narrow={layout.narrow} style={{ gap: 18 }}>
            <CardTitle>Change your password</CardTitle>
            <Field label="Current password" secret value={current} onChangeText={setCurrent} autoCapitalize="none" autoComplete="current-password" onSubmitEditing={change} />
            <Field label="New password" secret hint={`At least ${MIN_PASSWORD} characters.`} value={password} onChangeText={setPassword} autoCapitalize="none" autoComplete="new-password" onSubmitEditing={change} />
            {note && <Message tone={note.tone}>{note.text}</Message>}
            <Btn label={busy ? "Changing…" : "Change password"} disabled={busy} onPress={change} />
          </Card>
          <Card narrow={layout.narrow} style={{ gap: 14 }}>
            <CardTitle>Recovery code</CardTitle>
            {code ? <><T>Save this now. We can't show it again, and your old code no longer works.</T><CodeCard code={code} /></>
              : <><T color={C.ink2}>It lets you back in if you forget your password. Lost it? Get a new one, and the old one stops working.</T><Btn label="Get a new code" icon="key" variant="soft" onPress={() => setAsking(true)} /></>}
          </Card>
          <Confirm visible={asking} password title="Get a new recovery code?" text="Your old code will stop working." action="Get new code" onClose={() => setAsking(false)}
            onConfirm={async (pw) => { setCode((await api("POST", "/api/me/recovery-code", { password: pw })).recovery_code); setAsking(false); }} />
        </>
      )}
    </Page>
  );
}
