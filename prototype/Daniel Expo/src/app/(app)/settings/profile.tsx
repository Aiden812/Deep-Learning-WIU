import { useRouter } from "expo-router";
import { useState } from "react";
import { errorText } from "../../../api";
import { CostQuestions } from "../../../components/costs";
import { Field, Message } from "../../../components/forms";
import { Page } from "../../../components/Shell";
import { Btn, Card, CardTitle } from "../../../components/ui";
import { useAuth, type Prefs } from "../../../state/auth";

export default function Profile() {
  const router = useRouter();
  const { user, update } = useAuth();
  const [name, setName] = useState(user?.name ?? "");
  const [prefs, setPrefs] = useState<Prefs>(user?.prefs ?? {});
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ tone: "good" | "error"; text: string } | null>(null);
  const save = async () => {
    if (busy) return;
    setBusy(true);
    try {
      await update({ name, prefs });
      setNote({ tone: "good", text: "Saved." });
    } catch (e) {
      setNote({ tone: "error", text: errorText(e) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <Page title="Profile" width={640} back={() => (router.canGoBack() ? router.back() : router.replace("/account"))}>
      {(layout) => (
        <>
          <Card narrow={layout.narrow}><Field label="Name" value={name} maxLength={60} autoComplete="name" onChangeText={(v) => { setName(v); setNote(null); }} onSubmitEditing={save} /></Card>
          <Card narrow={layout.narrow}>
            <CardTitle>For cost estimates</CardTitle>
            <CostQuestions prefs={prefs} onChange={(p) => { setPrefs((cur) => ({ ...cur, ...p })); setNote(null); }} />
          </Card>
          {note && <Message tone={note.tone}>{note.text}</Message>}
          <Btn label={busy ? "Saving…" : "Save changes"} disabled={busy || !name.trim()} onPress={save} />
        </>
      )}
    </Page>
  );
}
