/* Asks once, after signing in, whether to keep results. Either answer is remembered on the server and
   can be changed in Account, under Your permissions. */
import { useState } from "react";
import { errorText } from "../api";
import { useAuth } from "../state/auth";
import { C } from "../theme";
import { Dialog, Message } from "./forms";
import { Btn, T } from "./ui";

export function SavePrompt() {
  const { user, setConsent } = useAuth();
  const [later, setLater] = useState(false); // closed without answering: ask again next visit
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const consent = user?.consent;

  const answer = async (history: boolean) => {
    setBusy(true);
    setError(null);
    try { await setConsent({ history }); } catch (e) { setError(errorText(e)); } finally { setBusy(false); }
  };
  return (
    <Dialog visible={!later && !!consent?.check && consent.history_asked === false} title="Save your results?" onClose={() => setLater(true)} buttons={
      <>
        <Btn label="Don't save" variant="soft" disabled={busy} onPress={() => answer(false)} />
        <Btn label="Save my results" disabled={busy} onPress={() => answer(true)} />
      </>
    }>
      <T color={C.ink2}>We can keep each result with its photos, videos and 3D views in your history, so you can look back and compare. They stay until you delete them.</T>
      <T size={15} color={C.ink2}>You can change this any time in Account, under Your permissions.</T>
      {error && <Message tone="error" action={<Btn label="Not now" variant="soft" size="sm" onPress={() => setLater(true)} />}>{error}</Message>}
    </Dialog>
  );
}
