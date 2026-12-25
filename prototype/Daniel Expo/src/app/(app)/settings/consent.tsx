/* What the user has agreed to, and how to withdraw it. Changes are saved straight away. */
import { useRouter } from "expo-router";
import { useState } from "react";
import { View } from "react-native";
import { errorText } from "../../../api";
import { HISTORY_TEXT, PHOTO_NOTICE, TermsLinks, Toggle } from "../../../components/Consent";
import { Confirm, Message } from "../../../components/forms";
import { day } from "../../../components/SavedCard";
import { Page } from "../../../components/Shell";
import { Btn, Card, T } from "../../../components/ui";
import { useAuth } from "../../../state/auth";
import { C } from "../../../theme";

export default function Permissions() {
  const router = useRouter();
  const { user, setConsent } = useAuth();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const check = !!user?.consent?.check, history = !!user?.consent?.history, at = user?.consent?.check_at;

  const change = async (to: { check?: boolean; history?: boolean }) => {
    setBusy(true);
    setError(null);
    try { await setConsent(to); } catch (e) { setError(errorText(e)); } finally { setBusy(false); }
  };
  return (
    <Page title="Your permissions" width={640} back={() => (router.canGoBack() ? router.back() : router.replace("/account"))}>
      {(layout) => (
        <>
          {error && <Message tone="error">{error}</Message>}
          <Card narrow={layout.narrow} style={{ gap: 18 }}>
            <Toggle on={history} label={HISTORY_TEXT} hint="Keeps each result with its photos, videos and 3D views in your history until you delete them." disabled={busy || !check}
              onPress={() => change({ history: !history })} />
            <T size={15} color={C.ink2}>When this is off, you still see each result and can choose to save it. Results you already saved stay until you delete them, in Your saved data.</T>
          </Card>
          <Card narrow={layout.narrow} style={{ gap: 18 }}>
            <View style={{ gap: 2 }}>
              <T w={500}>Photo checks</T>
              <T size={14} color={C.ink2}>{at ? `You accepted the Terms of Service on ${day(at)}.` : "Off. Accept the Terms of Service to do a screening."}</T>
            </View>
            <T size={15} color={C.ink2}>{PHOTO_NOTICE}</T>
            <TermsLinks />
            {check ? <Btn label="Stop photo checks" variant="soft" size="sm" disabled={busy} onPress={() => setAsking(true)} />
              : <Btn label="Accept the terms" size="sm" disabled={busy} onPress={() => change({ check: true })} />}
          </Card>
          <Confirm visible={asking} title="Stop photo checks?" action="Stop checks" onClose={() => setAsking(false)}
            text="You won't be able to check photos until you accept the terms again, and new results won't be saved. Results you already saved stay until you delete them."
            onConfirm={async () => { await setConsent({ check: false }); setAsking(false); }} />
        </>
      )}
    </Page>
  );
}
