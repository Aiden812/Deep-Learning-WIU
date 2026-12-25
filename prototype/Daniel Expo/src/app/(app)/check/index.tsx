/* Step 1: how to take a photo that can be checked. The terms are accepted at sign-up, so this only asks
   accounts that haven't accepted the current ones, or that withdrew. */
import { useRouter } from "expo-router";
import { useState } from "react";
import { StyleSheet, View } from "react-native";
import { errorText } from "../../../api";
import { HISTORY_HINT, HISTORY_TEXT, PHOTO_NOTICE, TermsLinks, Toggle } from "../../../components/Consent";
import { Message } from "../../../components/forms";
import { Enter } from "../../../components/motion";
import { BackNext, Page, SafetyLine, Steps } from "../../../components/Shell";
import { Card, CardTitle, T } from "../../../components/ui";
import { Icon, type IconName } from "../../../icons";
import { useAuth } from "../../../state/auth";
import { C } from "../../../theme";

const TIPS: { icon: IconName; title: string; text: string }[] = [
  { icon: "sun", title: "Bright light", text: "Face a window or a lamp." },
  { icon: "smile", title: "Lips back", text: "Open wide so your teeth show." },
  { icon: "focus", title: "Close and sharp", text: "Fill the frame with your mouth." },
  { icon: "plus", title: "More angles help", text: "Front, left, right, top and bottom." },
];

export default function GetReady() {
  const router = useRouter();
  const { user, setConsent } = useAuth();
  const given = user?.consent?.check ? user.consent : null;
  const [keep, setKeep] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const next = async () => {
    if (!given) {
      setBusy(true);
      setError(null);
      try {
        await setConsent({ check: true, history: keep });
      } catch (e) {
        return setError(errorText(e));
      } finally {
        setBusy(false);
      }
    }
    router.push("/check/photos");
  };
  return (
    <Page title="Get ready" steps={<Steps current={1} />}
      footer={<BackNext back={() => router.dismissTo("/")} backLabel="Cancel" next={next} nextLabel={given ? "Add photos" : "Agree and add photos"} disabled={busy} />}>
      {(layout) => (
        <>
          <View style={{ flexDirection: layout.wide ? "row" : "column", gap: layout.narrow ? 20 : 32 }}>
            <Card narrow={layout.narrow} style={layout.wide && { flex: 1.2 }}>
              <CardTitle>For a photo we can read</CardTitle>
              <View style={given && layout.wide ? { flexDirection: "row", flexWrap: "wrap", rowGap: 24 } : { gap: 16 }}>
                {TIPS.map((x, i) => (
                  <Enter key={x.title} from={14} delay={120 + i * 70} style={[s.tip, given && layout.wide && { width: "50%" }]}>
                    <View style={s.icon}><Icon name={x.icon} size={22} /></View>
                    <View style={{ flex: 1 }}><T w={600}>{x.title}</T><T size={15} color={C.ink2}>{x.text}</T></View>
                  </Enter>
                ))}
              </View>
            </Card>
            {!given && (
              <Card narrow={layout.narrow} style={[{ gap: 18 }, layout.wide && { flex: 1 }]}>
                <CardTitle>Accept our terms</CardTitle>
                <T style={{ marginTop: -8 }}>{PHOTO_NOTICE}</T>
                <T>You only need to agree once, and can change your mind in Account.</T>
                <Toggle on={keep} label={HISTORY_TEXT} hint={HISTORY_HINT} onPress={() => setKeep(!keep)} />
                <TermsLinks />
                {error && <Message tone="error">{error}</Message>}
              </Card>
            )}
          </View>
          {given && (
            <T size={15} color={C.ink2}>
              {given.history ? "This result will be saved to your history." : "This result won't be saved unless you choose to."}{" "}
              <T w={500} size={15} accessibilityRole="link" onPress={() => router.push("/settings/consent")} style={{ textDecorationLine: "underline" }}>Change</T>
            </T>
          )}
          <SafetyLine />
        </>
      )}
    </Page>
  );
}

const s = StyleSheet.create({
  tip: { flexDirection: "row", alignItems: "center", gap: 14 },
  icon: { width: 48, height: 48, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: C.peach },
});
