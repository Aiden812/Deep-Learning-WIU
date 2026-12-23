/* Step 1: how to take a photo that can be checked, and consent. */
import { useRouter } from "expo-router";
import { Pressable, StyleSheet, View } from "react-native";
import { BackNext, Page, SafetyLine, Steps } from "../../../components/Shell";
import { Card, CardTitle, Switch, T } from "../../../components/ui";
import { Icon, type IconName } from "../../../icons";
import { useScreenings } from "../../../state/screenings";
import { C } from "../../../theme";

const TIPS: { icon: IconName; title: string; text: string }[] = [
  { icon: "sun", title: "Bright light", text: "Face a window or a lamp." },
  { icon: "smile", title: "Lips back", text: "Open wide so your teeth show." },
  { icon: "focus", title: "Close and sharp", text: "Fill the frame with your mouth." },
  { icon: "plus", title: "More angles help", text: "Front, left, right, top and bottom." },
];

export default function GetReady() {
  const router = useRouter();
  const { consent, setConsent } = useScreenings();
  return (
    <Page title="Get ready" steps={<Steps current={1} />}
      footer={<BackNext back={() => router.dismissTo("/")} backLabel="Cancel" next={() => router.push("/check/photos")} nextLabel="Add photos" disabled={!consent} />}>
      {(layout) => (
        <>
          <View style={{ flexDirection: layout.wide ? "row" : "column", gap: layout.narrow ? 20 : 32 }}>
            <Card narrow={layout.narrow} style={layout.wide && { flex: 1.2 }}>
              <CardTitle>For a photo we can read</CardTitle>
              <View style={{ gap: 16 }}>
                {TIPS.map((x) => (
                  <View key={x.title} style={s.tip}>
                    <View style={s.icon}><Icon name={x.icon} size={22} /></View>
                    <View style={{ flex: 1 }}><T w={600}>{x.title}</T><T size={15} color={C.ink2}>{x.text}</T></View>
                  </View>
                ))}
              </View>
            </Card>
            <Card narrow={layout.narrow} style={[{ gap: 18 }, layout.wide && { flex: 1 }]}>
              <CardTitle>Before you add a photo</CardTitle>
              <View style={{ gap: 12, marginTop: -8 }}>
                <T>Your photos are sent to this app's server to be checked.</T>
                <T><T w={600}>Saved to your history:</T> the result and one photo, until you delete them.</T>
                <T><T w={600}>Deleted after the check:</T> your other photos and full videos.</T>
              </View>
              <Pressable accessibilityRole="switch" accessibilityState={{ checked: consent }} accessibilityLabel="I agree to this check and to saving the result and one photo"
                onPress={() => setConsent(!consent)} style={s.consent}>
                <Switch on={consent} />
                <T w={500} style={{ flex: 1 }}>I agree to this check, and to saving the result and one photo</T>
              </Pressable>
              {!consent && <T size={14} color={C.ink2}>Turn this on to continue.</T>}
              <T w={500} size={14} accessibilityRole="link" onPress={() => router.push("/privacy")} style={{ textDecorationLine: "underline" }}>How we use your data (PDPA)</T>
            </Card>
          </View>
          <SafetyLine />
        </>
      )}
    </Page>
  );
}

const s = StyleSheet.create({
  tip: { flexDirection: "row", alignItems: "center", gap: 14 },
  icon: { width: 48, height: 48, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: C.peach },
  consent: { flexDirection: "row", alignItems: "center", gap: 14, minHeight: 48 },
});
