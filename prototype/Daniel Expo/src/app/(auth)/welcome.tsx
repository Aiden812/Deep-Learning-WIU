import { useRouter } from "expo-router";
import { StyleSheet, View } from "react-native";
import { Message } from "../../components/forms";
import { HeroArt, Page, SafetyLine } from "../../components/Shell";
import { Btn, T } from "../../components/ui";
import { Icon, type IconName } from "../../icons";
import { useAuth } from "../../state/auth";
import { useServer } from "../../state/server";
import { C, R } from "../../theme";

const WHAT: { icon: IconName; title: string; text: string }[] = [
  { icon: "camera", title: "Take a photo", text: "We check it for five common conditions." },
  { icon: "book-open", title: "Understand it", text: "What it is, how urgent, and what it may cost." },
  { icon: "history", title: "Keep track", text: "Your results are saved, so you can compare them later." },
];

export default function Welcome() {
  const router = useRouter();
  const { expired } = useAuth();
  const { status } = useServer();
  return (
    <Page title="Welcome" hideTitle>
      {(layout) => {
        const pad = layout.narrow ? 28 : 56, h1 = layout.narrow ? 42 : Math.min(76, Math.max(46, layout.width * 0.054));
        return (
          <>
            {expired && <Message>You've been signed out. Please sign in again.</Message>}
            {status === "down" && (
              <Message tone="error" action={<Btn label="Server settings" icon="server" variant="soft" size="sm" onPress={() => router.push("/server")} />}>
                We can't reach the screening server, so signing in won't work yet.
              </Message>
            )}
            <View style={[s.hero, { padding: pad, flexDirection: layout.narrow ? "column" : "row", minHeight: layout.narrow ? 0 : 460 }]}>
              {layout.narrow && <HeroArt style={{ height: 200, marginTop: -pad, marginHorizontal: -pad }} />}
              <View style={{ flex: layout.narrow ? undefined : 1.25, justifyContent: "center", zIndex: 1 }}>
                <T w={300} size={h1} color={C.onDark} accessibilityRole="header" style={{ letterSpacing: -h1 * 0.045, lineHeight: h1 * 1.04 }}>
                  Check your teeth in a minute
                </T>
                <T size={layout.narrow ? 17 : 20} color={C.onDark2} style={{ maxWidth: 420, marginTop: 20 }}>
                  Add a photo. See what it looks like, how urgent it is, what it may cost and where to go.
                </T>
                <View style={s.buttons}>
                  <Btn label="Create account" variant="light" onPress={() => router.push("/sign-up")} />
                  <Btn label="Sign in" onPress={() => router.push("/sign-in")} style={{ backgroundColor: C.dark3 }} />
                </View>
              </View>
              {!layout.narrow && <HeroArt style={{ flex: 1, marginVertical: -pad, marginRight: -pad, minHeight: 320 }} />}
            </View>
            <View style={{ flexDirection: layout.narrow ? "column" : "row", gap: layout.narrow ? 16 : 32 }}>
              {WHAT.map((x) => (
                <View key={x.title} style={[s.what, !layout.narrow && { flex: 1 }]}>
                  <View style={s.icon}><Icon name={x.icon} size={22} /></View>
                  <View style={{ flex: 1 }}><T w={600}>{x.title}</T><T size={15} color={C.ink2}>{x.text}</T></View>
                </View>
              ))}
            </View>
            <SafetyLine />
            <View style={s.links}>
              <T w={500} size={15} accessibilityRole="link" onPress={() => router.push("/privacy")} style={s.link}>How we use your data</T>
              <T w={500} size={15} accessibilityRole="link" onPress={() => router.push("/server")} style={s.link}>Server settings</T>
            </View>
          </>
        );
      }}
    </Page>
  );
}

const s = StyleSheet.create({
  hero: { backgroundColor: C.dark, borderRadius: R.lg, overflow: "hidden", gap: 24 },
  buttons: { flexDirection: "row", flexWrap: "wrap", gap: 12, marginTop: 28 },
  what: { flexDirection: "row", gap: 14, alignItems: "flex-start" },
  icon: { width: 48, height: 48, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: C.peach },
  links: { flexDirection: "row", flexWrap: "wrap", gap: 24 },
  link: { textDecorationLine: "underline", paddingVertical: 8 },
});
