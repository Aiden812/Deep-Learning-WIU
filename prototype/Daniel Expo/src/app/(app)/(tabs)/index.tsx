import { useRouter } from "expo-router";
import { useEffect } from "react";
import { Pressable, StyleSheet, View } from "react-native";
import { Message, Row } from "../../../components/forms";
import { SavedCard } from "../../../components/SavedCard";
import { HeroArt, Page, SafetyLine } from "../../../components/Shell";
import { Btn, Card, CardTitle, Dot, T } from "../../../components/ui";
import { CLASS_ORDER, CONDITIONS } from "../../../data";
import { isCondition } from "../../../screening";
import { useAuth } from "../../../state/auth";
import { useScreenings } from "../../../state/screenings";
import { takeDemoParam, useServer } from "../../../state/server";
import { C, R } from "../../../theme";

export default function Home() {
  const router = useRouter();
  const { user } = useAuth();
  const { status, meta } = useServer();
  const { saved, startOver } = useScreenings();
  useEffect(() => {
    const demo = takeDemoParam(); // ?demo=calculus in the address
    if (isCondition(demo)) router.push(`/result/sample-${demo}`);
  }, []);
  const start = () => { startOver(); router.push("/check"); };
  const latest = saved?.[0];
  return (
    <Page tabs title={`Hello, ${user?.name.split(" ")[0] ?? ""}`}>
      {(layout) => (
        <>
          {status === "down" && (
            <Message tone="error" action={<Btn label="Server settings" icon="server" variant="soft" size="sm" onPress={() => router.push("/server")} />}>
              We can't reach the server right now. We'll keep trying.
            </Message>
          )}
          <View style={[s.hero, { padding: layout.narrow ? 24 : 36, flexDirection: layout.narrow ? "column" : "row", alignItems: layout.narrow ? "stretch" : "center" }]}>
            <View style={{ flex: layout.narrow ? undefined : 1.1, gap: 14 }}>
              <T w={400} size={layout.narrow ? 33 : Math.min(48, layout.width * 0.05)} color={C.onDark} style={{ letterSpacing: -1.6, lineHeight: layout.narrow ? 38 : 52 }}>
                {latest ? "Time for another check?" : "Check your teeth\nin a minute"}
              </T>
              <T color={C.onDark2} style={{ maxWidth: 420 }}>We'll guide you one step at a time. All you need is a clear photo of your teeth.</T>
              <Btn label="Start a check" icon="camera" variant="light" size="lg" onPress={start} style={{ marginTop: 8 }} />
            </View>
            <HeroArt style={layout.narrow ? { maxWidth: 285, width: "100%", alignSelf: "center" } : { flex: 1 }} />
          </View>

          <View style={{ flexDirection: layout.wide ? "row" : "column", gap: layout.narrow ? 20 : 32, alignItems: layout.wide ? "flex-start" : "stretch" }}>
            <View style={[{ gap: 14 }, layout.wide && { flex: 1 }]}>
              <T w={500} size={22}>Your latest result</T>
              {latest ? <SavedCard item={latest} onPress={() => router.push(`/result/${latest.id}`)} />
                : <T color={C.ink2}>{saved ? "Nothing yet. Your first result will show up here." : "Loading…"}</T>}
              {(saved?.length ?? 0) > 1 && <Btn label={`See all ${saved!.length}`} icon="history" variant="soft" size="sm" onPress={() => router.navigate("/history")} />}
            </View>
            <Card style={[{ padding: 10 }, layout.wide && { flex: 1 }]}>
              <Row icon="map-pin" title="Find a clinic" text="CHAS clinics, polyclinics and specialists" onPress={() => router.navigate("/clinics")} />
              {meta?.features?.ask && <Row icon="question" title="Ask a question" text="About teeth, treatment and costs" onPress={() => router.push("/ask")} />}
              {meta?.recon && <Row icon="box" title="Build a 3D view" text="From a slow, guided video" onPress={() => router.push("/scan")} />}
            </Card>
          </View>

          <Card narrow={layout.narrow}>
            <CardTitle>See a sample result</CardTitle>
            <T color={C.ink2} style={{ marginTop: -8, marginBottom: 14 }}>These are made up, and aren't saved to your history.</T>
            <View style={s.samples}>
              {CLASS_ORDER.map((k) => (
                <Pressable key={k} onPress={() => router.push(`/result/sample-${k}`)} accessibilityRole="button" accessibilityLabel={`Sample: ${CONDITIONS[k].name}`}
                  style={({ hovered, pressed }: any) => [s.sample, (hovered || pressed) && { backgroundColor: C.peach }]}>
                  <Dot color={CONDITIONS[k].color} /><T w={500} size={15}>{CONDITIONS[k].name}</T>
                </Pressable>
              ))}
            </View>
          </Card>
          <SafetyLine />
        </>
      )}
    </Page>
  );
}

const s = StyleSheet.create({
  hero: { backgroundColor: C.dark, borderRadius: R.lg, overflow: "hidden", gap: 20 },
  samples: { flexDirection: "row", flexWrap: "wrap", gap: 10 },
  sample: { flexDirection: "row", alignItems: "center", gap: 8, minHeight: 44, paddingHorizontal: 16, borderRadius: 22, backgroundColor: C.surface2 },
});
