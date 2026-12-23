/* Shown when nothing could be checked: why, and what to do about it. */
import { useRouter } from "expo-router";
import { useEffect } from "react";
import { Image, StyleSheet, View } from "react-native";
import { BackNext, Page, Steps } from "../../../components/Shell";
import { Card, T } from "../../../components/ui";
import { Icon } from "../../../icons";
import { useScreenings } from "../../../state/screenings";
import { C, R } from "../../../theme";

export default function Retake() {
  const router = useRouter();
  const { unclear, media, removeMedia } = useScreenings();
  useEffect(() => { if (!unclear) router.replace("/check"); }, []);
  if (!unclear) return null;
  const again = () => { media.forEach((m) => removeMedia(m.id)); router.dismissTo("/check/photos"); };
  return (
    <Page title={unclear.title || "We can't read this photo"} steps={<Steps current={3} />}
      footer={unclear.retry
        ? <BackNext back={() => router.dismissTo("/check/photos")} next={() => router.replace("/check/running")} nextLabel="Try again" nextIcon="refresh" />
        : <BackNext back={() => router.dismissTo("/")} backLabel="Stop" next={again} nextLabel="Choose another photo" nextIcon="camera" />}>
      {(layout) => (
        <Card narrow={layout.narrow} style={{ flexDirection: layout.narrow ? "column" : "row", alignItems: "center", gap: 28 }}>
          <View style={s.photo}>
            {unclear.media.thumb ? <Image source={{ uri: unclear.media.thumb }} style={StyleSheet.absoluteFill} resizeMode="cover" accessibilityLabel="What you added" /> : <Icon name="video-off" color={C.onDark2} size={32} />}
          </View>
          <View style={{ flex: layout.narrow ? undefined : 1, gap: 18 }}>
            <T size={18}>{unclear.why}</T>
            {!unclear.retry && (
              <View style={s.tips}>
                {([["sun", "Bright light"], ["smile", "Lips back"], ["focus", "Close up"]] as const).map(([icon, text]) => (
                  <View key={text} style={s.tip}><View style={s.icon}><Icon name={icon} size={18} /></View><T size={15}>{text}</T></View>
                ))}
              </View>
            )}
            <T size={15} color={C.ink2}>Nothing was saved to your history.</T>
          </View>
        </Card>
      )}
    </Page>
  );
}

const s = StyleSheet.create({
  photo: { width: 200, height: 200, borderRadius: R.md, overflow: "hidden", backgroundColor: C.dark, alignItems: "center", justifyContent: "center" },
  tips: { flexDirection: "row", flexWrap: "wrap", gap: 18 },
  tip: { flexDirection: "row", alignItems: "center", gap: 8 },
  icon: { width: 36, height: 36, borderRadius: 12, alignItems: "center", justifyContent: "center", backgroundColor: C.peach },
});
