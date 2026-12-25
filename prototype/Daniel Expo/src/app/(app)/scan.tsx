/* Optional 3D view: record a guided scan (or reuse the video just checked), then choose a build. */
import { useLocalSearchParams, useRouter } from "expo-router";
import { useEffect, useState } from "react";
import { View } from "react-native";
import { Message } from "../../components/forms";
import GuidedCapture from "../../components/GuidedCapture";
import ReconSection from "../../components/ReconSection";
import { Press } from "../../components/motion";
import { Page } from "../../components/Shell";
import { Btn, Card, Switch, T, isWeb } from "../../components/ui";
import type { VideoMedia } from "../../recon";
import { useScreenings } from "../../state/screenings";
import { useServer } from "../../state/server";
import { C } from "../../theme";

export default function Scan() {
  const router = useRouter();
  const { from } = useLocalSearchParams<{ from?: string }>();
  const { base, meta } = useServer();
  const { lastVideo } = useScreenings();
  const [consent, setConsent] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recorded, setRecorded] = useState<VideoMedia | null>(null);
  useEffect(() => () => { if (isWeb && recorded?.uri.startsWith("blob:")) URL.revokeObjectURL(recorded.uri); }, [recorded]);

  const video = recorded ?? (from === "check" ? lastVideo : null);
  return (
    <>
      <Page title="3D view" width={860} back={() => (router.canGoBack() ? router.back() : router.replace("/"))}
        intro="Turn a slow video of your teeth into a model you can rotate. It's a picture only, not a screening result.">
        {(layout) => (meta && !meta.recon ? <Message>3D views aren't available on this server.</Message> : (
          <>
            <Card narrow={layout.narrow} style={{ gap: 18 }}>
              <T>Recording takes 8 to 45 seconds. We'll guide you through five angles, and nothing is sent until you choose a build.</T>
              <Press to={0.98} accessibilityRole="switch" accessibilityState={{ checked: consent }} accessibilityLabel="Use my video for a 3D view I choose to build"
                onPress={() => setConsent(!consent)} style={{ flexDirection: "row", alignItems: "center", gap: 14, minHeight: 48 }}>
                <Switch on={consent} />
                <View style={{ flex: 1 }}>
                  <T w={500}>Use my video for a 3D view I choose to build</T>
                  <T size={14} color={C.ink2}>The server keeps the video and model separately from your history, until its own clean-up removes them.</T>
                </View>
              </Press>
              <Btn label="Record a guided scan" icon="video" variant={video ? "soft" : "dark"} disabled={!consent} onPress={() => setRecording(true)} />
            </Card>
            {consent && video && <ReconSection apiBase={base} video={video} />}
          </>
        ))}
      </Page>
      {recording && <GuidedCapture onCancel={() => setRecording(false)} onComplete={(v) => { setRecorded(v); setRecording(false); }} />}
    </>
  );
}
