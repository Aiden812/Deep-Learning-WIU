/* Step 3: sends the photos, shows progress, saves the result and opens it. */
import { useRouter } from "expo-router";
import { useEffect, useRef, useState } from "react";
import { View } from "react-native";
import { ProgressBar, ScanFrame } from "../../../components/ResultParts";
import { BackNext, Page, Steps } from "../../../components/Shell";
import { T } from "../../../components/ui";
import { useAuth } from "../../../state/auth";
import { useScreenings } from "../../../state/screenings";
import { C } from "../../../theme";

export default function Running() {
  const router = useRouter();
  const consent = !!useAuth().user?.consent?.check;
  const { media, run, startOver } = useScreenings();
  const [progress, setProgress] = useState<{ done: number; total: number | null }>({ done: 0, total: null });
  const started = useRef(false);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    if (!media.length || !consent) { router.replace("/check"); return; }
    const ctrl = new AbortController();
    abort.current = ctrl;
    run((done, total) => setProgress({ done, total }), ctrl.signal).then((id) => {
      if (ctrl.signal.aborted) return;
      if (!id) return router.replace("/check/retake");
      router.replace(`/result/${id}`);
      startOver(); // the next check begins with nothing added
    }, () => { /* cancelled */ });
  }, []);
  useEffect(() => () => abort.current?.abort(), []); // leaving the page cancels the check

  const first = media.find((m) => m.kind === "image") ?? media[0];
  const counted = media.length > 1 || media.some((m) => m.kind === "video");
  return (
    <Page title="Checking" hideTitle steps={<Steps current={3} />}
      footer={<BackNext backLabel="Cancel" back={() => { abort.current?.abort(); router.dismissTo("/check/photos"); }} />}>
      {() => (
        <View style={{ alignItems: "center", gap: 20, paddingVertical: 32 }} accessibilityLiveRegion="polite">
          <ScanFrame uri={first?.thumb ?? null} />
          <T w={500} size={26}>Looking closely…</T>
          {counted ? <ProgressBar done={progress.done} total={progress.total} /> : <T color={C.ink2}>This usually takes a few seconds.</T>}
        </View>
      )}
    </Page>
  );
}
