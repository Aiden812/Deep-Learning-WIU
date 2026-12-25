/* The 3D view of a video that was checked. It starts by itself; this shows how far it is, then the model. */
import { useEffect, useState } from "react";
import { ActivityIndicator, View, useWindowDimensions } from "react-native";
import { errorText } from "../api";
import { pollRecon, retryRecon, switchRecon, viewerUrl, type BuildMethod as Method, type ReconStatus } from "../recon";
import { useScreenings, type VideoModel as Model } from "../state/screenings";
import { useServer } from "../state/server";
import { C } from "../theme";
import { BuildMethod, buildTime } from "./BuildMethod";
import { Enter } from "./motion";
import { ReconSteps } from "./ReconSteps";
import ReconViewer from "./ReconViewer";
import { Btn, Card, T } from "./ui";

export function VideoModel({ model, title, narrow }: { model: Model; title: string; narrow: boolean }) {
  const { base } = useServer();
  const { rebuild, method, setMethod } = useScreenings();
  const [status, setStatus] = useState<ReconStatus | null>(null);
  const [lost, setLost] = useState<"gone" | "offline" | null>(null);
  const [tries, setTries] = useState(0);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const height = Math.min(520, Math.max(320, Math.round(useWindowDimensions().height * 0.62)));
  const { job } = model;
  useEffect(() => setStatus(null), [base, job]);
  useEffect(() => {
    setLost(null);
    if (job) return pollRecon(base, job, setStatus, (missing) => setLost(missing ? "gone" : "offline"));
  }, [base, job, tries]);

  const failed = status?.status === "failed";
  const again = async () => {
    if (!failed || !job) return rebuild(model.key); // never reached the server, or no longer there
    setBusy(true);
    setRetryError(null);
    try {
      await retryRecon(job);
      setStatus(null);
      setTries((n) => n + 1);
    } catch (e) {
      setRetryError(errorText(e));
    }
    setBusy(false);
  };
  const methods = status?.methods;
  const pick = async (m: Method) => {
    setBusy(true);
    setRetryError(null);
    try {
      await switchRecon(job!, m);
      setMethod(m);
      if (!methods?.ready.includes(m)) setStatus(null);
      setTries((n) => n + 1);
    } catch (e) {
      setRetryError(errorText(e));
    }
    setBusy(false);
  };
  const failure = model.error
    ?? (lost === "gone" ? "This 3D view is no longer on the server."
      : failed && status.error?.startsWith("interrupted") ? "The server restarted before this 3D view was finished. Your video is fine, so try again."
      : failed ? "We couldn't build a 3D view from this video. Your result isn't affected. A slow sweep around still teeth, in steady light, works best." : null);
  const done = status?.status === "done";
  const current: Method = !methods ? method : methods.current === "fast" ? "fast" : "detailed";
  // Not while one is being made, and only if there is another to show or a video to make it from.
  const choice = methods && (done || failed) && (methods.can_build || methods.ready.length > 1)
    && <BuildMethod value={current} ready={methods.ready} disabled={busy} onChange={pick} />;
  return (
    <Card narrow={narrow} style={{ gap: 14 }}>
      <T w={500} size={22} accessibilityRole="header">{title}</T>
      {failure ? (
        <Enter style={{ gap: 14 }}>
          <T color={C.ink2} accessibilityRole="alert">{failure}</T>
          {choice}
          {retryError && <T color={C.ink2} accessibilityRole="alert">{retryError}</T>}
          {(failed || model.video) && <Btn label={busy ? "Starting…" : "Try again"} icon="refresh" variant="soft" size="sm" disabled={busy} onPress={again} />}
        </Enter>
      ) : lost === "offline" ? (
        <Enter style={{ gap: 14 }}>
          <T color={C.ink2} accessibilityRole="alert">We can't reach the server. Your 3D view may still be building.</T>
          <Btn label="Reconnect" icon="refresh" variant="soft" size="sm" onPress={() => setTries((n) => n + 1)} />
        </Enter>
      ) : done ? (
        <Enter style={{ gap: 14 }}>
          <T color={C.ink2}>Drag to rotate, and pinch or scroll to zoom. Any markers are approximate, and it isn't a screening result.</T>
          {choice}
          {retryError && <T color={C.ink2} accessibilityRole="alert">{retryError}</T>}
          <ReconViewer key={`${current}-${status.finished_at}`} url={`${viewerUrl(base, job!)}?v=${status.finished_at ?? 0}`} height={height} />
        </Enter>
      ) : (
        <Enter style={{ gap: 14 }}>
          <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
            <ActivityIndicator size="small" color={C.check} />
            <T w={500} style={{ flex: 1 }} accessibilityLiveRegion="polite">
              {!job ? "Sending your video…" : status?.status === "running" ? "Building your 3D view…" : "Waiting to start…"}
            </T>
          </View>
          <T size={15} color={C.ink2}>{job ? `${buildTime(current)} You can leave this page and come back.` : "Keep the app open until this is sent."}</T>
          {status?.status === "running" && !!status.stages?.length && <ReconSteps stages={status.stages} overall={status.overall} />}
        </Enter>
      )}
    </Card>
  );
}
