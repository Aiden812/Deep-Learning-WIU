/* Step 4: the finding. */
import { useRouter } from "expo-router";
import { useState } from "react";
import { View } from "react-native";
import { errorText } from "../../../../api";
import { Confirm, Message } from "../../../../components/forms";
import { Press } from "../../../../components/motion";
import { ResultBody } from "../../../../components/ResultBody";
import { ResultPage } from "../../../../components/ResultPage";
import { day, time } from "../../../../components/SavedCard";
import { SafetyLine } from "../../../../components/Shell";
import { Btn, T, type Layout } from "../../../../components/ui";
import { VideoModel } from "../../../../components/VideoModel";
import { Icon } from "../../../../icons";
import type { Result } from "../../../../screening";
import { useSavedMedia, useScreenings } from "../../../../state/screenings";
import { useServer } from "../../../../state/server";
import { C } from "../../../../theme";

/* The result, with all the photos and videos of a saved one once they have arrived, and its 3D views. */
function Body({ id, result, layout }: { id: string; result: Result; layout: Layout }) {
  const { result: full, state, retry } = useSavedMedia(id, result);
  const { modelsOf, build, buildSaved } = useScreenings();
  const { meta } = useServer();
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const views = modelsOf(id);
  // Checked but never built, for example while the server had 3D views off.
  const videos = views.length || meta?.recon === false ? [] : (full.slides ?? []).filter((x) => x.video);
  const start = async () => {
    // From this visit, the app still has the video. A saved result's is on the server.
    if (result.slides) return build(id, videos.map((x) => ({ uri: x.uri, name: x.name || "video.mp4", mime: x.mime })));
    setStarting(true);
    setError(null);
    await buildSaved(id).catch((e) => setError(errorText(e)));
    setStarting(false);
  };
  return (
    <View style={{ gap: layout.narrow ? 20 : 28 }}>
    <ResultBody result={full} layout={layout} under={state && (
      <View style={{ flexDirection: "row", flexWrap: "wrap", alignItems: "center", gap: 12, marginTop: 14 }} accessibilityLiveRegion="polite">
        <T size={14} color={C.ink2}>{state === "loading" ? "Loading your photos and videos…" : "We couldn't load everything you added, so this is just the main picture."}</T>
        {state === "failed" && <Btn label="Try again" icon="refresh" variant="soft" size="sm" onPress={retry} />}
      </View>
    )} />
    {views.map((m) => <VideoModel key={m.key} model={m} title={views.length > 1 ? `3D view of ${m.name}` : "3D view"} narrow={layout.narrow} />)}
    {!result.demo && videos.length > 0 && (
      <Message tone={error ? "error" : undefined} action={<Btn label={starting ? "Starting…" : "Build a 3D view"} icon="box" variant="soft" size="sm" disabled={starting} onPress={start} />}>
        {error ?? "Your video doesn't have a 3D view yet."}
      </Message>
    )}
    </View>
  );
}

export default function ResultStep() {
  const router = useRouter();
  const { saveOne, saveMedia, remove, saved } = useScreenings();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const save = async (id: string) => { setBusy(true); await saveOne(id); setBusy(false); };
  return (
    <ResultPage step={4} title="Your result">
      {(result, layout, { savedId, savedAt, saveError, guided, sending }, id) => {
        const other = savedId ? saved?.find((x) => x.id !== savedId) : null;
        return (
          <>
            {result.demo && <Message>This is a made-up sample. It isn't saved to your history.</Message>}
            {savedAt && (
              <Message tone="good" aside={savedId && (
                <Press accessibilityRole="button" accessibilityLabel="Delete this screening" onPress={() => setAsking(true)} hitSlop={12}
                  style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                  <Icon name="trash-2" size={16} color={C.ink2} /><T w={500} size={15} color={C.ink2}>Delete</T>
                </Press>
              )}>{guided ? "Saved to your history" : "Checked"} on {day(savedAt)}, {time(savedAt)}.{sending === "sending" ? " Your photos and videos are still being saved, so keep the app open." : ""}</Message>
            )}
            {sending === "failed" && (
              <Message tone="error" action={<Btn label="Save them again" icon="refresh" variant="soft" size="sm" onPress={() => saveMedia(id)} />}>
                Your result is saved, but not all of its photos and videos. They will be lost if you leave the app.
              </Message>
            )}
            {saveError && !savedId && (
              <Message tone="error" action={<Btn label={busy ? "Saving…" : "Save again"} icon="refresh" variant="soft" size="sm" disabled={busy}
                onPress={() => save(id)} />}>
                This result isn't in your history yet, and will be lost if you leave the app. {saveError}
              </Message>
            )}
            {!result.demo && !savedId && !saveError && (
              <Message action={<Btn label={busy ? "Saving…" : "Save this result"} icon="history" variant="soft" size="sm" disabled={busy} onPress={() => save(id)} />}>
                This result isn't saved, and will be lost if you leave the app. Saving keeps it in your history, with its photos, videos and 3D views.
              </Message>
            )}
            <Body id={id} result={result} layout={layout} />
            {!result.demo && other && (
              <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
                <Btn label="Compare with last time" icon="compare" variant="soft" size="sm" onPress={() => router.push(`/compare?a=${other.id}&b=${savedId}`)} />
              </View>
            )}
            <SafetyLine />
            <Confirm visible={asking} title="Delete this screening?" text="The result and its photos, videos and 3D views will be deleted from the server. This can't be undone." action="Delete"
              onClose={() => setAsking(false)}
              onConfirm={async () => { await remove(savedId!); setAsking(false); router.dismissTo("/history"); }} />
          </>
        );
      }}
    </ResultPage>
  );
}
