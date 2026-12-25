/* Step 4: the finding. */
import { useRouter } from "expo-router";
import { useState } from "react";
import { View } from "react-native";
import { Confirm, Message } from "../../../../components/forms";
import { Press } from "../../../../components/motion";
import { ResultBody } from "../../../../components/ResultBody";
import { ResultPage } from "../../../../components/ResultPage";
import { day, time } from "../../../../components/SavedCard";
import { SafetyLine } from "../../../../components/Shell";
import { Btn, T } from "../../../../components/ui";
import { Icon } from "../../../../icons";
import { useScreenings } from "../../../../state/screenings";
import { useServer } from "../../../../state/server";
import { C } from "../../../../theme";

export default function ResultStep() {
  const router = useRouter();
  const { meta } = useServer();
  const { saveOne, remove, saved, lastVideo } = useScreenings();
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const save = async (id: string) => { setBusy(true); await saveOne(id); setBusy(false); };
  return (
    <ResultPage step={4} title="Your result">
      {(result, layout, { savedId, savedAt, saveError, guided }, id) => {
        const other = savedId ? saved?.find((x) => x.id !== savedId) : null;
        const canBuild = guided && meta?.recon && lastVideo && result.key !== "normal";
        return (
          <>
            {result.demo && <Message>This is a made-up sample. It isn't saved to your history.</Message>}
            {savedAt && (
              <Message tone="good" aside={savedId && (
                <Press accessibilityRole="button" accessibilityLabel="Delete this screening" onPress={() => setAsking(true)} hitSlop={12}
                  style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                  <Icon name="trash-2" size={16} color={C.ink2} /><T w={500} size={15} color={C.ink2}>Delete</T>
                </Press>
              )}>{guided ? "Saved to your history" : "Checked"} on {day(savedAt)}, {time(savedAt)}.{guided && (result.slides?.length ?? 0) > 1 ? " Your history keeps one photo, so look through the rest before you leave." : guided && result.slides?.[0]?.video ? " Your history keeps one still, not the video." : ""}</Message>
            )}
            {saveError && !savedId && (
              <Message tone="error" action={<Btn label={busy ? "Saving…" : "Save again"} icon="refresh" variant="soft" size="sm" disabled={busy}
                onPress={() => save(id)} />}>
                This result isn't in your history yet, and will be lost if you leave the app. {saveError}
              </Message>
            )}
            {!result.demo && !savedId && !saveError && (
              <Message action={<Btn label={busy ? "Saving…" : "Save this result"} icon="history" variant="soft" size="sm" disabled={busy} onPress={() => save(id)} />}>
                This result isn't saved, and will be lost if you leave the app. Saving keeps it and one photo in your history.
              </Message>
            )}
            <ResultBody result={result} layout={layout} />
            {!result.demo && (other || canBuild) && (
              <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
                {other && <Btn label="Compare with last time" icon="compare" variant="soft" size="sm" onPress={() => router.push(`/compare?a=${other.id}&b=${savedId}`)} />}
                {canBuild && <Btn label="Build a 3D view" icon="box" variant="soft" size="sm" onPress={() => router.push("/scan?from=check")} />}
              </View>
            )}
            <SafetyLine />
            <Confirm visible={asking} title="Delete this screening?" text="The result and its photo will be deleted from the server. This can't be undone." action="Delete"
              onClose={() => setAsking(false)}
              onConfirm={async () => { await remove(savedId!); setAsking(false); router.dismissTo("/history"); }} />
          </>
        );
      }}
    </ResultPage>
  );
}
