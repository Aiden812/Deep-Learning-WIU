/* Step 4: the finding. */
import { useRouter } from "expo-router";
import { useState } from "react";
import { View } from "react-native";
import { Confirm, Message } from "../../../../components/forms";
import { ResultBody } from "../../../../components/ResultBody";
import { ResultPage } from "../../../../components/ResultPage";
import { day, time } from "../../../../components/SavedCard";
import { SafetyLine } from "../../../../components/Shell";
import { Btn } from "../../../../components/ui";
import { useScreenings } from "../../../../state/screenings";
import { useServer } from "../../../../state/server";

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
        return (
          <>
            {result.demo && <Message>This is a made-up sample. It isn't saved to your history.</Message>}
            {savedAt && <Message tone="good">{guided ? "Saved to your history" : "Checked"} on {day(savedAt)}, {time(savedAt)}.</Message>}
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
            {!result.demo && (
              <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
                {other && <Btn label="Compare with last time" icon="compare" variant="soft" size="sm" onPress={() => router.push(`/compare?a=${other.id}&b=${savedId}`)} />}
                {guided && meta?.recon && lastVideo && result.key !== "normal" && <Btn label="Build a 3D view" icon="box" variant="soft" size="sm" onPress={() => router.push("/scan?from=check")} />}
                {savedId && <Btn label="Delete this screening" icon="trash-2" variant="soft" size="sm" onPress={() => setAsking(true)} />}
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
