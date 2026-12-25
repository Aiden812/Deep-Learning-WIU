import { useRouter } from "expo-router";
import { useState } from "react";
import { ScrollView, View } from "react-native";
import { Empty, Loading, Message } from "../../../components/forms";
import { Enter } from "../../../components/motion";
import { SavedCard } from "../../../components/SavedCard";
import { BackNext, Page } from "../../../components/Shell";
import { Btn, Chip, T } from "../../../components/ui";
import { CONDITIONS, type ConditionKey } from "../../../data";
import { useAuth } from "../../../state/auth";
import { useScreenings } from "../../../state/screenings";
import { C } from "../../../theme";

const PAGE = 20;

export default function History() {
  const router = useRouter();
  const { saved, error, reload, startOver } = useScreenings();
  const keep = !!useAuth().user?.consent?.history;
  const [filter, setFilter] = useState<ConditionKey | "all">("all");
  const [picked, setPicked] = useState<string[] | null>(null); // null when not choosing two to compare
  const [limit, setLimit] = useState(PAGE);

  const kinds = [...new Set(saved?.map((x) => x.condition))];
  const active = filter !== "all" && kinds.includes(filter) ? filter : "all";
  const list = saved?.filter((x) => active === "all" || x.condition === active) ?? [];
  const chosen = picked?.filter((id) => saved?.some((x) => x.id === id)) ?? [];
  // Choosing a third replaces the older choice.
  const pick = (id: string) => setPicked(chosen.includes(id) ? chosen.filter((x) => x !== id) : [...chosen, id].slice(-2));

  return (
    <Page tabs title="History" intro={picked ? "Choose two screenings to compare." : undefined}
      action={(saved?.length ?? 0) > 1 && !picked ? <Btn label="Compare two" icon="compare" variant="soft" onPress={() => setPicked([])} /> : undefined}
      footer={picked && <BackNext back={() => setPicked(null)} backLabel="Cancel" nextLabel={`Compare (${chosen.length} of 2)`} nextIcon="compare" disabled={chosen.length !== 2}
        next={() => { setPicked(null); router.push(`/compare?a=${chosen[0]}&b=${chosen[1]}`); }} />}>
      {(layout) => (
        <>
          {error && <Message tone="error" action={<Btn label="Try again" icon="refresh" variant="soft" size="sm" onPress={reload} />}>{saved ? `Couldn't refresh your history. ${error}` : error}</Message>}
          {!saved && !error && <Loading label="Loading your history…" />}
          {saved?.length === 0 && (
            <Empty icon="history" title="No screenings yet" text={keep ? "Every check you do is saved here with its date, result and photo." : "Results are saved only if you choose to. You can change that in Account, under Your permissions."}
              action={<Btn label="Start a check" icon="camera" onPress={() => { startOver(); router.push("/check"); }} />} />
          )}
          {kinds.length > 1 && (
            <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ flexGrow: 0, margin: -6 }} contentContainerStyle={{ gap: 10, padding: 6 }}>
              <Chip label={`All (${saved!.length})`} small dark active={active === "all"} onPress={() => setFilter("all")} />
              {kinds.map((k) => <Chip key={k} label={`${CONDITIONS[k].name} (${saved!.filter((x) => x.condition === k).length})`} small dark active={active === k} onPress={() => setFilter(k)} />)}
            </ScrollView>
          )}
          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 16 }}>
            {list.slice(0, limit).map((x, i) => (
              <Enter key={x.id} delay={(i % PAGE) * 40} style={{ width: layout.wide ? "48.5%" : "100%" }}>
                <SavedCard item={x} selected={picked ? chosen.includes(x.id) : undefined} onPress={() => (picked ? pick(x.id) : router.push(`/result/${x.id}`))} />
              </Enter>
            ))}
          </View>
          {list.length > limit && <Btn label="Show more" variant="soft" onPress={() => setLimit(limit + PAGE)} style={{ alignSelf: "center" }} />}
          {list.length > 0 && <T size={14} color={C.ink3}>Only you can see these. Open one to delete it.</T>}
        </>
      )}
    </Page>
  );
}
