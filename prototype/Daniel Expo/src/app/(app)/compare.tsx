/* Two saved screenings side by side. It shows what each one said, and never claims teeth got better
   or worse: a different photo alone can change the numbers. */
import { useLocalSearchParams, useRouter } from "expo-router";
import { StyleSheet, View } from "react-native";
import { Empty, Loading, Message } from "../../components/forms";
import { ResultPicture, ringOf } from "../../components/ResultBody";
import { day, time } from "../../components/SavedCard";
import { Page } from "../../components/Shell";
import { Btn, Card, CardTitle, Dot, T, type Layout } from "../../components/ui";
import { CLASS_ORDER, CONDITIONS, URGENCY_LABELS } from "../../data";
import type { Result } from "../../screening";
import { useResult, useScreenings, type Saved } from "../../state/screenings";
import { C } from "../../theme";

const FINDINGS = CLASS_ORDER.filter((k) => k !== "normal");
// Healthy results have no per-condition numbers, because nothing was outlined.
const scoreOf = (s: Saved, key: string): number | null => {
  const bars: { key: string; value: number }[] = s.record.bars ?? [];
  return s.condition === "normal" ? null : bars.find((b) => b.key === key)?.value ?? null;
};

function gap(a: number, b: number) {
  const midnight = (t: number) => new Date(t * 1000).setHours(0, 0, 0, 0);
  const n = Math.round((midnight(b) - midnight(a)) / 86400000);
  return n === 0 ? "on the same day" : n === 1 ? "1 day apart" : `${n} days apart`;
}

export default function Compare() {
  const router = useRouter();
  const params = useLocalSearchParams<{ a?: string; b?: string }>();
  const { saved, error, reload } = useScreenings();
  const pair = [params.a, params.b].map((id) => saved?.find((x) => x.id === id)).filter((x) => !!x).sort((x, y) => x.created_at - y.created_at);
  const ok = pair.length === 2 && pair[0].id !== pair[1].id;
  return (
    <Page title="Compare" width={980} back={() => (router.canGoBack() ? router.back() : router.replace("/history"))}
      intro={ok ? `Two screenings, ${gap(pair[0].created_at, pair[1].created_at)}.` : undefined}>
      {(layout) => (ok ? <Both older={pair[0]} newer={pair[1]} layout={layout} />
        : saved ? <Empty icon="compare" title="Choose two screenings" text="Pick them from your history to see them side by side." action={<Btn label="Go to History" icon="history" onPress={() => router.dismissTo("/history")} />} />
        : error ? <Message tone="error" action={<Btn label="Try again" icon="refresh" variant="soft" size="sm" onPress={reload} />}>{error}</Message>
        : <Loading label="Loading your history…" />)}
    </Page>
  );
}

function Both({ older, newer, layout }: { older: Saved; newer: Saved; layout: Layout }) {
  const a = useResult(older.id).result, b = useResult(newer.id).result;
  const same = older.condition === newer.condition;
  const names = [older, newer].map((x) => CONDITIONS[x.condition].name.toLowerCase());
  const rows = FINDINGS.map((k) => ({ k, a: scoreOf(older, k), b: scoreOf(newer, k) })).filter((r) => (r.a ?? 0) >= 0.005 || (r.b ?? 0) >= 0.005);
  const cell = (v: number | null) => (v === null ? "None outlined" : `${Math.round(v * 100)}%`);
  return (
    <>
      <T size={layout.narrow ? 19 : 22}>{same ? `Both screenings gave the same result: ${names[0]}.` : `The result changed from ${names[0]} to ${names[1]}.`}</T>
      <View style={{ flexDirection: "row", gap: layout.narrow ? 12 : 28 }}>
        <Side item={older} result={a} layout={layout} />
        <Side item={newer} result={b} layout={layout} />
      </View>
      {rows.length > 0 && (
        <Card narrow={layout.narrow}>
          <CardTitle>How strongly each condition showed</CardTitle>
          <View style={s.row}><View style={{ flex: 1.4 }} /><T w={600} size={14} style={s.cell}>{day(older.created_at)}</T><T w={600} size={14} style={s.cell}>{day(newer.created_at)}</T></View>
          {rows.map((r) => (
            <View key={r.k} style={[s.row, s.line]}>
              <View style={{ flex: 1.4, flexDirection: "row", alignItems: "center", gap: 8 }}><Dot color={CONDITIONS[r.k].color} /><T size={15} style={{ flexShrink: 1 }}>{CONDITIONS[r.k].name}</T></View>
              <T size={15} style={s.cell}>{cell(r.a)}</T>
              <T size={15} style={s.cell}>{cell(r.b)}</T>
            </View>
          ))}
        </Card>
      )}
      <Message>A change here doesn't mean your teeth got better or worse. Light, angle and focus alone can change the result. A dentist can tell you what really changed.</Message>
    </>
  );
}

function Side({ item, result, layout }: { item: Saved; result: Result | null; layout: Layout }) {
  const router = useRouter();
  const c = CONDITIONS[item.condition];
  const ring = result && ringOf(result);
  return (
    <View style={{ flex: 1, minWidth: 0, gap: 12 }}>
      <T w={600} size={layout.narrow ? 15 : 17}>{day(item.created_at)}, {time(item.created_at)}</T>
      {result ? <ResultPicture result={result} layout={layout} compact /> : <View style={s.blank}><Loading label="Loading…" /></View>}
      <View style={{ gap: 4 }}>
        <T w={500} size={layout.narrow ? 19 : 26} style={{ lineHeight: layout.narrow ? 25 : 32 }}>{c.name}</T>
        {ring && <T size={15} color={C.ink2}>{ring.title} · {ring.pct}%</T>}
        <T size={15} color={C.ink2}>See a dentist: {URGENCY_LABELS[c.urgency.level - 1].toLowerCase()}</T>
      </View>
      <Btn label={layout.narrow ? "Open" : "Open this result"} variant="soft" size="sm" onPress={() => router.push(`/result/${item.id}`)} />
    </View>
  );
}

const s = StyleSheet.create({
  row: { flexDirection: "row", alignItems: "center", gap: 10 },
  line: { borderTopWidth: 1, borderTopColor: C.surface2, paddingVertical: 12, marginTop: 8 },
  cell: { flex: 1, textAlign: "right", fontVariant: ["tabular-nums"] },
  blank: { aspectRatio: 4 / 3, justifyContent: "center" },
});
