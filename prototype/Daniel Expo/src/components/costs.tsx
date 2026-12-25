/* The three questions a cost estimate needs (shared with Profile), and the estimate itself. */
import { useEffect, useState } from "react";
import { StyleSheet, View } from "react-native";
import { api, errorText } from "../api";
import { Icon } from "../icons";
import type { Prefs } from "../state/auth";
import { C, R } from "../theme";
import { Choice, Loading, Message } from "./forms";
import { Enter } from "./motion";
import { Btn, Card, CardTitle, T, open, type Layout } from "./ui";

export function CostQuestions({ prefs, onChange }: { prefs: Prefs; onChange: (p: Prefs) => void }) {
  return (
    <View style={{ gap: 24 }}>
      <Choice label="Are you a Singapore Citizen?" value={prefs.residency} onChange={(residency) => onChange({ residency })}
        options={[["citizen", "Citizen"], ["pr", "Permanent Resident"], ["foreigner", "Pass holder or visitor"]]} />
      {prefs.residency === "citizen" && (
        <Enter><Choice label="Which card do you have?" hint="It lowers the price at CHAS dental clinics." value={prefs.tier} onChange={(tier) => onChange({ tier })}
          options={[["blue", "CHAS Blue"], ["orange", "CHAS Orange"], ["green", "CHAS Green"], ["merdeka", "Merdeka"], ["pioneer", "Pioneer"], ["none", "No card"], ["unknown", "Not sure"]]} /></Enter>
      )}
      <Choice label="How old are you?" hint="From 60, MediSave can help with some treatments." value={prefs.age} onChange={(age) => onChange({ age })}
        options={[["under60", "Under 60"], ["60plus", "60 or older"]]} />
    </View>
  );
}

export const costReady = (p: Prefs) => !!p.residency && !!p.age && (p.residency !== "citizen" || !!p.tier);

const S$ = (n: number) => `S$${n.toLocaleString("en-SG", { minimumFractionDigits: Number.isInteger(n) ? 0 : 2, maximumFractionDigits: 2 })}`;
export const range = (a: number, b: number) => (a === b ? S$(a) : `${S$(a)} to ${S$(b)}`);

type Line = { id: string; name: string; plain: string; fee_min: number; fee_max: number; subsidy: number; medisave: number; pay_min: number; pay_max: number; claim_limit?: string | null; range_note?: string | null };
type Group = { label?: string; lines: Line[]; total: { pay_min: number; pay_max: number } };
type Estimate = { likely: Group; later: Group[]; notes: string[]; sources: Record<string, { title: string; url: string; checked: string }>; routine_visit: boolean };

function Lines({ group }: { group: Group }) {
  return (
    <View>
      {group.lines.map((l) => (
        <View key={l.id} style={s.line}>
          <View style={{ flex: 1, minWidth: 0, gap: 2 }}>
            <T w={600}>{l.name}</T>
            <T size={15} color={C.ink2}>{l.plain}</T>
            <T size={14} color={C.ink2}>
              Usual fee {range(l.fee_min, l.fee_max)}
              {l.subsidy > 0 ? ` · CHAS takes off up to ${S$(l.subsidy)}` : ""}
              {l.medisave > 0 ? ` · MediSave up to ${S$(l.medisave)}` : ""}
            </T>
            {l.claim_limit ? <T size={14} color={C.ink3}>CHAS limit: {l.claim_limit}</T> : null}
            {l.range_note ? <T size={14} color={C.ink3}>{l.range_note}</T> : null}
          </View>
          <T w={600} style={s.money}>{range(l.pay_min, l.pay_max)}</T>
        </View>
      ))}
    </View>
  );
}

export function CostEstimate({ condition, prefs, layout }: { condition: string; prefs: Prefs; layout: Layout }) {
  const [est, setEst] = useState<Estimate | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tries, setTries] = useState(0);
  const { residency, tier, age } = prefs;
  useEffect(() => {
    let live = true;
    setError(null);
    api<Estimate>("POST", "/api/estimate", { condition, residency, tier: residency === "citizen" ? tier : "none", age })
      .then((e) => live && setEst(e), (e) => live && setError(errorText(e)));
    return () => { live = false; };
  }, [condition, residency, tier, age, tries]);

  if (error) return <Message tone="error" action={<Btn label="Try again" icon="refresh" variant="soft" size="sm" onPress={() => setTries(tries + 1)} />}>{error}</Message>;
  if (!est) return <Loading label="Working it out…" />;
  const { likely, later } = est;
  return (
    <Enter style={{ gap: layout.narrow ? 20 : 28 }}>
      <Card narrow={layout.narrow} style={{ gap: 14 }}>
        <T color={C.ink2}>{est.routine_visit ? "We couldn't tell which condition it is, so this is for a routine check-up and cleaning. You may pay" : likely.lines.length ? "For the visit you'd likely need, you may pay" : "For now, you may pay"}</T>
        <Enter key={`${likely.total.pay_min}-${likely.total.pay_max}`} from={14}><T w={500} size={layout.narrow ? 34 : 46} accessibilityLiveRegion="polite" style={{ letterSpacing: -1, lineHeight: layout.narrow ? 40 : 52 }}>
          {likely.lines.length ? range(likely.total.pay_min, likely.total.pay_max) : "Nothing"}
        </T></Enter>
        <T size={15} color={C.ink2}>An estimate, not a quote. Ask the clinic for its price first.</T>
        <Lines group={likely} />
      </Card>
      {later.map((g) => (
        <Card key={g.label} narrow={layout.narrow}>
          <CardTitle>{g.label}</CardTitle>
          <Lines group={g} />
          {g.lines.length > 1 && <View style={[s.line, { alignItems: "center" }]}><T w={600} style={{ flex: 1 }}>Together</T><T w={600} style={s.money}>{range(g.total.pay_min, g.total.pay_max)}</T></View>}
        </Card>
      ))}
      <View style={{ gap: 10 }}>
        <T w={500} size={20}>Good to know</T>
        {est.notes.map((n) => <View key={n} style={{ flexDirection: "row", gap: 10 }}><View style={{ marginTop: 4 }}><Icon name="info" size={16} color={C.ink2} /></View><T size={15} color={C.ink2} style={{ flex: 1 }}>{n}</T></View>)}
      </View>
      <View style={{ gap: 8 }}>
        <T w={500} size={20}>Where these figures come from</T>
        {Object.entries(est.sources).map(([k, x]) => (
          <T key={k} size={14} color={C.ink2} accessibilityRole="link" onPress={() => open(x.url)} style={{ textDecorationLine: "underline" }}>{x.title}. Checked {x.checked}.</T>
        ))}
      </View>
    </Enter>
  );
}

const s = StyleSheet.create({
  line: { flexDirection: "row", gap: 12, paddingVertical: 14, borderTopWidth: 1, borderTopColor: C.surface2, borderRadius: R.sm },
  money: { fontVariant: ["tabular-nums"], maxWidth: "45%", textAlign: "right" },
});
