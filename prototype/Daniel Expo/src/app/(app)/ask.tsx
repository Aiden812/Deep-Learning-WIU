/* Questions about a result, or about teeth in general. Newest answer first; nothing is kept. */
import { useLocalSearchParams, useRouter } from "expo-router";
import { useEffect, useRef, useState } from "react";
import { Pressable, StyleSheet, TextInput, View } from "react-native";
import { api, errorText } from "../../api";
import { range } from "../../components/costs";
import { Message } from "../../components/forms";
import { Page, RoundBtn } from "../../components/Shell";
import { Btn, Card, T, open } from "../../components/ui";
import { CONDITIONS } from "../../data";
import { isCondition } from "../../screening";
import { useAuth } from "../../state/auth";
import { C, FONT } from "../../theme";

type Citation = { n: number; title: string; section?: string; source?: string; url?: string };
type Answer = {
  route: "answer" | "emergency" | "refusal" | "unknown" | "empty"; answer: string; citations: Citation[]; notes: string[];
  show_cost: boolean; show_clinics: boolean; cost?: { pay_min: number; pay_max: number; has_items: boolean };
};
type Item = { n: number; question: string; answer: Answer | null; error: string | null };

export default function Ask() {
  const router = useRouter();
  const params = useLocalSearchParams<{ condition?: string; id?: string }>();
  const condition = isCondition(params.condition) ? params.condition : null;
  const { prefs } = useAuth().user ?? { prefs: {} };
  const [items, setItems] = useState<Item[]>([]);
  const [text, setText] = useState("");
  const [ideas, setIdeas] = useState<string[]>([]);
  const [usesAi, setUsesAi] = useState(false);
  const count = useRef(0);
  const busy = items.some((x) => !x.answer && !x.error);

  useEffect(() => {
    let live = true;
    api("GET", `/api/ask/suggestions${condition ? `?condition=${condition}` : ""}`)
      .then((r) => { if (live) { setIdeas(r.questions); setUsesAi(r.uses_ai); } }, () => { /* asking still works */ });
    return () => { live = false; };
  }, [condition]);

  const ask = async (q: string) => {
    const question = q.trim();
    if (!question || busy) return;
    const n = ++count.current;
    setText("");
    setItems((cur) => [{ n, question, answer: null, error: null }, ...cur]);
    const done = (x: Partial<Item>) => setItems((cur) => cur.map((i) => (i.n === n ? { ...i, ...x } : i)));
    try {
      done({ answer: await api<Answer>("POST", "/api/ask", { question, condition, ...prefs }) });
    } catch (e) {
      done({ error: errorText(e) });
      setText(question);
    }
  };

  const asked = new Set(items.map((x) => x.question));
  const left = ideas.filter((q) => !asked.has(q));
  const result = condition ? CONDITIONS[condition].name.toLowerCase() : null;
  return (
    <Page title="Ask a question" width={760} back={() => (router.canGoBack() ? router.back() : router.replace("/"))}
      intro={condition && condition !== "normal" && condition !== "check" ? `About ${result}, treatment or costs.` : "About teeth, treatment or costs."}
      footer={
        <View style={{ flex: 1, gap: 6 }}>
          <View style={s.bar}>
            <TextInput value={text} onChangeText={setText} onSubmitEditing={() => ask(text)} placeholder="Type your question" placeholderTextColor={C.ink3} maxLength={500}
              accessibilityLabel="Your question" returnKeyType="send" style={s.input} />
            <RoundBtn icon="send" label="Send question" onPress={() => ask(text)} />
          </View>
          <T size={13} color={C.ink3}>{usesAi ? "An AI service writes the answers from our references. " : ""}Don't include names or NRIC numbers. Not a diagnosis.</T>
        </View>
      }>
      {(layout) => (
        <>
          {left.length > 0 && (
            <View style={s.ideas}>
              {left.map((q) => (
                <Pressable key={q} accessibilityRole="button" onPress={() => ask(q)} disabled={busy}
                  style={({ hovered, pressed }: any) => [s.idea, (hovered || pressed) && { backgroundColor: C.peach }, busy && { opacity: 0.6 }]}>
                  <T w={500} size={15}>{q}</T>
                </Pressable>
              ))}
            </View>
          )}
          {items.map((x) => (
            <Card key={x.n} narrow={layout.narrow} style={{ gap: 14 }}>
              <T w={600} size={19}>{x.question}</T>
              {!x.answer && !x.error && <T color={C.ink2} accessibilityLiveRegion="polite">Looking it up…</T>}
              {x.error && <Message tone="error">{x.error}</Message>}
              {x.answer && <Reply a={x.answer} onCost={params.id ? () => router.replace(`/result/${params.id}/cost`) : undefined}
                onClinics={() => (params.id ? router.replace(`/result/${params.id}/clinics`) : router.dismissTo("/clinics"))} />}
            </Card>
          ))}
        </>
      )}
    </Page>
  );
}

function Reply({ a, onCost, onClinics }: { a: Answer; onCost?: () => void; onClinics: () => void }) {
  if (a.route === "emergency") return <Message tone="error" action={<Btn label="Call 995" icon="siren" size="sm" onPress={() => open("tel:995")} style={{ backgroundColor: C.u4 }} />}>{a.answer}</Message>;
  return (
    <View style={{ gap: 14 }} accessibilityLiveRegion="polite">
      <T>{a.answer}</T>
      {a.notes.map((n) => <T key={n} size={14} color={C.ink2}>{n}</T>)}
      {a.cost?.has_items && <T>For your likely visit, you may pay <T w={600}>{range(a.cost.pay_min, a.cost.pay_max)}</T>. An estimate, not a quote.</T>}
      {((a.show_cost && onCost) || a.show_clinics) && (
        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 10 }}>
          {a.show_cost && onCost && <Btn label="See the cost estimate" icon="wallet" variant="soft" size="sm" onPress={onCost} />}
          {a.show_clinics && <Btn label="Find a clinic" icon="map-pin" variant="soft" size="sm" onPress={onClinics} />}
        </View>
      )}
      {a.citations.length > 0 && (
        <View style={{ gap: 6 }}>
          <T w={600} size={14}>Sources</T>
          {a.citations.map((c) => {
            const label = `[${c.n}] ${c.title}${c.section ? `, ${c.section}` : ""}${c.source ? ` (${c.source})` : ""}`;
            const web = c.url && /^https?:\/\//.test(c.url) ? c.url : null;
            return <T key={c.n} size={14} color={C.ink2} accessibilityRole={web ? "link" : undefined} onPress={web ? () => open(web) : undefined} style={web && { textDecorationLine: "underline" }}>{label}</T>;
          })}
        </View>
      )}
    </View>
  );
}

const s = StyleSheet.create({
  bar: { flexDirection: "row", alignItems: "center", gap: 10 },
  input: { flex: 1, minWidth: 0, minHeight: 48, borderRadius: 24, paddingHorizontal: 20, backgroundColor: C.bg, borderWidth: 1.5, borderColor: "#cbbcaf", fontFamily: FONT[400], fontSize: 17, color: C.ink },
  ideas: { flexDirection: "row", flexWrap: "wrap", gap: 10 },
  idea: { minHeight: 44, justifyContent: "center", paddingHorizontal: 18, paddingVertical: 8, borderRadius: 22, backgroundColor: C.surface2 },
});
