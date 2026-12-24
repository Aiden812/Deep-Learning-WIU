import { useSafeAreaInsets } from "react-native-safe-area-context";
import { ChatContext, type Topic } from "../state/chat";
import { useRouter } from "expo-router";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { KeyboardAvoidingView, Modal, Platform, ScrollView, Pressable, StyleSheet, TextInput, View } from "react-native";
import { api, errorText } from "../api";
import { range } from "./costs";
import { Message } from "./forms";
import { RoundBtn } from "./Shell";
import { Btn, T, open } from "./ui";
import { CONDITIONS } from "../data";
import { isCondition } from "../screening";
import { useAuth } from "../state/auth";
import { C, FONT } from "../theme";

type Citation = { n: number; title: string; section?: string; source?: string; url?: string };
type Answer = {
  mode: "llm" | "extractive" | "fixed"; route: "answer" | "emergency" | "refusal" | "unknown" | "empty"; answer: string; citations: Citation[]; notes: string[];
  show_cost: boolean; show_clinics: boolean; cost?: { pay_min: number; pay_max: number; has_items: boolean };
};
type Item = { n: number; question: string; answer: Answer | null; error: string | null };

export function ChatProvider({ children }: { children: ReactNode }) {
  const [topic, setTopic] = useState<Topic>();
  const [visible, setVisible] = useState(false);
  return <ChatContext.Provider value={(next = {}) => { setTopic(next); setVisible(true); }}>
    {children}
    {topic && <ChatPanel key={topic.id ?? "general"} params={topic} visible={visible} close={() => setVisible(false)} />}
  </ChatContext.Provider>;
}

function ChatPanel({ params, visible, close }: { params: Topic; visible: boolean; close: () => void }) {
  const router = useRouter();
  const insets = useSafeAreaInsets();
  const scroll = useRef<React.ComponentRef<typeof ScrollView>>(null);
  const condition = isCondition(params.condition) ? params.condition : null;
  const { prefs } = useAuth().user ?? { prefs: {} };
  const [items, setItems] = useState<Item[]>([]);
  const [text, setText] = useState("");
  const [ideas, setIdeas] = useState<string[]>([]);
  const [usesAi, setUsesAi] = useState<boolean | null>(null);
  const count = useRef(0);
  const busy = items.some((x) => !x.answer && !x.error);

  useEffect(() => {
    if (!visible) return;
    let live = true;
    api("GET", `/api/ask/suggestions${condition ? `?condition=${condition}` : ""}`)
      .then((r) => { if (live) { setIdeas(r.questions); setUsesAi(r.uses_ai); } }, () => { /* asking still works */ });
    return () => { live = false; };
  }, [condition, visible]);

  const ask = async (q: string) => {
    const question = q.trim();
    if (!question || busy) return;
    const n = ++count.current;
    setText("");
    setItems((cur) => [...cur, { n, question, answer: null, error: null }]);
    const done = (x: Partial<Item>) => setItems((cur) => cur.map((i) => (i.n === n ? { ...i, ...x } : i)));
    try {
      const history = items.flatMap((i) => i.answer
        ? [{ question: i.question, answer: i.answer.answer.slice(0, 1600) }] : []).slice(-4);
      done({ answer: await api<Answer>("POST", "/api/ask", { question, condition, history, ...prefs }) });
    } catch (e) {
      done({ error: errorText(e) });
      setText((draft) => draft || question);
    }
  };

  const result = condition ? CONDITIONS[condition].name : null;
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={close} onShow={() => scroll.current?.scrollToEnd({ animated: false })}>
      <View style={{ flex: 1, alignItems: "flex-end", backgroundColor: "rgba(23,21,19,0.28)" }}>
        <Pressable style={StyleSheet.absoluteFill} accessible={false} onPress={close} />
        <KeyboardAvoidingView behavior={Platform.OS === "ios" ? "padding" : undefined}
          style={{ width: "100%", maxWidth: 450, flex: 1, backgroundColor: C.bg, paddingTop: insets.top, paddingBottom: insets.bottom }}>
          <View style={[s.bar, { padding: 18, backgroundColor: C.surface }]}>
            <View style={{ flex: 1 }}>
              <T w={600} size={21} accessibilityRole="header">SmileCheck AI</T>
              <T size={14} color={C.ink2}>{result ? `Screening: ${result}` : "Dental questions"}</T>
            </View>
            {!!items.length && <Pressable disabled={busy} accessibilityRole="button" onPress={() => { setItems([]); setText(""); }} style={{ padding: 10 }}>
              <T size={15} color={busy ? C.ink3 : C.ink}>Clear</T>
            </Pressable>}
            <RoundBtn icon="x" label="Close chat" onPress={close} />
          </View>
          <ScrollView ref={scroll} style={{ flex: 1 }} keyboardShouldPersistTaps="handled" contentContainerStyle={{ padding: 20, gap: 24 }}
            onContentSizeChange={() => { if (items.length) scroll.current?.scrollToEnd({ animated: false }); }}>
            {!items.length && <View style={{ gap: 18, paddingTop: 16 }}>
              <T size={26} w={500}>{result ? "What would you like to know about your result?" : "What’s on your mind about your teeth?"}</T>
              <T size={16} color={C.ink2}>Ask about symptoms, treatment or costs in Singapore. I’ll show you the sources behind each answer.</T>
              <View style={s.ideas}>{ideas.map((q) => <Pressable key={q} accessibilityRole="button" onPress={() => ask(q)}
                style={({ pressed }) => [s.idea, pressed && { backgroundColor: C.peach2 }]}><T w={500} size={15}>{q}</T></Pressable>)}</View>
            </View>}
            {items.map((x) => <View key={x.n} style={{ gap: 14 }}>
              <View style={{ alignSelf: "flex-end", maxWidth: "90%", padding: 14, borderRadius: 20, borderBottomRightRadius: 4, backgroundColor: C.dark }}>
                <T size={16} color={C.onDark}>{x.question}</T>
              </View>
              {!x.answer && !x.error && <T color={C.ink2} accessibilityLiveRegion="polite">Checking dental references…</T>}
              {x.error && <Message tone="error">{x.error}</Message>}
              {x.answer?.mode === "extractive" && <T size={14} color={C.ink2}>Reference excerpts · No AI reply</T>}
              {x.answer && <Reply a={x.answer} onCost={params.id ? () => { close(); router.navigate(`/result/${params.id}/cost`); } : undefined}
                onClinics={() => { close(); router.navigate(params.id ? `/result/${params.id}/clinics` : "/clinics"); }} />}
            </View>)}
          </ScrollView>
          <View style={{ padding: 16, gap: 10, backgroundColor: C.surface }}>
            <View style={s.bar}>
              <TextInput value={text} onChangeText={setText} onSubmitEditing={() => ask(text)} placeholder={items.length ? "Ask a follow-up…" : "Ask about your teeth…"}
                placeholderTextColor={C.ink3} maxLength={500} accessibilityLabel="Your question" returnKeyType="send" style={s.input} />
              <View pointerEvents={busy || !text.trim() ? "none" : "auto"} style={{ opacity: busy || !text.trim() ? 0.45 : 1 }}>
                <RoundBtn icon="send" label="Send question" onPress={() => ask(text)} />
              </View>
            </View>
            <T size={13} color={C.ink3}>{usesAi === null ? "" : usesAi ? "AI uses recent messages. " : "Reference mode. "}Leave out personal details. Not a diagnosis.</T>
          </View>
        </KeyboardAvoidingView>
      </View>
    </Modal>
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
  idea: { minHeight: 44, justifyContent: "center", paddingHorizontal: 18, paddingVertical: 8, borderRadius: 22, backgroundColor: C.peach },
});
