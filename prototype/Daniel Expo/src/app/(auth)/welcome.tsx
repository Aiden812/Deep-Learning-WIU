/* The signed-out front page: what a check looks for, how it goes, what comes after, and its limits.
   Condition wording and pictures come from data.ts and art.ts, so they match the result pages. */
import { useRouter } from "expo-router";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Animated, Image, Pressable, StyleSheet, View } from "react-native";
import { conditionArt } from "../../art";
import { PHOTO_NOTICE } from "../../components/Consent";
import { Message } from "../../components/forms";
import { Collapse, EASE, Enter, Reveal, Reveals, useGlide, useReducedMotion, useReveals } from "../../components/motion";
import { HeroArt, Page, SafetyLine } from "../../components/Shell";
import { Btn, Dot, EASED, T, isWeb, type Layout } from "../../components/ui";
import { CLASS_ORDER, CONDITIONS, URGENCY_COLORS, type ConditionKey } from "../../data";
import { Icon, type IconName } from "../../icons";
import { useAuth } from "../../state/auth";
import { useServer } from "../../state/server";
import { C, FONT, R, SHADOW } from "../../theme";

const LOOKS_FOR = CLASS_ORDER.filter((k) => k !== "normal");

const STEPS: { title: string; text: string }[] = [
  { title: "Add a photo", text: "Take one or upload it. Bright light, lips back, and close enough to fill the frame. A short video works too." },
  { title: "We check it", text: "First that we can see your teeth clearly, then for signs of the five conditions. If a photo is too hard to read, we'll ask for another." },
  { title: "See what to do next", text: "You get the finding in plain words, how soon to act on it, and where you can get it looked at." },
];

const QUESTIONS: { q: string; a: string }[] = [
  { q: "Is this a diagnosis?", a: "No. It's a screening aid that points out what a photo looks like. Only a dentist can tell you what it is, and SmileCheck never suggests medicine." },
  { q: "Can it get things wrong?", a: "Yes. It learned from public photo collections, not from patients in Singapore, and poor light makes it less reliable. It can't see gum disease, so keep going for check-ups even if your photo looks healthy." },
  { q: "What happens to my photos?", a: `${PHOTO_NOTICE} If you choose to save a result, one photo is kept with it. Your photos aren't used to train the model.` },
  { q: "Do I have to save my results?", a: "No. Saving is off unless you turn it on. You can save a single result, change your mind later, download your data, or delete everything from your account." },
  { q: "When should I skip this and get help?", a: "If you have a swollen face, heavy bleeding, an injury, or trouble breathing or swallowing. Don't wait for a photo check: call 995." },
];

export default function Welcome() {
  const router = useRouter();
  const { expired } = useAuth();
  const { status, meta } = useServer();
  const { checks, onScroll } = useReveals();
  // Shown unless the server says it can't do them.
  const after: { icon: IconName; title: string; text: string }[] = [
    ...(meta?.features?.cost !== false ? [{ icon: "wallet" as const, title: "What it may cost", text: "An estimate after CHAS subsidies and MediSave, based on your card and age." }] : []),
    { icon: "map-pin", title: "Where to go", text: "CHAS clinics, polyclinics and specialists on a map, starting from your area." },
    ...(meta?.features?.ask !== false ? [{ icon: "sparkles" as const, title: "Answers from SmileCheck AI", text: "Ask about your result, treatments or costs, and keep the conversation going." }] : []),
    { icon: "compare", title: "A history to compare", text: "Save results if you like, then put two side by side to see what changed." },
  ];
  const link = (label: string, href: "/privacy" | "/terms" | "/server") => (
    <T w={500} size={15} accessibilityRole="link" onPress={() => router.push(href)} style={s.link}>{label}</T>
  );
  return (
    <Page title="Welcome" hideTitle onScroll={onScroll}>
      {(layout) => {
        const { narrow } = layout;
        const h1 = narrow ? 42 : Math.min(76, Math.max(44, layout.width * 0.054));
        const stagger = (i: number) => (narrow ? 0 : i * 110); // side by side, one after another
        return (
          <Reveals value={checks}>
            {expired && <Message>You've been signed out. Please sign in again.</Message>}
            {status === "down" && (
              <Message tone="error" action={<Btn label="Server settings" icon="server" variant="soft" size="sm" onPress={() => router.push("/server")} />}>
                We can't reach the screening server, so signing in won't work yet.
              </Message>
            )}
            <View style={[s.hero, { padding: narrow ? 28 : 56, flexDirection: narrow ? "column" : "row", minHeight: narrow ? 0 : 460 }]}>
              {narrow && <HeroArt enter style={{ width: "100%", maxWidth: 335, alignSelf: "center" }} />}
              <View style={{ flex: narrow ? undefined : 1.25, justifyContent: "center", zIndex: 1 }}>
                <Enter><T w={300} size={h1} color={C.onDark} accessibilityRole="header" style={{ letterSpacing: -h1 * 0.045, lineHeight: h1 * 1.04 }}>
                  {narrow ? "Check your teeth in a minute" : "Check your teeth\nin a minute"}
                </T></Enter>
                <Enter delay={120}><T size={narrow ? 17 : 20} color={C.onDark2} style={{ maxWidth: 420, marginTop: 20 }}>
                  Add a photo. See what it looks like, how urgent it is, what it may cost and where to go.
                </T></Enter>
                <Enter delay={240} style={s.buttons}>
                  <Btn label="Create account" variant="light" onPress={() => router.push("/sign-up")} />
                  <Btn label="Sign in" onPress={() => router.push("/sign-in")} style={{ backgroundColor: C.dark3 }} />
                </Enter>
              </View>
              {!narrow && <HeroArt enter style={{ flex: 1 }} />}
            </View>
            <SafetyLine />

            <View style={{ gap: narrow ? 56 : 88, paddingVertical: narrow ? 28 : 52 }}>
              <Reveal style={{ gap: narrow ? 20 : 32 }}>
                <Heading layout={layout} text="Five things it looks for">Pick one to see what it is and how soon it needs a dentist.</Heading>
                <Explorer layout={layout} />
              </Reveal>

              <View style={{ gap: narrow ? 24 : 36 }}>
                <Reveal><Heading layout={layout} text="How a check works" /></Reveal>
                <View style={{ flexDirection: narrow ? "column" : "row", gap: narrow ? 24 : 40 }}>
                  {STEPS.map((x, i) => (
                    <Reveal key={x.title} delay={stagger(i)} style={narrow ? s.stepRow : { flex: 1, gap: 12 }}>
                      <T w={300} size={narrow ? 44 : 64} color={C.check} style={{ lineHeight: narrow ? 46 : 66, width: narrow ? 40 : undefined }}>{i + 1}</T>
                      <View style={[{ gap: 4 }, narrow && { flex: 1 }]}>
                        <T w={500} size={20}>{x.title}</T>
                        <T color={C.ink2}>{x.text}</T>
                      </View>
                    </Reveal>
                  ))}
                </View>
              </View>

              <Split layout={layout} title="After your result" intro="What you can do once you know.">
                {after.map((x, i) => (
                  <Reveal key={x.title} delay={i * 60} style={[s.after, i > 0 && s.rule]}>
                    <View style={s.icon}><Icon name={x.icon} size={22} /></View>
                    <View style={{ flex: 1, gap: 2 }}><T w={500} size={19}>{x.title}</T><T color={C.ink2}>{x.text}</T></View>
                  </Reveal>
                ))}
              </Split>

              <Split layout={layout} title="Before you start" intro="What it can and can't do, and what happens to your photos.">
                <Reveal><Questions /></Reveal>
              </Split>
            </View>

            <Reveal style={[s.closing, { padding: narrow ? 28 : 48, flexDirection: narrow ? "column" : "row", alignItems: narrow ? "stretch" : "center" }]}>
              <View style={{ flex: narrow ? undefined : 1, gap: 8 }}>
                <T w={400} size={narrow ? 30 : 40} accessibilityRole="header" {...LEVEL_2} style={{ letterSpacing: -1, lineHeight: narrow ? 35 : 46 }}>Got a minute now?</T>
                <T color={C.ink2} style={{ maxWidth: 560 }}>All you need is an email address and a clear photo of your teeth.</T>
              </View>
              <Btn label="Create account" size="lg" onPress={() => router.push("/sign-up")} style={!narrow && { alignSelf: "center" }} />
            </Reveal>

            <View style={s.footer}>
              <View style={s.links}>
                {link("How we use your data", "/privacy")}
                {link("Terms of Service", "/terms")}
                {link("Server settings", "/server")}
              </View>
              <T size={14} color={C.ink3}>IT2226 student prototype. A screening aid only.</T>
            </View>
          </Reveals>
        );
      }}
    </Page>
  );
}

// React Native's types don't know aria-level; the web needs it to make these h2 rather than h1.
const LEVEL_2 = { "aria-level": 2 } as object;

function Heading({ layout, text, children }: { layout: Layout; text: string; children?: ReactNode }) {
  const size = layout.narrow ? 30 : 42;
  return (
    <View style={{ gap: 8 }}>
      <T w={400} size={size} accessibilityRole="header" {...LEVEL_2} style={{ letterSpacing: -size * 0.028, lineHeight: size * 1.14 }}>{text}</T>
      {children ? <T color={C.ink2} style={{ maxWidth: 520 }}>{children}</T> : null}
    </View>
  );
}

/* A heading on the left with its list on the right; stacked when there's no room. */
function Split({ layout, title, intro, children }: { layout: Layout; title: string; intro: string; children: ReactNode }) {
  return (
    <View style={layout.wide ? { flexDirection: "row", gap: 64 } : { gap: layout.narrow ? 16 : 24 }}>
      <Reveal style={layout.wide && { flex: 1 }}><Heading layout={layout} text={title}>{intro}</Heading></Reveal>
      <View style={layout.wide && { flex: 1.6, marginTop: -10 }}>{children}</View>
    </View>
  );
}

function Explorer({ layout }: { layout: Layout }) {
  const [key, setKey] = useState(LOOKS_FOR[0]);
  const { narrow, wide } = layout;
  const c = CONDITIONS[key];
  const pill = usePill(key);
  const fact = (label: string, value: string, dot?: string) => (
    <View style={{ flex: narrow ? undefined : 1, gap: 2 }}>
      <T size={14} color={C.ink2}>{label}</T>
      <View style={{ flexDirection: "row", gap: 8 }}>
        {dot && <View style={{ marginTop: 8 }}><Dot color={dot} /></View>}
        <T w={500} style={{ flexShrink: 1 }}>{value}</T>
      </View>
    </View>
  );
  return (
    <View style={{ flexDirection: wide ? "row" : "column", gap: wide ? 32 : 16 }}>
      <View role="tablist" aria-label="Conditions" style={wide ? { flex: 1, gap: 6, justifyContent: "space-between" } : s.tabsWrap}>
        {/* Chips keep their own background, drawn first, so the dark pill can slide over them. */}
        {!wide && LOOKS_FOR.map((k) => pill.rects[k] && <View key={k} style={[s.chipBack, box(pill.rects[k])]} />)}
        <Animated.View pointerEvents="none" style={[s.pill, { borderRadius: wide ? R.sm : 22 }, pill.style]} />
        {/* Keyed by width: on the web, a tab that moves without changing size isn't measured again. */}
        {LOOKS_FOR.map((k) => <Tab key={`${k}-${layout.width}`} name={CONDITIONS[k].name} on={k === key} wide={wide} onPress={() => setKey(k)} onRect={(r) => pill.measure(k, r)} />)}
      </View>
      <View role="tabpanel" aria-label={c.name} style={[s.panel, wide ? { flex: 2.2, boxShadow: SHADOW.raise } : { boxShadow: SHADOW.raiseSm }, { padding: narrow ? 24 : 36, gap: narrow ? 20 : 36, flexDirection: narrow ? "column" : "row", minHeight: narrow ? 494 : 340 }]}>
        <View style={[s.art, { width: narrow ? 190 : wide ? 260 : 220 }]}>
          {LOOKS_FOR.map((k) => <Drawing key={k} name={k} on={k === key} />)}
        </View>
        <View key={key} style={{ flex: narrow ? undefined : 1, justifyContent: "center", gap: 20 }}>
          <Enter from={12} style={{ gap: 6 }}>
            <T w={500} size={narrow ? 24 : 28} style={{ letterSpacing: -0.4, lineHeight: narrow ? 30 : 34 }}>{c.name}</T>
            <T>{c.what}</T>
          </Enter>
          <Enter from={12} delay={80} style={{ flexDirection: narrow ? "column" : "row", gap: narrow ? 14 : 24 }}>
            {fact("How soon", c.urgency.title, URGENCY_COLORS[c.urgency.level - 1])}
            {fact("Likely visit", c.procedure)}
          </Enter>
        </View>
      </View>
    </View>
  );
}

type Rect = { x: number; y: number; width: number; height: number };
const box = (r: Rect) => ({ left: r.x, top: r.y, width: r.width, height: r.height });

/* The dark highlight that slides to the picked tab. It jumps, without sliding, when the tabs themselves move. */
function usePill(key: ConditionKey) {
  const [rects, setRects] = useState<Partial<Record<ConditionKey, Rect>>>({});
  const at = useRef({ left: new Animated.Value(0), top: new Animated.Value(0), width: new Animated.Value(0), height: new Animated.Value(0) }).current;
  const last = useRef<ConditionKey | null>(null);
  const still = useReducedMotion();
  const r = rects[key];
  useEffect(() => {
    if (!r) return;
    const to = box(r), sides = Object.keys(at) as (keyof typeof at)[];
    const slide = last.current !== null && last.current !== key && !still;
    last.current = key;
    if (!slide) return sides.forEach((k) => at[k].setValue(to[k]));
    const move = Animated.parallel(sides.map((k) => Animated.timing(at[k], { toValue: to[k], duration: 340, easing: EASE, useNativeDriver: false })));
    move.start();
    return () => move.stop();
  }, [key, r?.x, r?.y, r?.width, r?.height]);
  return { rects, style: at, measure: (k: ConditionKey, rect: Rect) => setRects((all) => ({ ...all, [k]: rect })) };
}

function Tab({ name, on, wide, onPress, onRect }: { name: string; on: boolean; wide: boolean; onPress: () => void; onRect: (r: Rect) => void }) {
  const t = useGlide(on, { duration: 220 });
  return (
    <Pressable role="tab" aria-selected={on} accessibilityLabel={name} onPress={onPress} onLayout={(e) => onRect(e.nativeEvent.layout)}
      style={({ hovered }: any) => [wide ? s.tabWide : s.tab, isWeb && EASED, hovered && !on && { backgroundColor: C.peach }]}>
      <Animated.Text style={{ fontFamily: FONT[500], fontSize: wide ? 24 : 15, lineHeight: wide ? 36 : 23, color: t.interpolate({ inputRange: [0, 1], outputRange: [C.ink, C.onDark] }) }}>{name}</Animated.Text>
      {wide && <Animated.View style={{ opacity: t, transform: [{ translateX: t.interpolate({ inputRange: [0, 1], outputRange: [-10, 0] }) }] }}><Icon name="chevron-right" size={22} color={C.onDark} /></Animated.View>}
    </Pressable>
  );
}

/* All five drawings stay loaded, stacked, so picking one cross-fades without a gap. */
function Drawing({ name, on }: { name: ConditionKey; on: boolean }) {
  const t = useGlide(on, { duration: 420, driver: true });
  return (
    <Animated.View aria-hidden={!on} accessibilityElementsHidden={!on} importantForAccessibility={on ? "auto" : "no-hide-descendants"}
      style={[StyleSheet.absoluteFill, { opacity: t, transform: [{ scale: t.interpolate({ inputRange: [0, 1], outputRange: [0.88, 1] }) }] }]}>
      <Image source={conditionArt[name]} resizeMode="contain" accessibilityLabel={`Drawing of ${CONDITIONS[name].name.toLowerCase()}`} style={{ width: "100%", height: "100%" }} />
    </Animated.View>
  );
}

function Chevron({ up }: { up: boolean }) {
  const t = useGlide(up, { duration: 320, driver: true });
  return (
    <Animated.View style={{ transform: [{ rotate: t.interpolate({ inputRange: [0, 1], outputRange: ["0deg", "180deg"] }) }] }}>
      <Icon name="chevron-down" size={22} color={C.ink2} />
    </Animated.View>
  );
}

function Questions() {
  const [open, setOpen] = useState<number | null>(0);
  return (
    <View>
      {QUESTIONS.map((x, i) => {
        const on = open === i;
        return (
          <View key={x.q} style={i > 0 && s.rule}>
            <Pressable role="button" aria-expanded={on} onPress={() => setOpen(on ? null : i)} style={s.question}>
              <T w={500} size={19} style={{ flex: 1 }}>{x.q}</T>
              <Chevron up={on} />
            </Pressable>
            <Collapse open={on}><T color={C.ink2} style={{ paddingBottom: 22, paddingRight: 36, maxWidth: 640 }}>{x.a}</T></Collapse>
          </View>
        );
      })}
    </View>
  );
}

const s = StyleSheet.create({
  hero: { backgroundColor: C.dark, borderRadius: R.lg, overflow: "hidden", gap: 24 },
  buttons: { flexDirection: "row", flexWrap: "wrap", gap: 12, marginTop: 28 },
  tabsWrap: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  tab: { minHeight: 44, justifyContent: "center", paddingHorizontal: 16, borderRadius: 22 },
  tabWide: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", minHeight: 60, paddingHorizontal: 22, borderRadius: R.sm },
  pill: { position: "absolute", backgroundColor: C.dark },
  chipBack: { position: "absolute", borderRadius: 22, backgroundColor: C.surface },
  panel: { backgroundColor: C.surface, borderRadius: R.lg },
  art: { aspectRatio: 1, alignSelf: "center" },
  stepRow: { flexDirection: "row", gap: 16 },
  after: { flexDirection: "row", gap: 16, alignItems: "flex-start", paddingVertical: 20 },
  rule: { borderTopWidth: 1, borderTopColor: "#dccfc4" },
  icon: { width: 48, height: 48, borderRadius: 16, alignItems: "center", justifyContent: "center", backgroundColor: C.peach },
  question: { flexDirection: "row", alignItems: "center", gap: 14, minHeight: 64, paddingVertical: 14 },
  closing: { backgroundColor: C.peach, borderRadius: R.lg, gap: 24 },
  footer: { gap: 8 },
  links: { flexDirection: "row", flexWrap: "wrap", columnGap: 24 },
  link: { textDecorationLine: "underline", paddingVertical: 8 },
});