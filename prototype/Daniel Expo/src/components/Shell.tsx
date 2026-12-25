/* The frame every page sits in: header (brand, tabs on wide screens, 995), the guided-flow steps,
   scrolling content, and the Back / Next bar. The phone tab bar is TabBar, drawn by (tabs)/_layout. */
import { useIsFocused, useNavigation, usePathname, useRouter, type Href } from "expo-router";
import { Children, Fragment, isValidElement, useEffect, useLayoutEffect, useRef, useState, type ReactElement, type ReactNode } from "react";
import { Animated, Easing, Image, type StyleProp, type ViewStyle, KeyboardAvoidingView, ScrollView, StyleSheet, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { SvgXml } from "react-native-svg";
import { BRAND_TOOTH } from "../art";
import type { IconName } from "../icons";
import { Icon } from "../icons";
import type { Topic } from "../state/chat";
import { useAuth } from "../state/auth";
import { C, FONT, MAXW, R, SHADOW } from "../theme";
import { ArrivalProvider, Arriving, EASE, Press, Reveals, RiseLate, useArrival, useGlide, usePill, useReducedMotion, useReveals, type Rect } from "./motion";
import { LAUNCHER_ROOM, SmileyLauncher, useSmiley } from "./Smiley";
import { Btn, NarrowProvider, T, isWeb, open, useLayout, type Layout } from "./ui";

export const TABS: { href: "/" | "/history" | "/clinics" | "/account"; label: string; icon: IconName }[] = [
  { href: "/", label: "Home", icon: "house" },
  { href: "/history", label: "History", icon: "history" },
  { href: "/clinics", label: "Clinics", icon: "map-pin" },
  { href: "/account", label: "Account", icon: "circle-user" },
];

/* How whole screens move on phones. The web has no such movement: there, Page moves its own content. */
export const STACK = { headerShown: false, contentStyle: { backgroundColor: C.bg }, animation: "slide_from_right" } as const;

const gutter = (l: Layout) => (l.narrow ? 16 : Math.min(40, Math.max(16, l.width * 0.03)));

/* ---------- Header ---------- */
function Header({ layout, tabs, back }: { layout: Layout; tabs: boolean; back?: () => void }) {
  const insets = useSafeAreaInsets();
  const router = useRouter();
  const { user } = useAuth();
  return (
    <View style={[s.topbar, { paddingTop: insets.top + 12, paddingHorizontal: gutter(layout) }]}>
      {back && <RoundBtn icon="arrow-left" label="Back" onPress={back} />}
      <Press accessibilityRole="link" accessibilityLabel="SmileCheck SG home" onPress={() => router.dismissTo(user ? "/" : "/welcome")} style={s.brand}>
        <View style={s.brandMark}><SvgXml xml={BRAND_TOOTH} width={20} height={22} /></View>
        <T w={600} size={20} numberOfLines={1} style={{ letterSpacing: -0.2, flexShrink: 1 }}>
          SmileCheck <T w={400} size={20} color={C.ink3}>SG</T>
        </T>
      </Press>
      {tabs && layout.wide && <NavTabs width={layout.width} />}
      <Press accessibilityRole="link" accessibilityLabel="Dental emergency: call 995" onPress={() => open("tel:995")}
        style={[s.sos, !(tabs && layout.wide) && { marginLeft: "auto" }]}>
        <Icon name="siren" size={18} color="#fff" />
        <T w={600} size={16} color="#fff">{layout.narrow || (tabs && layout.width < 1240) ? "995" : "Emergency 995"}</T>
      </Press>
    </View>
  );
}

/* The tab in use. On a page that isn't a tab it stays on the last one, so the highlight has somewhere to be. */
let lastTab: string = "/";
function useTab() {
  const path = usePathname();
  if (TABS.some((t) => t.href === path)) lastTab = path;
  return lastTab;
}

/* The tabs in the header, with a highlight that slides between them. */
function NavTabs({ width }: { width: number }) {
  const router = useRouter();
  const at = useTab();
  const pill = usePill(at, "nav");
  return (
    <View style={s.nav} accessibilityRole="tablist">
      <Animated.View pointerEvents="none" style={[s.navPill, pill.style]} />
      {/* Keyed by width: on the web, a tab that moves without changing size isn't measured again. */}
      {TABS.map((t) => (
        <Press key={`${t.href}-${width}`} role="tab" aria-selected={at === t.href} accessibilityLabel={t.label} onPress={() => router.navigate(t.href)}
          onLayout={(e) => pill.measure(t.href, e.nativeEvent.layout)} style={({ hovered }) => [s.navTab, hovered && at !== t.href && { backgroundColor: C.surface2 }]}>
          <TabFace tab={t} on={at === t.href} />
        </Press>
      ))}
    </View>
  );
}

/* A tab's icon and name, changing colour as the highlight reaches it. */
function TabFace({ tab, on, below }: { tab: (typeof TABS)[number]; on: boolean; below?: boolean }) {
  const t = useGlide(on, { duration: 260 });
  const size = below ? 20 : 16, rest = below ? C.ink2 : C.ink;
  return (
    <>
      <Animated.View style={[below && s.tabIcon, { transform: [{ scale: t.interpolate({ inputRange: [0, 0.5, 1], outputRange: [1, 1.16, 1] }) }] }]}>
        <Icon name={tab.icon} size={size} color={rest} />
        <Animated.View style={[StyleSheet.absoluteFill, below && s.tabIcon, { opacity: t }]}><Icon name={tab.icon} size={size} color={C.onDark} /></Animated.View>
      </Animated.View>
      <Animated.Text numberOfLines={1} style={{ fontFamily: FONT[on && below ? 600 : 500], fontSize: below ? 12 : 15, lineHeight: below ? 18 : 23,
        color: t.interpolate({ inputRange: [0, 1], outputRange: [rest, below ? C.ink : C.onDark] }) }}>{tab.label}</Animated.Text>
    </>
  );
}

export function RoundBtn({ icon, label, onPress }: { icon: IconName; label: string; onPress: () => void }) {
  return (
    <Press to={0.88} accessibilityRole="button" accessibilityLabel={label} onPress={onPress} hitSlop={6}
      style={({ pressed }) => [s.round, { boxShadow: pressed ? SHADOW.insetSm : SHADOW.raiseSm }]}>
      <Icon name={icon} size={20} />
    </Press>
  );
}

/* ---------- Tab bar (phones and narrow windows) ---------- */
export function TabBar() {
  const insets = useSafeAreaInsets();
  const layout = useLayout();
  const router = useRouter();
  const at = useTab();
  const pill = usePill(at);
  if (layout.wide) return null;
  const middle = (r: Rect): Rect => ({ x: r.x + (r.width - 56) / 2, y: r.y, width: 56, height: 32 });
  return (
    <View style={[s.tabBar, { paddingBottom: 8 + insets.bottom }]} accessibilityRole="tablist">
      <Animated.View pointerEvents="none" style={[s.tabPill, pill.style]} />
      {TABS.map((t) => (
        <Press key={`${t.href}-${layout.width}`} to={0.9} role="tab" aria-selected={at === t.href} accessibilityLabel={t.label} onPress={() => router.navigate(t.href)}
          onLayout={(e) => pill.measure(t.href, middle(e.nativeEvent.layout))} style={s.tab}>
          <TabFace tab={t} on={at === t.href} below />
        </Press>
      ))}
    </View>
  );
}

/* ---------- Guided steps ---------- */
export const STEPS = ["Get ready", "Add photos", "Checking", "Your result", "What it means", "What it may cost", "Get it checked"];

/* A step's bar fills from the left when it is reached and turns green when it is done; going back undoes it.
   Each page draws its own bars, so they start from where the page before left them. */
let lastStep = 0;
const stateOf = (n: number, current: number) => (n < current ? 2 : n === current ? 1 : 0);
function StepBar({ n, from, current }: { n: number; from: number; current: number }) {
  const t = useRef(new Animated.Value(stateOf(n, current))).current;
  const still = useReducedMotion();
  useLayoutEffect(() => {
    const to = stateOf(n, current), was = stateOf(n, from);
    if (!from || still || was === to) return t.setValue(to);
    t.setValue(was);
    const move = Animated.timing(t, { toValue: to, duration: 520, easing: EASE, useNativeDriver: false });
    move.start();
    return () => move.stop();
  }, [n, from, current, still, t]);
  return (
    <View style={s.stepBar}>
      <Animated.View style={{ height: "100%", borderRadius: 3, width: t.interpolate({ inputRange: [0, 1, 2], outputRange: ["0%", "100%", "100%"] }),
        backgroundColor: t.interpolate({ inputRange: [0, 1, 2], outputRange: [C.dark, C.dark, C.u1] }) }} />
    </View>
  );
}
function useStepBefore(current: number) {
  const focused = useIsFocused();
  const [from, setFrom] = useState(0);
  useLayoutEffect(() => {
    if (!focused) return;
    setFrom(lastStep);
    lastStep = current;
  }, [focused, current]);
  return from;
}

/* `links` makes the result steps (4 to 7) tappable. A saved screening shows only those four. */
export function Steps({ current, resultId, guided = true }: { current: number; resultId?: string; guided?: boolean }) {
  const layout = useLayout();
  const router = useRouter();
  const pages: Href[] = resultId ? [`/result/${resultId}`, `/result/${resultId}/meaning`, `/result/${resultId}/cost`, `/result/${resultId}/clinics`] : [];
  const first = guided ? 0 : 3;
  const from = useStepBefore(current);
  const steps = STEPS.map((label, i) => ({ label, n: i + 1, href: i >= 3 ? pages[i - 3] : undefined })).slice(first);
  const at = steps.findIndex((x) => x.n === current);
  return (
    <View style={{ gap: 10 }}>
      {!layout.wide && (
        <T w={500} size={14} color={C.ink2}>{guided ? "Step" : "Page"} {at + 1} of {steps.length} · {STEPS[current - 1]}</T>
      )}
      <View style={s.steps} accessibilityRole={resultId ? "tablist" : "progressbar"} accessibilityLabel={`Step ${at + 1} of ${steps.length}: ${STEPS[current - 1]}`}>
        {steps.map((x, i) => {
          const done = i < at, on = i === at;
          return (
            <Press key={x.n} disabled={!x.href || on} onPress={() => x.href && router.replace(x.href)} style={s.step} hitSlop={{ top: 12, bottom: 12 }}
              accessibilityRole={x.href ? "tab" : undefined} accessibilityLabel={x.label} accessibilityState={x.href ? { selected: on } : undefined}>
              <StepBar n={x.n} from={from} current={current} />
              {layout.wide && (
                <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                  {done && guided && <Icon name="check" size={14} color={C.u1} />}
                  <T w={on ? 600 : 400} size={14} color={on ? C.ink : C.ink3} numberOfLines={1}>{x.label}</T>
                </View>
              )}
            </Press>
          );
        })}
      </View>
    </View>
  );
}

/* ---------- Page ---------- */
/* Each part of a page arrives a moment after the one above it. Pop-ups (they have `visible`) take no room, so they are left alone. */
function pieces(content: ReactNode) {
  const list = isValidElement<{ children?: ReactNode }>(content) && content.type === Fragment ? content.props.children : content;
  return Children.toArray(list).map((x, i) => (isValidElement<object>(x) && "visible" in x.props ? x
    : <Arriving key={isValidElement(x) ? x.key : i} index={i + 1}>{x}</Arriving>));
}

export function Page({ title, intro, steps, back, footer, tabs, width = MAXW, hideTitle, center, action, ownOpening, topic, children }: {
  title: string; intro?: string; steps?: ReactElement<{ current: number }>; /* The page animates its own content when it first opens. */ ownOpening?: boolean; back?: () => void; footer?: ReactNode; tabs?: boolean;
  width?: number; hideTitle?: boolean; /* Middle of the screen when it fits; scrolls from the top when it doesn't. */ center?: boolean; action?: ReactNode; /* What Smiley is asked about from here. */ topic?: Topic; children: (layout: Layout) => ReactNode;
}) {
  const layout = useLayout();
  const insets = useSafeAreaInsets();
  const navigation = useNavigation();
  useEffect(() => { navigation.setOptions({ title: `${title} · SmileCheck SG` }); }, [navigation, title]);
  const pad = gutter(layout);
  const path = usePathname();
  const step = steps?.props.current;
  const arrival = useArrival(tabs ? "tab" : step ? "step" : "page", tabs ? TABS.findIndex((t) => t.href === path) : step ?? 0);
  const reveals = useReveals();
  const smiley = !!useSmiley();
  const under = footer || tabs ? 0 : insets.bottom; // the footer and the tab bar already clear the bottom edge
  const column = { width: "100%" as const, maxWidth: width, alignSelf: "center" as const };
  return (
    <NarrowProvider value={layout.narrow}>
      <ArrivalProvider value={arrival}><Reveals value={reveals.checks}>
      <KeyboardAvoidingView style={s.root} behavior={isWeb ? undefined : "padding"}>
        <Header layout={layout} tabs={!!tabs} back={back} />
        <View style={{ flex: 1 }}>
        <ScrollView style={{ flex: 1 }} onScroll={reveals.onScroll} onContentSizeChange={reveals.onScroll} scrollEventThrottle={32} keyboardShouldPersistTaps="handled" contentContainerStyle={{ flexGrow: 1, paddingHorizontal: pad, paddingTop: layout.narrow ? 8 : 16, paddingBottom: (smiley ? LAUNCHER_ROOM : footer ? 32 : 40) + under }}>
          <View style={[column, { gap: layout.narrow ? 20 : 28 }, center && { marginVertical: "auto" }]}>
            {steps}
            {!hideTitle && (
              <Arriving style={s.titleRow}>
                <View style={{ flex: 1, minWidth: 220, gap: 6 }}>
                  <T w={400} size={layout.narrow ? 32 : 44} accessibilityRole="header" style={{ letterSpacing: -1.2, lineHeight: layout.narrow ? 38 : 50 }}>{title}</T>
                  {intro ? <T color={C.ink2} style={{ maxWidth: 640 }}>{intro}</T> : null}
                </View>
                {action}
              </Arriving>
            )}
            {ownOpening ? <Arriving own style={{ gap: layout.narrow ? 20 : 28 }}>{children(layout)}</Arriving> : pieces(children(layout))}
          </View>
        </ScrollView>
        <SmileyLauncher topic={topic} right={pad} bottom={16 + under} />
        </View>
        {footer && (
          <RiseLate style={[s.footer, { paddingHorizontal: pad, paddingBottom: 12 + insets.bottom }]}>
            <View style={[column, s.footerRow]}>{footer}</View>
          </RiseLate>
        )}
      </KeyboardAvoidingView>
      </Reveals></ArrivalProvider>
    </NarrowProvider>
  );
}

/* Back on the left, the one next action on the right. */
export function BackNext({ back, backLabel = "Back", next, nextLabel, nextIcon = "arrow-right", disabled }: {
  back?: () => void; backLabel?: string; next?: () => void; nextLabel?: string; nextIcon?: IconName; disabled?: boolean;
}) {
  return (
    <>
      {back ? <Btn label={backLabel} icon="arrow-left" variant="soft" onPress={back} /> : <View />}
      {next && nextLabel ? <Btn label={nextLabel} icon={nextIcon} onPress={next} disabled={disabled} style={{ flexShrink: 1 }} /> : null}
    </>
  );
}

export function SafetyLine() {
  return (
    <View style={s.safety}>
      <Icon name="shield-alert" color={C.ink2} />
      <T size={15} color={C.ink2} style={{ flex: 1 }}>
        A screening, not a diagnosis. Swollen face, heavy bleeding or injury?{" "}
        <T w={600} size={15} color={C.u4} onPress={() => open("tel:995")} accessibilityRole="link">Call 995</T>
      </T>
    </View>
  );
}

/* ---------- Floating teeth ---------- */
const ivory = require("../../assets/ivory.png");
const teeth = [
  { left: "0%", top: "26%", width: "35%", angle: "-12deg" },
  { left: "65%", top: "23%", width: "35%", angle: "24deg" },
  { left: "27%", top: "2%", width: "46%", angle: "8deg" },
] as const;

function FloatingTooth({ index, still, enter }: { index: number; still: boolean | null; enter?: boolean }) {
  const t = useRef(new Animated.Value(0)).current;
  const arrive = useRef(new Animated.Value(enter ? 0 : 1)).current;
  const { angle, ...position } = teeth[index];
  useEffect(() => {
    if (!enter || still === null) return;
    if (still) return arrive.setValue(1);
    // The big middle tooth lands first, then its neighbours.
    const land = Animated.timing(arrive, { toValue: 1, duration: 900, delay: [260, 380, 120][index], easing: EASE, useNativeDriver: !isWeb });
    land.start();
    return () => land.stop();
  }, [arrive, enter, index, still]);
  useEffect(() => {
    if (still !== false) return;
    const move = (toValue: number) => Animated.timing(t, {
      toValue, duration: 3200, easing: Easing.inOut(Easing.sin), useNativeDriver: !isWeb,
    });
    const loop = Animated.loop(Animated.sequence([move(-6), move(0)]));
    const timer = setTimeout(() => loop.start(), index * 850);
    return () => { clearTimeout(timer); loop.stop(); t.setValue(0); };
  }, [index, still, t]);
  return (
    <Animated.View style={{ position: "absolute", ...position, aspectRatio: 600 / 650, opacity: arrive, transform: [
      { translateY: t }, { translateY: arrive.interpolate({ inputRange: [0, 1], outputRange: [70, 0] }) },
      { rotate: arrive.interpolate({ inputRange: [0, 1], outputRange: [`${parseInt(angle) * 2.5}deg`, angle] }) },
    ] }}>
      <Image source={ivory} resizeMode="contain" style={{ width: "100%", height: "100%" }} />
    </Animated.View>
  );
}

/* `enter` makes the teeth rise into place the first time they're shown. */
export function HeroArt({ style, enter }: { style?: StyleProp<ViewStyle>; enter?: boolean }) {
  const still = useReducedMotion();
  return (
    <View style={[{ alignItems: "center", justifyContent: "center" }, style]} pointerEvents="none">
      <View style={{ width: "100%", maxWidth: 500, aspectRatio: 1.72 }}>
        {teeth.map((_, i) => <FloatingTooth key={i} index={i} still={still} enter={enter} />)}
      </View>
    </View>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.bg },
  topbar: { flexDirection: "row", alignItems: "center", gap: 12, backgroundColor: C.bg, paddingBottom: 12, zIndex: 10 },
  brand: { flexDirection: "row", alignItems: "center", gap: 10, flexShrink: 1 },
  brandMark: { width: 38, height: 38, borderRadius: 12, backgroundColor: C.dark, alignItems: "center", justifyContent: "center" },
  nav: { flexDirection: "row", gap: 2, padding: 4, marginLeft: "auto", borderRadius: 999, backgroundColor: C.surface, boxShadow: SHADOW.raiseSm },
  navPill: { position: "absolute", borderRadius: 999, backgroundColor: C.dark },
  navTab: { flexDirection: "row", alignItems: "center", gap: 8, paddingVertical: 8, paddingHorizontal: 16, borderRadius: 999 },
  tabPill: { position: "absolute", borderRadius: 16, backgroundColor: C.dark },
  sos: { flexDirection: "row", alignItems: "center", gap: 8, paddingVertical: 10, paddingHorizontal: 16, borderRadius: 999, backgroundColor: C.u4 },
  round: { width: 44, height: 44, borderRadius: 22, alignItems: "center", justifyContent: "center", backgroundColor: C.surface },
  tabBar: { flexDirection: "row", backgroundColor: C.surface, paddingTop: 8, paddingHorizontal: 8, borderTopWidth: 1, borderTopColor: C.surface2 },
  tab: { flex: 1, alignItems: "center", gap: 2, minHeight: 48 },
  tabIcon: { width: 56, height: 32, borderRadius: 16, alignItems: "center", justifyContent: "center" },
  steps: { flexDirection: "row", gap: 8 },
  step: { flex: 1, minWidth: 0, gap: 8 },
  stepBar: { height: 6, borderRadius: 3, overflow: "hidden", backgroundColor: C.surface2 },
  titleRow: { flexDirection: "row", flexWrap: "wrap", alignItems: "flex-end", gap: 16 },
  footer: { backgroundColor: C.surface, paddingTop: 12, borderTopWidth: 1, borderTopColor: C.surface2 },
  footerRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 },
  safety: { flexDirection: "row", alignItems: "flex-start", gap: 10, padding: 16, borderRadius: R.sm, backgroundColor: C.surface2 },
});
