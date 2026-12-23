/* The frame every page sits in: header (brand, tabs on wide screens, 995), the guided-flow steps,
   scrolling content, and the Back / Next bar. The phone tab bar is TabBar, drawn by (tabs)/_layout. */
import { useNavigation, usePathname, useRouter, type Href } from "expo-router";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { AccessibilityInfo, Animated, Easing, Image, type StyleProp, type ViewStyle, KeyboardAvoidingView, Pressable, ScrollView, StyleSheet, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { SvgXml } from "react-native-svg";
import { BRAND_TOOTH } from "../art";
import type { IconName } from "../icons";
import { Icon } from "../icons";
import { useAuth } from "../state/auth";
import { C, MAXW, R, SHADOW } from "../theme";
import { Btn, Chip, NarrowProvider, T, isWeb, open, useLayout, type Layout } from "./ui";

export const TABS: { href: "/" | "/history" | "/clinics" | "/account"; label: string; icon: IconName }[] = [
  { href: "/", label: "Home", icon: "house" },
  { href: "/history", label: "History", icon: "history" },
  { href: "/clinics", label: "Clinics", icon: "map-pin" },
  { href: "/account", label: "Account", icon: "circle-user" },
];

const gutter = (l: Layout) => (l.narrow ? 16 : Math.min(40, Math.max(16, l.width * 0.03)));

/* ---------- Header ---------- */
function Header({ layout, tabs, back }: { layout: Layout; tabs: boolean; back?: () => void }) {
  const insets = useSafeAreaInsets();
  const router = useRouter();
  const path = usePathname();
  const { user } = useAuth();
  return (
    <View style={[s.topbar, { paddingTop: insets.top + 12, paddingHorizontal: gutter(layout) }]}>
      {back && <RoundBtn icon="arrow-left" label="Back" onPress={back} />}
      <Pressable accessibilityRole="link" accessibilityLabel="SmileCheck SG home" onPress={() => router.dismissTo(user ? "/" : "/welcome")} style={s.brand}>
        <View style={s.brandMark}><SvgXml xml={BRAND_TOOTH} width={20} height={22} /></View>
        <T w={600} size={20} numberOfLines={1} style={{ letterSpacing: -0.2 }}>
          SmileCheck <T w={400} size={20} color={C.ink3}>SG</T>
        </T>
      </Pressable>
      {tabs && layout.wide && (
        <View style={s.navChips} accessibilityRole="tablist">
          {TABS.map((t) => <Chip key={t.href} label={t.label} icon={t.icon} active={path === t.href} onPress={() => router.navigate(t.href)} />)}
        </View>
      )}
      <Pressable accessibilityRole="link" accessibilityLabel="Dental emergency: call 995" onPress={() => open("tel:995")}
        style={[s.sos, !(tabs && layout.wide) && { marginLeft: "auto" }]}>
        <Icon name="siren" size={18} color="#fff" />
        <T w={600} size={16} color="#fff">{layout.narrow ? "995" : "Emergency 995"}</T>
      </Pressable>
    </View>
  );
}

export function RoundBtn({ icon, label, onPress }: { icon: IconName; label: string; onPress: () => void }) {
  return (
    <Pressable accessibilityRole="button" accessibilityLabel={label} onPress={onPress} hitSlop={6}
      style={({ pressed }) => [s.round, { boxShadow: pressed ? SHADOW.insetSm : SHADOW.raiseSm }]}>
      <Icon name={icon} size={20} />
    </Pressable>
  );
}

/* ---------- Tab bar (phones and narrow windows) ---------- */
export function TabBar() {
  const insets = useSafeAreaInsets();
  const layout = useLayout();
  const router = useRouter();
  const path = usePathname();
  if (layout.wide) return null;
  return (
    <View style={[s.tabBar, { paddingBottom: 8 + insets.bottom }]} accessibilityRole="tablist">
      {TABS.map((t) => {
        const on = path === t.href;
        return (
          <Pressable key={t.href} accessibilityRole="tab" accessibilityState={{ selected: on }} accessibilityLabel={t.label}
            onPress={() => router.navigate(t.href)} style={s.tab}>
            <View style={[s.tabIcon, on && { backgroundColor: C.dark }]}><Icon name={t.icon} size={20} color={on ? C.onDark : C.ink2} /></View>
            <T w={on ? 600 : 500} size={12} color={on ? C.ink : C.ink2}>{t.label}</T>
          </Pressable>
        );
      })}
    </View>
  );
}

/* ---------- Guided steps ---------- */
export const STEPS = ["Get ready", "Add photos", "Checking", "Your result", "What it means", "What it may cost", "Get it checked"];

/* `links` makes the result steps (4 to 7) tappable. A saved screening shows only those four. */
export function Steps({ current, resultId, guided = true }: { current: number; resultId?: string; guided?: boolean }) {
  const layout = useLayout();
  const router = useRouter();
  const pages: Href[] = resultId ? [`/result/${resultId}`, `/result/${resultId}/meaning`, `/result/${resultId}/cost`, `/result/${resultId}/clinics`] : [];
  const first = guided ? 0 : 3;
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
            <Pressable key={x.n} disabled={!x.href || on} onPress={() => x.href && router.replace(x.href)} style={s.step} hitSlop={{ top: 12, bottom: 12 }}
              accessibilityRole={x.href ? "tab" : undefined} accessibilityLabel={x.label} accessibilityState={x.href ? { selected: on } : undefined}>
              <View style={[s.stepBar, { backgroundColor: on ? C.dark : done ? C.u1 : C.surface2 }]} />
              {layout.wide && (
                <View style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
                  {done && guided && <Icon name="check" size={14} color={C.u1} />}
                  <T w={on ? 600 : 400} size={14} color={on ? C.ink : C.ink3} numberOfLines={1}>{x.label}</T>
                </View>
              )}
            </Pressable>
          );
        })}
      </View>
    </View>
  );
}

/* ---------- Page ---------- */
export function Page({ title, intro, steps, back, footer, tabs, width = MAXW, hideTitle, action, children }: {
  title: string; intro?: string; steps?: ReactNode; back?: () => void; footer?: ReactNode; tabs?: boolean;
  width?: number; hideTitle?: boolean; action?: ReactNode; children: (layout: Layout) => ReactNode;
}) {
  const layout = useLayout();
  const insets = useSafeAreaInsets();
  const navigation = useNavigation();
  useEffect(() => { navigation.setOptions({ title: `${title} · SmileCheck SG` }); }, [navigation, title]);
  const pad = gutter(layout);
  const column = { width: "100%" as const, maxWidth: width, alignSelf: "center" as const };
  return (
    <NarrowProvider value={layout.narrow}>
      <KeyboardAvoidingView style={s.root} behavior={isWeb ? undefined : "padding"}>
        <Header layout={layout} tabs={!!tabs} back={back} />
        <ScrollView style={{ flex: 1 }} keyboardShouldPersistTaps="handled" contentContainerStyle={{ flexGrow: 1, paddingHorizontal: pad, paddingTop: layout.narrow ? 8 : 16, paddingBottom: footer ? 32 : 40 + (tabs ? 0 : insets.bottom) }}>
          <View style={[column, { gap: layout.narrow ? 20 : 28 }]}>
            {steps}
            {!hideTitle && (
              <View style={s.titleRow}>
                <View style={{ flex: 1, minWidth: 220, gap: 6 }}>
                  <T w={400} size={layout.narrow ? 32 : 44} accessibilityRole="header" style={{ letterSpacing: -1.2, lineHeight: layout.narrow ? 38 : 50 }}>{title}</T>
                  {intro ? <T color={C.ink2} style={{ maxWidth: 640 }}>{intro}</T> : null}
                </View>
                {action}
              </View>
            )}
            {children(layout)}
          </View>
        </ScrollView>
        {footer && (
          <View style={[s.footer, { paddingHorizontal: pad, paddingBottom: 12 + insets.bottom }]}>
            <View style={[column, s.footerRow]}>{footer}</View>
          </View>
        )}
      </KeyboardAvoidingView>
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

function FloatingTooth({ index, still }: { index: number; still: boolean }) {
  const t = useRef(new Animated.Value(0)).current;
  const { angle, ...position } = teeth[index];
  useEffect(() => {
    if (still) return;
    const move = (toValue: number) => Animated.timing(t, {
      toValue, duration: 3200, easing: Easing.inOut(Easing.sin), useNativeDriver: true,
    });
    const loop = Animated.loop(Animated.sequence([move(-6), move(0)]));
    const timer = setTimeout(() => loop.start(), index * 850);
    return () => { clearTimeout(timer); loop.stop(); t.setValue(0); };
  }, [index, still, t]);
  return (
    <Animated.View style={{ position: "absolute", ...position, aspectRatio: 600 / 650, transform: [{ translateY: t }, { rotate: angle }] }}>
      <Image source={ivory} resizeMode="contain" style={{ width: "100%", height: "100%" }} />
    </Animated.View>
  );
}

export function HeroArt({ style }: { style?: StyleProp<ViewStyle> }) {
  const [still, setStill] = useState(true);
  useEffect(() => {
    const sub = AccessibilityInfo.addEventListener("reduceMotionChanged", setStill);
    AccessibilityInfo.isReduceMotionEnabled().then(setStill);
    return () => sub.remove();
  }, []);
  return (
    <View style={[{ alignItems: "center", justifyContent: "center" }, style]} pointerEvents="none">
      <View style={{ width: "100%", maxWidth: 500, aspectRatio: 1.72 }}>
        {teeth.map((_, i) => <FloatingTooth key={i} index={i} still={still} />)}
      </View>
    </View>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.bg },
  topbar: { flexDirection: "row", alignItems: "center", gap: 12, backgroundColor: C.bg, paddingBottom: 12, zIndex: 10 },
  brand: { flexDirection: "row", alignItems: "center", gap: 10, flexShrink: 1 },
  brandMark: { width: 38, height: 38, borderRadius: 12, backgroundColor: C.dark, alignItems: "center", justifyContent: "center" },
  navChips: { flexDirection: "row", gap: 8, marginLeft: "auto" },
  sos: { flexDirection: "row", alignItems: "center", gap: 8, paddingVertical: 10, paddingHorizontal: 16, borderRadius: 999, backgroundColor: C.u4 },
  round: { width: 44, height: 44, borderRadius: 22, alignItems: "center", justifyContent: "center", backgroundColor: C.surface },
  tabBar: { flexDirection: "row", backgroundColor: C.surface, paddingTop: 8, paddingHorizontal: 8, borderTopWidth: 1, borderTopColor: C.surface2 },
  tab: { flex: 1, alignItems: "center", gap: 2, minHeight: 48 },
  tabIcon: { width: 56, height: 32, borderRadius: 16, alignItems: "center", justifyContent: "center" },
  steps: { flexDirection: "row", gap: 8 },
  step: { flex: 1, minWidth: 0, gap: 8 },
  stepBar: { height: 6, borderRadius: 3 },
  titleRow: { flexDirection: "row", flexWrap: "wrap", alignItems: "flex-end", gap: 16 },
  footer: { backgroundColor: C.surface, paddingTop: 12, borderTopWidth: 1, borderTopColor: C.surface2 },
  footerRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 },
  safety: { flexDirection: "row", alignItems: "flex-start", gap: 10, padding: 16, borderRadius: R.sm, backgroundColor: C.surface2 },
});
