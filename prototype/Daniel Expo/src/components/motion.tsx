/* Movement shared by the pages, in plain Animated so phones and the web behave alike.
   Everything here shows its final state at once when the device asks for reduced motion. */
import { useIsFocused } from "expo-router";
import {
  createContext, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore,
  type ComponentProps, type ComponentRef, type ReactNode,
} from "react";
import { AccessibilityInfo, Animated, Easing, Platform, Pressable, StyleSheet, View, useWindowDimensions, type StyleProp, type ViewStyle } from "react-native";
import { Icon } from "../icons";
import { C } from "../theme";

const native = Platform.OS !== "web"; // the web has no native driver
export const EASE = Easing.bezier(0.2, 0.8, 0.2, 1);

/* ---------- Reduced motion ---------- */
// Asked once for the whole app. The web can answer straight away; a phone takes a moment.
let calm: boolean | null = native || typeof window === "undefined" ? null : !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
const asking = new Set<() => void>();
const setCalm = (v: boolean) => { if (v !== calm) { calm = v; asking.forEach((f) => f()); } };
AccessibilityInfo.addEventListener("reduceMotionChanged", setCalm);
AccessibilityInfo.isReduceMotionEnabled().then(setCalm, () => setCalm(calm ?? false));
const watchCalm = (f: () => void) => { asking.add(f); return () => { asking.delete(f); }; };

/* null until the device has answered. */
export const useReducedMotion = () => useSyncExternalStore(watchCalm, () => calm, () => calm);

/* A value that glides between 0 and 1 as `on` changes, starting where it should be. */
export function useGlide(on: boolean, { duration = 280, driver = false } = {}) {
  const t = useRef(new Animated.Value(on ? 1 : 0)).current;
  const still = useReducedMotion();
  useEffect(() => {
    if (still) return t.setValue(on ? 1 : 0);
    const move = Animated.timing(t, { toValue: on ? 1 : 0, duration, easing: EASE, useNativeDriver: driver && native });
    move.start();
    return () => move.stop();
  }, [on, still, t, duration, driver]);
  return t;
}

/* ---------- Pressing ---------- */
/* Web only: colours and shadows ease instead of snapping. Movement is left to Animated. */
const EASED = { transitionProperty: "background-color, box-shadow, border-color, opacity", transitionDuration: "180ms" } as object;
const AnimatedPressable = Animated.createAnimatedComponent(Pressable);
type State = { pressed: boolean; hovered: boolean };

/* A Pressable that gives under the finger and springs back. `to` is how small it gets, `lift` how far it
   rises under the mouse. Put other transforms on a wrapper: this one owns its own. */
export function Press({ to = 0.95, lift = 0, style, disabled, onPressIn, onPressOut, onHoverIn, onHoverOut, ...rest }:
  Omit<ComponentProps<typeof Pressable>, "style"> & { to?: number; lift?: number; style?: StyleProp<ViewStyle> | ((s: State) => StyleProp<ViewStyle>) }) {
  const [state, setState] = useState<State>({ pressed: false, hovered: false });
  const down = useRef(new Animated.Value(0)).current;
  const still = useReducedMotion();
  const up = useGlide(state.hovered && !disabled && lift > 0, { duration: 220, driver: true });
  const pressed = state.pressed && !disabled;
  const shown = useRef(false);
  useEffect(() => {
    if (shown.current === pressed) return;
    shown.current = pressed;
    if (still) return down.setValue(0);
    // Down at once, back with a small bounce.
    const move = pressed ? Animated.timing(down, { toValue: 1, duration: 90, easing: Easing.out(Easing.quad), useNativeDriver: native })
      : Animated.spring(down, { toValue: 0, speed: 22, bounciness: 13, useNativeDriver: native });
    move.start();
  }, [pressed, still, down]);
  const set = (change: Partial<State>) => setState((cur) => ({ ...cur, ...change }));
  return (
    <AnimatedPressable {...rest} disabled={disabled}
      onPressIn={(e) => { set({ pressed: true }); onPressIn?.(e); }} onPressOut={(e) => { set({ pressed: false }); onPressOut?.(e); }}
      onHoverIn={(e) => { set({ hovered: true }); onHoverIn?.(e); }} onHoverOut={(e) => { set({ hovered: false }); onHoverOut?.(e); }}
      style={[!native && EASED, typeof style === "function" ? style({ ...state, pressed }) : style, { transform: [
        { translateY: up.interpolate({ inputRange: [0, 1], outputRange: [0, -lift] }) },
        { scale: down.interpolate({ inputRange: [0, 1], outputRange: [1, to] }) },
      ] }]} />
  );
}

/* ---------- Appearing ---------- */
/* Fades and rises into place once `play` is true. */
function useRise(play: boolean, delay: number, from: number) {
  const still = useReducedMotion();
  const t = useRef(new Animated.Value(still ? 1 : 0)).current;
  useEffect(() => {
    if (still === null) return;
    if (still) return t.setValue(1);
    if (!play) return;
    const move = Animated.timing(t, { toValue: 1, duration: 620, delay, easing: EASE, useNativeDriver: native });
    move.start();
    return () => move.stop();
  }, [play, still, t]);
  return { opacity: t, transform: [{ translateY: t.interpolate({ inputRange: [0, 1], outputRange: [from, 0] }) }] };
}

type Moving = { children: ReactNode; delay?: number; from?: number; style?: StyleProp<ViewStyle> };

/* Plays when it mounts. */
export function Enter({ children, delay = 0, from = 18, style }: Moving) {
  return <Animated.View style={[style, useRise(true, delay, from)]}>{children}</Animated.View>;
}

/* Springs up from small when it mounts: ticks, badges and thumbnails. */
export function PopIn({ children, delay = 0, from = 0.4, style }: Moving) {
  const still = useReducedMotion();
  const t = useRef(new Animated.Value(still ? 1 : 0)).current;
  useEffect(() => {
    if (still === null) return;
    if (still) return t.setValue(1);
    const move = Animated.spring(t, { toValue: 1, delay, speed: 14, bounciness: 11, useNativeDriver: native });
    move.start();
    return () => move.stop();
  }, [still, t]);
  return (
    <Animated.View style={[style, { opacity: t.interpolate({ inputRange: [0, 0.5], outputRange: [0, 1], extrapolate: "clamp" }),
      transform: [{ scale: t.interpolate({ inputRange: [0, 1], outputRange: [from, 1] }) }] }]}>{children}</Animated.View>
  );
}

/* What a Modal holds: a box that grows into place, or a panel from the right. The Modal fades the backdrop. */
export function Pop({ open, side, style, children, ...rest }: ComponentProps<typeof View> & { open: boolean; side?: boolean }) {
  const still = useReducedMotion();
  const t = useRef(new Animated.Value(still ? 1 : 0)).current;
  useEffect(() => {
    if (still) return t.setValue(1);
    const move = Animated.timing(t, { toValue: open ? 1 : 0, duration: side ? 380 : 320, easing: EASE, useNativeDriver: native });
    move.start();
    return () => move.stop();
  }, [open, side, still, t]);
  const go = (a: number) => t.interpolate({ inputRange: [0, 1], outputRange: [a, side ? 0 : 1] });
  return (
    <Animated.View {...rest} style={[style, side ? { transform: [{ translateX: go(450) }] }
      : { opacity: t, transform: [{ translateY: t.interpolate({ inputRange: [0, 1], outputRange: [24, 0] }) }, { scale: go(0.92) }] }]}>{children}</Animated.View>
  );
}

/* Three dots taking turns, while an answer is on its way. */
export function Dots() {
  const t = useRef(new Animated.Value(0)).current;
  const still = useReducedMotion();
  useEffect(() => {
    if (still !== false) return;
    const loop = Animated.loop(Animated.timing(t, { toValue: 1, duration: 1100, easing: Easing.linear, useNativeDriver: native }));
    loop.start();
    return () => loop.stop();
  }, [still, t]);
  return (
    <View style={{ flexDirection: "row", gap: 5 }}>
      {[0.1, 0.3, 0.5].map((at) => (
        <Animated.View key={at} style={[s.dot, {
          opacity: t.interpolate({ inputRange: [0, at, at + 0.15, at + 0.4, 1], outputRange: [0.35, 0.35, 1, 0.35, 0.35] }),
          transform: [{ translateY: t.interpolate({ inputRange: [0, at, at + 0.15, at + 0.4, 1], outputRange: [0, 0, -5, 0, 0] }) }],
        }]} />
      ))}
    </View>
  );
}

/* ---------- Moving between pages ---------- */
/* Pages slide in from the side they sit on: a later tab or step from the right, an earlier one, or a page
   gone back to, from the left. On phones the navigator already moves whole screens, so this only covers what
   it doesn't: switching tabs, and the result steps, which replace each other. */
type Kind = "tab" | "step" | "page";
type Arrival = { n: number; dir: -1 | 0 | 1; play: boolean };
const ArrivalContext = createContext<Arrival>({ n: 0, dir: 0, play: false });
export const ArrivalProvider = ArrivalContext.Provider;
let last: { kind: Kind; rank: number } | null = null;

export function useArrival(kind: Kind, rank: number) {
  const focused = useIsFocused();
  const [arrival, setArrival] = useState<Arrival>({ n: 0, dir: 0, play: false });
  // Before the browser paints, so the page is never seen in place first.
  useLayoutEffect(() => {
    if (!focused) return;
    const from = last;
    last = { kind, rank };
    const beside = from?.kind === kind && from.rank !== rank;
    setArrival(({ n }) => ({
      n: n + 1,
      dir: !from ? 0 : beside ? (rank > from.rank ? 1 : -1) : n ? -1 : 1,
      play: !native || (beside && (kind === "tab" || (rank > 3 && from.rank > 3))),
    }));
  }, [focused]);
  return arrival;
}

/* One piece of a page. Pieces follow each other in; one that turns up later rises into place instead.
   `own` is for a page with its own opening: it only slides when it is come back to. */
export function Arriving({ index = 0, own, style, children }: { index?: number; own?: boolean; style?: StyleProp<ViewStyle>; children: ReactNode }) {
  const { n, dir, play } = useContext(ArrivalContext);
  const still = useReducedMotion();
  const t = useRef(new Animated.Value(still ? 1 : 0)).current;
  const since = useRef(n).current;
  const late = since > 0 && since === n;
  useLayoutEffect(() => {
    if (!n || still === null) return;
    if (still || (!late && !play) || (own && n === 1)) return t.setValue(1);
    t.setValue(0);
    const move = Animated.timing(t, { toValue: 1, duration: 460, delay: Math.min(index, 5) * 45, easing: EASE, useNativeDriver: native });
    move.start();
    return () => move.stop();
  }, [n, still]);
  const go = (a: number) => t.interpolate({ inputRange: [0, 1], outputRange: [a, 0] });
  const side = late ? 0 : dir;
  return <Animated.View style={[style, { opacity: t, transform: [{ translateX: go(side * 44) }, { translateY: go(side ? 0 : 16) }] }]}>{children}</Animated.View>;
}

/* Rises from the bottom edge when it turns up on a page that is already open. */
export function RiseLate({ style, children }: { style?: StyleProp<ViewStyle>; children: ReactNode }) {
  const late = useRef(useContext(ArrivalContext).n > 0).current;
  return late ? <Enter from={64} style={style}>{children}</Enter> : <View style={style}>{children}</View>;
}

/* ---------- Sliding highlight ---------- */
export type Rect = { x: number; y: number; width: number; height: number };
export const box = (r: Rect) => ({ left: r.x, top: r.y, width: r.width, height: r.height });
type Spot = { key: string; rect: Rect };
const kept: Record<string, { from: Spot | null; to: Spot; at: number }> = {};

/* The dark highlight that slides to the picked tab. It jumps, without sliding, when the tabs themselves move.
   With a `name` it carries on from where the last page's highlight was: every page has its own header. */
export function usePill<K extends string>(key: K, name?: string) {
  const [rects, setRects] = useState<Partial<Record<K, Rect>>>({});
  const start = useRef<Spot | null | undefined>(undefined);
  if (start.current === undefined) {
    const k = name ? kept[name] : undefined;
    // Another page's header may have moved on to this tab a moment ago.
    start.current = k ? (k.to.key === key && Date.now() - k.at < 400 && k.from ? k.from : k.to) : null;
  }
  const at = useRef<Record<"left" | "top" | "width" | "height", Animated.Value> | null>(null);
  if (!at.current) {
    const b = start.current ? box(start.current.rect) : { left: 0, top: 0, width: 0, height: 0 };
    at.current = { left: new Animated.Value(b.left), top: new Animated.Value(b.top), width: new Animated.Value(b.width), height: new Animated.Value(b.height) };
  }
  const style = at.current;
  const shown = useRef<string | null>(start.current?.key ?? null);
  const still = useReducedMotion();
  const r = rects[key];
  useEffect(() => {
    if (!r) return;
    const to = box(r), sides = Object.keys(style) as (keyof typeof style)[];
    const slide = shown.current !== null && shown.current !== key && !still;
    shown.current = key;
    if (name && kept[name]?.to.key !== key) kept[name] = { from: kept[name]?.to ?? null, to: { key, rect: r }, at: Date.now() };
    if (!slide) return sides.forEach((k) => style[k].setValue(to[k]));
    const move = Animated.parallel(sides.map((k) => Animated.timing(style[k], { toValue: to[k], duration: 340, easing: EASE, useNativeDriver: false })));
    move.start();
    return () => move.stop();
  }, [key, r?.x, r?.y, r?.width, r?.height]);
  // A hidden page measures as nothing: keep what was known.
  const measure = useCallback((k: K, rect: Rect) => { if (rect.width > 0) setRects((all) => ({ ...all, [k]: rect })); }, []);
  return { rects, style, measure };
}

/* ---------- Scrolling into view ---------- */
/* Plays the first time it is scrolled into view. The page passes its scrolling on through useReveals(). */
const Scrolled = createContext<Set<() => void> | null>(null);
export function useReveals() {
  const checks = useMemo(() => new Set<() => void>(), []);
  const onScroll = useCallback(() => checks.forEach((f) => f()), [checks]);
  return { checks, onScroll };
}
export const Reveals = Scrolled.Provider;

export function Reveal({ children, delay = 0, from = 26, style }: Moving) {
  const ref = useRef<ComponentRef<typeof View>>(null);
  const checks = useContext(Scrolled);
  const { height } = useWindowDimensions();
  const [seen, setSeen] = useState(!checks);
  const check = useCallback(() => {
    ref.current?.measureInWindow((_x, y, _w, h) => { if (h > 0 && y < height * 0.9) setSeen(true); });
  }, [height]);
  useEffect(() => {
    if (seen || !checks) return;
    checks.add(check);
    check();
    return () => { checks.delete(check); };
  }, [seen, checks, check]);
  return <Animated.View ref={ref} onLayout={seen ? undefined : check} style={[style, useRise(seen, delay, from)]}>{children}</Animated.View>;
}

/* ---------- Opening and closing ---------- */
/* The arrow beside something that opens and closes. */
export function Chevron({ up }: { up: boolean }) {
  const t = useGlide(up, { duration: 320, driver: true });
  return (
    <Animated.View style={{ transform: [{ rotate: t.interpolate({ inputRange: [0, 1], outputRange: ["0deg", "180deg"] }) }] }}>
      <Icon name="chevron-down" size={22} color={C.ink2} />
    </Animated.View>
  );
}

/* Opens and closes to the height of its content. */
export function Collapse({ open, children }: { open: boolean; children: ReactNode }) {
  const [height, setHeight] = useState(0);
  const t = useGlide(open, { duration: 320 });
  return (
    <Animated.View aria-hidden={!open} accessibilityElementsHidden={!open} importantForAccessibility={open ? "auto" : "no-hide-descendants"}
      style={{ overflow: "hidden", opacity: t, height: t.interpolate({ inputRange: [0, 1], outputRange: [0, height] }) }}>
      <View style={s.measured} onLayout={(e) => setHeight(e.nativeEvent.layout.height)}>{children}</View>
    </Animated.View>
  );
}

const s = StyleSheet.create({
  measured: { position: "absolute", left: 0, right: 0, top: 0 },
  dot: { width: 8, height: 8, borderRadius: 4, backgroundColor: C.ink2 },
});
