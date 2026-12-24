/* Movement for the welcome page, in plain Animated so phones and the web behave alike.
   Everything here shows its final state at once when the device asks for reduced motion. */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ComponentRef, type ReactNode } from "react";
import { AccessibilityInfo, Animated, Easing, Platform, StyleSheet, View, useWindowDimensions, type StyleProp, type ViewStyle } from "react-native";

const native = Platform.OS !== "web"; // the web has no native driver
export const EASE = Easing.bezier(0.2, 0.8, 0.2, 1);

/* null until the device has answered. */
export function useReducedMotion() {
  const [still, setStill] = useState<boolean | null>(null);
  useEffect(() => {
    const sub = AccessibilityInfo.addEventListener("reduceMotionChanged", setStill);
    AccessibilityInfo.isReduceMotionEnabled().then(setStill, () => setStill(false));
    return () => sub.remove();
  }, []);
  return still;
}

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

/* Fades and rises into place once `play` is true. */
function useRise(play: boolean, delay: number, from: number) {
  const t = useRef(new Animated.Value(0)).current;
  const still = useReducedMotion();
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

const s = StyleSheet.create({ measured: { position: "absolute", left: 0, right: 0, top: 0 } });