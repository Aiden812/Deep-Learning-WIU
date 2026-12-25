/* Fast or Detailed: how a 3D view is built. */
import { Animated, StyleSheet, View } from "react-native";
import type { BuildMethod as Method } from "../recon";
import { C, R, SHADOW } from "../theme";
import { Press, usePill } from "./motion";
import { T } from "./ui";

const METHODS: { key: Method; label: string; time: string }[] = [
  { key: "fast", label: "Fast", time: "Under a minute" },
  { key: "detailed", label: "Detailed", time: "2 to 5 minutes" },
];
export const buildTime = (m: Method) => (m === "fast" ? "This usually takes under a minute." : "This usually takes 2 to 5 minutes.");

export function BuildMethod({ value, onChange, ready = [], disabled = false }: {
  value: Method; onChange: (m: Method) => void; ready?: Method[]; disabled?: boolean;
}) {
  const pill = usePill(value);
  return (
    <View style={[s.track, disabled && { opacity: 0.55 }]} accessibilityRole="radiogroup" accessibilityLabel="How the 3D view is built">
      <Animated.View pointerEvents="none" style={[s.pill, pill.style]} />
      {METHODS.map((m) => (
        <Press key={m.key} to={0.98} accessibilityRole="radio" accessibilityState={{ checked: m.key === value, disabled }} aria-checked={m.key === value} disabled={disabled}
          accessibilityLabel={`${m.label}, ${ready.includes(m.key) ? "ready" : m.time}`} onPress={() => m.key !== value && onChange(m.key)}
          onLayout={(e) => pill.measure(m.key, e.nativeEvent.layout)} style={s.option}>
          <T w={600} size={15} color={m.key === value ? C.onDark : C.ink}>{m.label}</T>
          <T size={14} color={m.key === value ? C.onDark : C.ink2}>{ready.includes(m.key) ? "Ready" : m.time}</T>
        </Press>
      ))}
    </View>
  );
}

const s = StyleSheet.create({
  track: { flexDirection: "row", padding: 4, borderRadius: R.sm, backgroundColor: C.surface, boxShadow: SHADOW.insetSm, maxWidth: 420, width: "100%" },
  pill: { position: "absolute", borderRadius: R.sm - 4, backgroundColor: C.dark },
  option: { flex: 1, minHeight: 48, paddingVertical: 6, paddingHorizontal: 8, alignItems: "center", justifyContent: "center" },
});
