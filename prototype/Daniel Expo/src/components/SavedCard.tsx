/* A saved screening in a list, and the pieces it shares with the compare page. */
import { useEffect, useState } from "react";
import { Image, StyleSheet, View } from "react-native";
import { conditionArt } from "../art";
import { CONDITIONS } from "../data";
import { Icon } from "../icons";
import { fromRecord } from "../screening";
import { useScreenings, type Saved } from "../state/screenings";
import { C, R, SHADOW } from "../theme";
import { ringOf } from "./ResultBody";
import { Enter, PopIn, Press } from "./motion";
import { Dot, T } from "./ui";

export const day = (t: number) => new Date(t * 1000).toLocaleDateString("en-SG", { day: "numeric", month: "short", year: "numeric" });
export const time = (t: number) => new Date(t * 1000).toLocaleTimeString("en-SG", { hour: "numeric", minute: "2-digit" });

export function Thumb({ item, size }: { item: Saved; size: number }) {
  const { photo } = useScreenings();
  const [uri, setUri] = useState<string | null>(null);
  useEffect(() => {
    if (!item.has_photo) return;
    let live = true;
    photo(item.id, true).then((u) => live && setUri(u), () => {}); // the drawing stays if it can't load
    return () => { live = false; };
  }, [item.id, item.has_photo, photo]);
  return (
    <View style={[s.thumb, { width: size, height: size }]}>
      <Image source={conditionArt[item.condition]} resizeMode="contain" style={{ width: "100%", height: "100%" }} />
      {uri && <Enter from={0} style={StyleSheet.absoluteFill}><Image source={{ uri }} style={StyleSheet.absoluteFill} resizeMode="cover" accessibilityIgnoresInvertColors /></Enter>}
    </View>
  );
}

export function SavedCard({ item, onPress, selected }: { item: Saved; onPress: () => void; selected?: boolean }) {
  const c = CONDITIONS[item.condition], r = ringOf(fromRecord(item.record, null));
  return (
    <Press to={0.98} lift={3} onPress={onPress} accessibilityRole={selected === undefined ? "button" : "checkbox"}
      accessibilityState={selected === undefined ? undefined : { checked: selected }}
      accessibilityLabel={`${c.name}, ${day(item.created_at)}, ${time(item.created_at)}`}
      style={({ pressed }) => [s.card, { boxShadow: selected ? `0 0 0 3px ${C.ink}` : pressed ? SHADOW.insetSm : SHADOW.raiseSm }]}>
      <Thumb item={item} size={84} />
      <View style={{ flex: 1, minWidth: 0, gap: 2 }}>
        <T size={14} color={C.ink2}>{day(item.created_at)} · {time(item.created_at)}</T>
        <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}><Dot color={c.color} /><T w={600} size={18} numberOfLines={1} style={{ flexShrink: 1 }}>{c.name}</T></View>
        <T size={14} color={C.ink2}>{r.title} · {r.text}</T>
      </View>
      {selected === undefined ? <Icon name="chevron-right" color={C.ink3} />
        : <View style={[s.tick, selected && { backgroundColor: C.dark, borderColor: C.dark }]}>{selected && <PopIn><Icon name="check" size={16} color={C.onDark} /></PopIn>}</View>}
    </Press>
  );
}

const s = StyleSheet.create({
  thumb: { borderRadius: 18, overflow: "hidden", backgroundColor: C.peach, alignItems: "center", justifyContent: "flex-end" },
  card: { flexDirection: "row", alignItems: "center", gap: 16, padding: 12, borderRadius: R.md, backgroundColor: C.surface },
  tick: { width: 28, height: 28, borderRadius: 14, borderWidth: 2, borderColor: C.ink3, alignItems: "center", justifyContent: "center" },
});
