/* The result itself: the photo or drawing with the finding, and what it says in words.
   The numbers behind it are under More details. */
import { useState, type ReactNode } from "react";
import { Image, StyleSheet, View } from "react-native";
import { conditionArt } from "../art";
import { CLASS_ORDER, CONDITIONS } from "../data";
import { Icon } from "../icons";
import { LOW_CONFIDENCE, percent, type Note, type Result } from "../screening";
import { C, R, SHADOW } from "../theme";
import { Chevron, Collapse, PopIn, Press } from "./motion";
import { ResultGallery } from "./ResultGallery";
import { BottomFade, Bars, DetectionView, Ring } from "./ResultParts";
import { Card, T, type Layout } from "./ui";

/* The number a result shows, and what it measures. */
export const ringOf = (r: Result) => {
  const value = r.ring?.value ?? r.probs?.[r.key] ?? 0;
  return { pct: Math.round(value * 100), text: percent(value), title: r.ring?.title || "Likelihood" };
};

export function ResultPicture({ result: res, layout, compact }: { result: Result; layout: Layout; compact?: boolean }) {
  const c = CONDITIONS[res.key];
  const isArt = !res.photoUrl && !res.view;
  const small = compact || layout.narrow;
  return (
    <View style={[s.hero, { aspectRatio: small ? 4 / 3 : 16 / 10 }, isArt && { backgroundColor: C.peach }]}>
      {res.view ? <View style={StyleSheet.absoluteFill}><DetectionView view={res.view} /></View>
        : res.photoUrl ? <Image source={{ uri: res.photoUrl }} style={StyleSheet.absoluteFill} resizeMode="cover" accessibilityLabel="The photo that was checked" />
        : <Image source={conditionArt[res.key]} resizeMode="contain" style={[s.heroArt, small && { width: "41%" }]} />}
      {res.demo && (
        <View style={s.simTag}><Icon name="flask-conical" size={14} color="#fff" /><T size={13} color="#fff">Sample · simulated</T></View>
      )}
      {!compact && (
        <View style={[s.overlay, isArt && { top: 0, justifyContent: "flex-end", maxWidth: small ? "64%" : "52%" }]}>
          {!isArt && <BottomFade />}
          <T size={15} color={isArt ? C.ink : "#fff"} style={{ opacity: 0.85 }}>{res.kicker || "Looks most like"}</T>
          <T size={small ? 34 : 44} color={isArt ? C.ink : "#fff"} style={{ letterSpacing: -1.2, lineHeight: small ? 36 : 46 }}>{c.name}</T>
          <T color={isArt ? C.ink : "#fff"} style={{ marginTop: 4, opacity: 0.85 }}>{c.aka}</T>
        </View>
      )}
    </View>
  );
}

/* Photos that were skipped, and how much of each video was checked. */
function Notes({ notes }: { notes: Note[] }) {
  if (!notes.length) return null;
  return (
    <View style={{ gap: 6 }}>
      {notes.map((n, i) => (
        <View key={i} style={{ flexDirection: "row", gap: 8, alignItems: "flex-start" }}>
          <View style={{ marginTop: 3 }}><Icon name={n.icon} size={16} color={C.ink2} /></View>
          <T size={14} color={C.ink2} style={{ flex: 1 }}><T w={500} size={14}>{n.bold}</T>{n.text}</T>
        </View>
      ))}
    </View>
  );
}

/* `under` goes below the picture. */
export function ResultBody({ result: res, layout, under }: { result: Result; layout: Layout; under?: ReactNode }) {
  const [open, setOpen] = useState(false);
  const [opened, setOpened] = useState(0); // the ring and bars fill each time they are opened, not while hidden
  const c = CONDITIONS[res.key];
  const bars = res.bars || CLASS_ORDER.map((k) => ({ key: k, value: res.probs?.[k] ?? 0 }));
  const { pct, text: pctText } = ringOf(res);
  const what = res.demo ? "this sample" : res.what || "your photo";
  const ringText = res.ring?.text ?? `How closely ${what} match${res.plural ? "" : "es"}. A dentist must confirm.`;
  const low = res.lowConf ?? (res.probs && pct / 100 < LOW_CONFIDENCE ? "The model isn't sure. Try a brighter, closer shot." : null);
  const healthy = res.key === "normal";
  const notes = res.notes || [];
  const wide = layout.wide;

  return (
    <View style={{ flexDirection: wide ? "row" : "column", gap: wide ? 32 : 20, alignItems: wide ? "flex-start" : "stretch" }}>
      <View style={wide ? { flex: 1.25, minWidth: 0 } : undefined}>
        {res.slides && (res.slides.length > 1 || res.slides[0].video) ? <ResultGallery result={res} slides={res.slides} layout={layout} />
          : <ResultPicture result={res} layout={layout} />}
        {under}
      </View>
      <Card narrow={layout.narrow} style={[{ gap: 22 }, wide && { flex: 1, minWidth: 0 }]}>
        <View style={s.headRow}>
          <PopIn delay={280} style={[s.verdict, { backgroundColor: c.color }]}><Icon name={healthy ? "check" : "stethoscope"} size={26} color="#fff" /></PopIn>
          <View style={{ flex: 1 }}>
            <T w={600} size={19}>{healthy ? "Looks healthy" : "Needs a check"}</T>
            <T size={15} color={C.ink2}>{healthy ? `None of the five conditions stood out in ${what}. A dentist must confirm.` : `Something in ${what} is worth showing to a dentist.`}</T>
          </View>
        </View>

        {low && <View style={s.lowConf}><Icon name="image-off" /><T size={15} style={{ flex: 1 }}>{low}</T></View>}
        <Notes notes={notes.filter((n) => n.icon !== "film")} />

        <View style={s.more}>
          <Press to={0.98} role="button" aria-expanded={open} onPress={() => { if (!open) setOpened(opened + 1); setOpen(!open); }} style={s.moreBtn}>
            <T w={500} style={{ flex: 1 }}>More details</T>
            <Chevron up={open} />
          </Press>
          <Collapse open={open}>
            <View key={opened} style={{ gap: 20, paddingTop: 12, paddingBottom: 8 }}>
              <View style={s.headRow}>
                <Ring pct={pct} text={pctText} color={c.color} label={pctText} />
                <T size={14} color={C.ink2} style={{ flex: 1 }}>{ringText}</T>
              </View>
              <Notes notes={notes.filter((n) => n.icon === "film")} />
              {bars.length > 0 && <View style={s.probs}><Bars bars={bars} top={res.key} title={res.barsTitle} narrow={layout.narrow || wide} /></View>}
            </View>
          </Collapse>
        </View>
      </Card>
    </View>
  );
}

const s = StyleSheet.create({
  hero: { borderRadius: R.lg, overflow: "hidden", backgroundColor: C.dark, width: "100%", boxShadow: SHADOW.raise },
  heroArt: { position: "absolute", right: "1%", top: "4%", height: "92%", width: "48%" },
  simTag: {
    position: "absolute", top: 14, left: 14, flexDirection: "row", alignItems: "center", gap: 6,
    paddingVertical: 6, paddingHorizontal: 12, borderRadius: 999, backgroundColor: "rgba(18,17,16,0.72)", zIndex: 2,
  },
  overlay: { position: "absolute", left: 0, right: 0, bottom: 0, paddingTop: 48, paddingHorizontal: 24, paddingBottom: 22 },
  headRow: { flexDirection: "row", alignItems: "center", gap: 16 },
  verdict: { width: 56, height: 56, borderRadius: 28, alignItems: "center", justifyContent: "center" },
  more: { borderTopWidth: 1, borderTopColor: C.surface2, paddingTop: 8, marginBottom: -8 },
  moreBtn: { flexDirection: "row", alignItems: "center", gap: 12, minHeight: 44 },
  lowConf: { flexDirection: "row", alignItems: "center", gap: 10, paddingVertical: 12, paddingHorizontal: 16, borderRadius: R.sm, backgroundColor: C.peach },
  probs: { padding: 18, borderRadius: R.md, boxShadow: SHADOW.inset },
});
