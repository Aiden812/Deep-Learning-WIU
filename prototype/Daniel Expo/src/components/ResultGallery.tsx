/* The result page's picture when there is more to see than one photo: every photo and video that was
   added, one at a time. Videos can be played and scrubbed, with the outlines following along. */
import { useEvent } from "expo";
import { useVideoPlayer, VideoView, type VideoPlayer } from "expo-video";
import { useEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import { Image, PanResponder, ScrollView, StyleSheet, View, type ViewStyle } from "react-native";
import Svg from "react-native-svg";
import { CONDITIONS, type ConditionKey } from "../data";
import { Icon } from "../icons";
import { DET_KEYS, type DetBox, type Frame, type Result, type Slide } from "../screening";
import { C, R, SHADOW } from "../theme";
import { Press } from "./motion";
import { BottomFade, DetectionView, Outlines } from "./ResultParts";
import { T, isWeb, type Layout } from "./ui";

// Web only: leave up and down to the page, and handle sideways drags here.
const SIDEWAYS = (isWeb ? { touchAction: "pan-y", userSelect: "none" } : null) as ViewStyle | null;
const colourOf = (b: DetBox) => { const k = DET_KEYS[b.class]; return k ? CONDITIONS[k].color : C.check; };

export function ResultGallery({ result, slides, layout }: { result: Result; slides: Slide[]; layout: Layout }) {
  const [at, setAt] = useState(result.shown ?? 0);
  const slide = slides[at], many = slides.length > 1;
  const small = layout.narrow;
  const go = (to: number) => setAt(Math.max(0, Math.min(slides.length - 1, to)));

  const swipe = useRef((_by: number) => {});
  swipe.current = (by) => go(at + by);
  const pan = useMemo(() => PanResponder.create({
    onMoveShouldSetPanResponder: (_e, g) => Math.abs(g.dx) > 12 && Math.abs(g.dx) > Math.abs(g.dy) * 1.5,
    onPanResponderRelease: (_e, g) => { if (Math.abs(g.dx) > 40) swipe.current(g.dx < 0 ? 1 : -1); },
  }), []);

  const frame = (picture: ReactNode, words = true) => (
    <View {...(many ? pan.panHandlers : null)} style={[s.hero, { aspectRatio: small ? 4 / 3 : 16 / 10 }, many && SIDEWAYS]}>
      {picture}
      {words && <Words result={result} slide={slide} many={many} small={small} />}
      {many && (
        <>
          <View style={s.count}><T w={500} size={14} color="#fff" accessibilityLiveRegion="polite">{at + 1} of {slides.length}</T></View>
          {at > 0 && <Arrow side="left" onPress={() => go(at - 1)} />}
          {at < slides.length - 1 && <Arrow side="right" onPress={() => go(at + 1)} />}
        </>
      )}
    </View>
  );

  return (
    <View style={{ gap: 14 }}>
      {slide.video ? <VideoSlide key={at} slide={slide} video={slide.video} frame={frame} /> : frame(<Still slide={slide} />)}
      {many && (
        <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={s.strip}>
          {slides.map((x, i) => (
            <Press key={i} to={0.92} accessibilityRole="button" accessibilityState={{ selected: i === at }} onPress={() => go(i)}
              accessibilityLabel={`${x.label}, ${x.skipped ? "not checked" : x.top ? CONDITIONS[x.top.key].name : "nothing stood out"}`}
              style={[s.thumb, i === at && s.thumbOn]}>
              <View style={[s.thumbIn, !!x.skipped && { opacity: 0.45 }]}>
                {x.thumb && <Image source={{ uri: x.thumb }} style={StyleSheet.absoluteFill} resizeMode="cover" />}
                {x.kind === "video" && <Icon name="play" size={20} color="#fff" />}
              </View>
              {x.top && <View style={[s.sign, { backgroundColor: CONDITIONS[x.top.key].color }]} />}
            </Press>
          ))}
        </ScrollView>
      )}
    </View>
  );
}

function Still({ slide }: { slide: Slide }) {
  if (slide.view) return <View style={StyleSheet.absoluteFill}><DetectionView view={slide.view} /></View>;
  const uri = slide.kind === "image" ? slide.uri : slide.thumb;
  return uri ? <Image source={{ uri }} style={StyleSheet.absoluteFill} resizeMode="contain" accessibilityLabel={slide.label} />
    : <View style={s.none}><Icon name="video-off" size={32} color={C.onDark2} /></View>;
}

/* What this photo or video showed, over the bottom of the picture. */
function Words({ result, slide, many, small }: { result: Result; slide: Slide; many: boolean; small: boolean }) {
  const key: ConditionKey | undefined = slide.skipped ? undefined : slide.top?.key ?? (result.key === "normal" ? "normal" : undefined);
  const kicker = slide.skipped ? "Not checked" : slide.top ? (slide.top.confident ? "Looks most like" : "Might be") : "Our screening says";
  const name = key ? CONDITIONS[key].name : slide.skipped ? null : "Nothing stood out";
  const text = slide.skipped ?? (key ? CONDITIONS[key].aka : null);
  return (
    <View style={s.words} pointerEvents="none">
      <BottomFade />
      <T size={15} color="#fff" style={{ opacity: 0.85 }}>{many ? `${slide.label} · ${kicker}` : kicker}</T>
      {name && <T size={small ? 34 : 44} color="#fff" style={{ letterSpacing: -1.2, lineHeight: small ? 36 : 46 }}>{name}</T>}
      {text && <T color="#fff" style={{ marginTop: 4, opacity: 0.85 }}>{text}</T>}
    </View>
  );
}

function Arrow({ side, onPress }: { side: "left" | "right"; onPress: () => void }) {
  return (
    <View style={[s.arrow, { [side]: 12 }]} pointerEvents="box-none">
      <Press to={0.88} accessibilityRole="button" accessibilityLabel={side === "left" ? "Previous" : "Next"} onPress={onPress} hitSlop={8} style={s.round}>
        <Icon name={side === "left" ? "chevron-left" : "chevron-right"} size={22} color="#fff" />
      </Press>
    </View>
  );
}

/* ---------- Video ---------- */
const clock = (t: number) => { const d = Math.floor(t * 10); return `${Math.floor(d / 600)}:${String(Math.floor(d / 10) % 60).padStart(2, "0")}.${d % 10}`; };

/* The checked frame on screen at `t`. None if the nearest one is too far away to be the same picture. */
function frameAt(frames: Frame[], t: number, reach: number): Frame | null {
  let lo = 0, hi = frames.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (frames[mid].t < t) lo = mid + 1; else hi = mid; }
  const near = [frames[lo - 1], frames[lo]].filter(Boolean).sort((a, b) => Math.abs(a.t - t) - Math.abs(b.t - t))[0];
  return near && Math.abs(near.t - t) <= reach ? near : null;
}

/* Moves the video to wherever it was last asked to go, one move at a time. Starting a new one before the
   picture has arrived cancels it, so a drag would otherwise show nothing until it stops. */
function useSeeker(player: VideoPlayer, view: RefObject<VideoView | null>, onShown: (t: number) => void) {
  const want = useRef<number | null>(null), busy = useRef(false), live = useRef(true);
  const shown = useRef(onShown);
  shown.current = onShown;
  useEffect(() => { live.current = true; return () => { live.current = false; }; }, []);
  const step = () => {
    const to = want.current;
    if (!live.current || to === null) { busy.current = false; return; }
    want.current = null;
    busy.current = true;
    let done = false;
    const arrived = () => {
      if (done) return;
      done = true;
      clearTimeout(limit);
      if (live.current) shown.current(to);
      requestAnimationFrame(step); // after this picture has been drawn
    };
    // The web says when the picture is there. Phones don't, so they get a moment for each.
    const el: HTMLVideoElement | undefined = isWeb ? (view.current as any)?.nativeRef?.current : undefined;
    const limit = setTimeout(arrived, el ? 1500 : 80);
    el?.addEventListener("seeked", arrived, { once: true });
    player.currentTime = to;
  };
  return (to: number) => { want.current = to; if (!busy.current) step(); };
}

type Mark = { from: number; to: number; color: string };
/* The stretches of the video where something was outlined. */
function marksOf(frames: Frame[], reach: number): Mark[] {
  const marks: Mark[] = [];
  for (const f of frames) {
    if (!f.boxes.length) continue;
    const color = colourOf(f.boxes[0]), last = marks[marks.length - 1];
    if (last && last.color === color && f.t - last.to <= reach) last.to = f.t;
    else marks.push({ from: f.t, to: f.t, color });
  }
  return marks;
}

function VideoSlide({ slide, video, frame }: { slide: Slide; video: NonNullable<Slide["video"]>; frame: (picture: ReactNode, words?: boolean) => ReactNode }) {
  const { frames, start } = video;
  const player = useVideoPlayer(slide.headers ? { uri: slide.uri, headers: slide.headers } : slide.uri, (p) => { p.muted = true; });
  const { status } = useEvent(player, "statusChange", { status: player.status });
  const { isPlaying } = useEvent(player, "playingChange", { isPlaying: player.playing });
  const [time, setTime] = useState(start);    // where the dot is
  const [shown, setShown] = useState(start);  // the picture on screen, which can be a little behind it
  const [touched, setTouched] = useState(false); // the words make way once the video is being used
  const resume = useRef(false);
  const view = useRef<VideoView>(null);
  const moveTo = useSeeker(player, view, setShown);

  const end = frames.length ? frames[frames.length - 1].t : 0;
  const length = Number.isFinite(player.duration) && player.duration > 0 ? player.duration : end; // recordings made in a browser have no length
  const reach = Math.max(0.2, frames.length > 1 ? (1.5 * (end - frames[0].t)) / (frames.length - 1) : 0);
  const marks = useMemo(() => marksOf(frames, reach), [frames, reach]);

  // Opens on the clearest sign.
  const ready = status === "readyToPlay";
  useEffect(() => { if (!touched) player.currentTime = start; }, [player, ready]);

  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    const tick = () => { setTime(player.currentTime); setShown(player.currentTime); raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, player]);

  if (status === "error") {
    return <>{frame(<Still slide={slide} />)}<T size={14} color={C.ink2}>This video can't be played here, so this is a still from it.</T></>;
  }

  const seek = (t: number) => { const to = Math.max(0, Math.min(length, t)); setTouched(true); setTime(to); moveTo(to); };
  const toggle = () => {
    setTouched(true);
    if (isPlaying) return player.pause();
    if (time >= length - 0.05) seek(0);
    player.play();
  };
  const scrub = (on: boolean) => {
    if (on) { resume.current = isPlaying; player.pause(); }
    player.scrubbingModeOptions = { scrubbingModeEnabled: on };
    if (!on && resume.current) player.play();
  };
  const boxes = frameAt(frames, shown, reach)?.boxes ?? [];

  return (
    <>
      {frame(
        <>
          <VideoView ref={view} player={player} style={s.video} contentFit="contain" nativeControls={false} playsInline surfaceType="textureView" accessibilityLabel={slide.label} />
          <View style={StyleSheet.absoluteFill} pointerEvents="none">
            <Svg width="100%" height="100%" viewBox={`0 0 ${video.w} ${video.h}`} preserveAspectRatio="xMidYMid meet"><Outlines w={video.w} h={video.h} boxes={boxes} /></Svg>
          </View>
        </>, !touched)}
      <View style={{ gap: 4 }}>
        <View style={s.controls}>
          <Press to={0.9} accessibilityRole="button" accessibilityLabel={isPlaying ? "Pause" : "Play"} onPress={toggle} style={s.play}>
            <Icon name={isPlaying ? "pause" : "play"} size={20} color={C.onDark} />
          </Press>
          <Scrubber time={time} length={length} marks={marks} onSeek={seek} onScrub={scrub} />
          <T size={14} color={C.ink2} style={{ fontVariant: ["tabular-nums"] }}>{clock(time)} / {clock(length)}</T>
        </View>
        {marks.length > 0 && <T size={14} color={C.ink2}>The coloured parts are where something stood out.</T>}
      </View>
    </>
  );
}

function Scrubber({ time, length, marks, onSeek, onScrub }: {
  time: number; length: number; marks: Mark[]; onSeek: (t: number) => void; onScrub: (on: boolean) => void;
}) {
  const [width, setWidth] = useState(0);
  const origin = useRef(0); // where the bar starts on the page, for a finger that wanders off it
  const share = (t: number) => (length > 0 ? Math.max(0, Math.min(1, t / length)) * 100 : 0);
  const to = (x: number) => { if (width) onSeek((x / width) * length); };
  const keys = isWeb ? {
    tabIndex: 0 as const,
    onKeyDown: (e: any) => {
      const next = ({ ArrowLeft: time - 0.1, ArrowRight: time + 0.1, Home: 0, End: length } as Record<string, number>)[e.nativeEvent.key];
      if (next !== undefined) { e.preventDefault(); onSeek(next); }
    },
  } : null;
  return (
    <View {...keys} role="slider" aria-label="Position in the video" aria-valuemin={0} aria-valuemax={Math.round(length)} aria-valuenow={Math.round(time)} aria-valuetext={clock(time)}
      accessibilityActions={[{ name: "increment" }, { name: "decrement" }]}
      onAccessibilityAction={(e) => onSeek(time + (e.nativeEvent.actionName === "increment" ? 0.5 : -0.5))}
      onLayout={(e) => setWidth(e.nativeEvent.layout.width)}
      onStartShouldSetResponder={() => true} onResponderTerminationRequest={() => false}
      onResponderGrant={(e) => { origin.current = e.nativeEvent.pageX - e.nativeEvent.locationX; onScrub(true); to(e.nativeEvent.locationX); }}
      onResponderMove={(e) => to(e.nativeEvent.pageX - origin.current)}
      onResponderRelease={() => onScrub(false)} onResponderTerminate={() => onScrub(false)}
      style={[s.scrub, isWeb && ({ touchAction: "none", cursor: "pointer" } as unknown as ViewStyle)]}>
      <View style={s.track} pointerEvents="none">
        <View style={[s.played, { width: `${share(time)}%` }]} />
        {marks.map((m, i) => <View key={i} style={[s.mark, { left: `${share(m.from)}%`, width: `${share(m.to) - share(m.from)}%`, backgroundColor: m.color }]} />)}
      </View>
      <View style={[s.knob, { left: `${share(time)}%` }]} pointerEvents="none" />
    </View>
  );
}

const s = StyleSheet.create({
  hero: { borderRadius: R.lg, overflow: "hidden", backgroundColor: C.dark, width: "100%", boxShadow: SHADOW.raise },
  // Sized outright: on the web this is a bare <video>, which absoluteFill leaves at its own pixel size, cropped.
  video: { position: "absolute", top: 0, left: 0, width: "100%", height: "100%" },
  none: { flex: 1, alignItems: "center", justifyContent: "center" },
  words: { position: "absolute", left: 0, right: 0, bottom: 0, paddingTop: 48, paddingHorizontal: 24, paddingBottom: 22 },
  count: { position: "absolute", top: 14, right: 14, paddingVertical: 5, paddingHorizontal: 12, borderRadius: 999, backgroundColor: "rgba(18,17,16,0.72)" },
  arrow: { position: "absolute", top: 0, bottom: 0, justifyContent: "center" },
  round: { width: 44, height: 44, borderRadius: 22, alignItems: "center", justifyContent: "center", backgroundColor: "rgba(18,17,16,0.72)" },
  strip: { gap: 10, padding: 4 },
  thumb: { width: 68, height: 68, borderRadius: 18, padding: 3, borderWidth: 2, borderColor: "transparent" },
  thumbOn: { borderColor: C.dark },
  thumbIn: { flex: 1, borderRadius: 12, overflow: "hidden", backgroundColor: C.dark, alignItems: "center", justifyContent: "center" },
  sign: { position: "absolute", top: 0, right: 0, width: 16, height: 16, borderRadius: 8, borderWidth: 2, borderColor: C.bg },
  controls: { flexDirection: "row", alignItems: "center", gap: 14 },
  play: { width: 44, height: 44, borderRadius: 22, alignItems: "center", justifyContent: "center", backgroundColor: C.dark },
  scrub: { flex: 1, height: 44, justifyContent: "center" },
  track: { height: 10, borderRadius: 999, backgroundColor: C.surface2, overflow: "hidden", boxShadow: SHADOW.insetSm },
  played: { position: "absolute", left: 0, top: 0, bottom: 0, backgroundColor: C.scroll },
  mark: { position: "absolute", top: 0, bottom: 0, minWidth: 4 },
  knob: { position: "absolute", width: 20, height: 20, marginLeft: -10, borderRadius: 10, backgroundColor: C.dark, borderWidth: 3, borderColor: C.surface },
});
