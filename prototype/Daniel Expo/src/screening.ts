/* Screening logic, ported from prototype/Daniel/js/app.js (predict, fromModel, samples).
   The server runs a mouth gate, then the YOLO detector, on every photo and video frame. */
import { Image, Platform } from "react-native";
import { streamPredict } from "./api";
import { CLASS_ORDER, CONDITIONS, type ConditionKey } from "./data";
import type { IconName } from "./icons";
import { photoQualityIssue } from "./platform/media";

export type MediaKind = "image" | "video";
export type MediaItem = {
  id: number;
  kind: MediaKind;
  uri: string;            // file:// on native, blob: or data: on web
  thumb: string | null;   // still image for the grid (the photo itself, or a video frame)
  name: string;
  mime: string;
  file?: Blob;            // web only: what FormData uploads
};
export type Labelled = MediaItem & { label: string };

export type Note = { icon: IconName; bold: string; text: string };
type Point = [number, number];
export type DetBox = { class: string; display_name: string; conf: number; confident: boolean; box: [number, number, number, number]; quad?: Point[] };
export type DetView = { src: string; w: number; h: number; boxes: DetBox[] };
/* One moment of a video that was checked, with its outlines as fractions of the full picture. */
export type Frame = { t: number; boxes: DetBox[] };
/* One photo or video to look through on the result page. `top` is its own strongest sign, if it was flagged. */
export type Slide = {
  kind: MediaKind; label: string; uri: string; thumb: string | null;
  name?: string; mime?: string;
  headers?: Record<string, string>; // a saved video on a phone, which streams it from the server
  skipped?: string;       // why it wasn't checked
  top?: { key: ConditionKey; confident: boolean };
  view?: DetView | null;
  video?: { w: number; h: number; start: number; frames: Frame[] };
};
export type Bar = { key: ConditionKey; value: number };
export type Ring = { value: number; title?: string; text?: string };

export type Result = {
  key: ConditionKey;
  what?: string;
  plural?: boolean;
  demo?: boolean;
  photoUrl?: string | null;
  view?: DetView | null;
  /* Everything that was added, in order, with its own finding. */
  slides?: Slide[];
  shown?: number;         // the slide the result came from
  kicker?: string;
  ring?: Ring;
  bars?: Bar[];
  barsTitle?: string;
  lowConf?: string | null;
  notes?: Note[];
  probs?: Record<ConditionKey, number>;
};
/* `retry`: the server failed, not the photo, so the same photos can be sent again. */
export type Unclear = { unclear: true; media: Labelled; title?: string; why: string; retry?: boolean };

export const LOW_CONFIDENCE = 0.55; // for the simulated samples
// 0.16 -> "16%". Small scores keep their real size instead of rounding to 0%.
export const percent = (v: number) => (v >= 0.01 || v <= 0 ? `${Math.round(v * 100)}%` : v >= 0.001 ? `${(v * 100).toFixed(1)}%` : "<0.1%");
export const VIDEO_EXT = /\.(mp4|mov|m4v|webm|avi|mkv|3gp)$/i;

export function kindOf(mime: string | undefined | null, name = ""): MediaKind | null {
  const t = mime || "";
  if (t.startsWith("image/")) return "image";
  if (t.startsWith("video/") || VIDEO_EXT.test(name)) return "video";
  if (/\.(jpe?g|png|gif|webp|heic|heif|bmp)$/i.test(name)) return "image";
  return null;
}

// "Photo", "Video" when there is one of a kind; "Photo 1", "Photo 2"... otherwise.
export function labelled(list: MediaItem[]): Labelled[] {
  const total = { image: 0, video: 0 }, seen = { image: 0, video: 0 };
  list.forEach((m) => total[m.kind]++);
  return list.map((m) => {
    const n = ++seen[m.kind], word = m.kind === "image" ? "Photo" : "Video";
    return { ...m, label: total[m.kind] > 1 ? `${word} ${n}` : word };
  });
}

// "2 photos and 1 video"
export function describe(list: MediaItem[]): string {
  const n = { image: 0, video: 0 };
  list.forEach((m) => n[m.kind]++);
  return ([["image", "photo"], ["video", "video"]] as const).filter(([k]) => n[k])
    .map(([k, w]) => `${n[k]} ${w}${n[k] > 1 ? "s" : ""}`).join(" and ");
}

// YOLO detector classes -> this app's keys.
export const DET_KEYS: Record<string, ConditionKey> = {
  Calculus: "calculus", Caries: "caries", Hypodontia: "hypodontia",
  Mouth_Ulcer: "ulcer", Tooth_Discoloration: "discolouration",
};
const DET_ORDER = CLASS_ORDER.filter((k) => k !== "normal");

// Mouth-gate outcomes, in plain words: [title when nothing could be checked, reason for one skipped item].
const GATE_REASONS: Record<string, [string, string]> = {
  no_mouth: ["We can't see a mouth", "it doesn't show a mouth or teeth."],
  mouth_not_found: ["We can't find your mouth", "we couldn't find the mouth. Face the camera with your mouth open."],
  mouth_too_small: ["Your mouth is too small in the frame", "the mouth is too small. Move the camera closer."],
  mouth_closed: ["Your mouth looks closed", "the mouth looks closed. Open wide or smile so your teeth show."],
  unreadable: ["We couldn't open this photo", "we couldn't open this file. Try a JPG or PNG."],
  unreadable_video: ["We couldn't open this video", "we couldn't read this video. Try an MP4 or MOV."],
};
const RETAKE_TIP = "Take a close-up of your teeth with your lips pulled back, or a front-facing shot with your mouth open.";
const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);
const mostCommon = (counts: Record<string, number>) => Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0];

export const imageSize = (uri: string) => new Promise<{ w: number; h: number }>((res, rej) =>
  Image.getSize(uri, (w, h) => res({ w, h }), rej));

/* The file part FormData uploads: a Blob on web, a { uri, name, type } descriptor on native. */
async function filePart(m: MediaItem): Promise<any> {
  if (Platform.OS !== "web") return { uri: m.uri, name: m.name, type: m.mime };
  return m.file ?? (await (await fetch(m.uri)).blob());
}

// Drops photos that are clearly unusable here first (web only), then streams the rest to the
// server, which runs every photo and every video frame through the pipeline and combines them.
export async function predict(
  list: Labelled[],
  onProgress?: (done: number, total: number | null) => void,
  signal?: AbortSignal,
): Promise<Result | Unclear> {
  const send: Labelled[] = [], skipped: (Labelled & { why: string })[] = [];
  for (const m of list) {
    const why = m.kind === "image" ? await photoQualityIssue(m.uri) : null;
    if (why) skipped.push({ ...m, why });
    else send.push(m);
  }
  if (!send.length) return { unclear: true, media: skipped[0], why: skipped[0].why };

  const form = new FormData();
  for (const m of send) {
    const name = m.name || (m.kind === "video" ? "video.mp4" : "photo.png");
    const part = await filePart(m);
    if (Platform.OS === "web") form.append("files", part, name);
    else form.append("files", part);
  }
  let out: any;
  try {
    out = await streamPredict(form, onProgress, signal);
  } catch (err) {
    if (signal?.aborted) throw err; // the user cancelled: there is nothing to show
    const msg = err instanceof Error ? err.message : "";
    return {
      unclear: true, retry: true, media: send[0], title: "We couldn't finish the check",
      why: msg || "The server isn't responding. Please try again in a moment.",
    };
  }
  const res = await fromModel(out, send, skipped);
  if (!("unclear" in res)) {
    res.slides = await Promise.all(list.map((m) => slideOf(out, m, send.findIndex((x) => x.id === m.id), skipped.find((x) => x.id === m.id)?.why)));
    const from = out.photos.find((p: any) => p.index === out.show_photo).source;
    res.shown = list.findIndex((m) => m.id === send[from].id);
  }
  return res;
}

const strongest = (boxes: DetBox[]): DetBox | undefined => boxes.slice().sort((a, b) => +b.confident - +a.confident || b.conf - a.conf)[0];
// Confident boxes, or the weaker ones when nothing is confident.
const drawn = (boxes: DetBox[]) => (boxes.some((b) => b.confident) ? boxes.filter((b) => b.confident) : boxes);

async function slideOf(out: any, m: Labelled, index: number, why?: string): Promise<Slide> {
  const slide: Slide = { kind: m.kind, label: m.label, uri: m.uri, thumb: m.thumb, name: m.name, mime: m.mime };
  if (index < 0) return { ...slide, skipped: cap(why ?? "it couldn't be checked.") };
  const source = out.sources[index];
  if (!source.accepted) return { ...slide, skipped: cap(reasonOf(source.reasons)) };
  const frames: any[] = out.photos.filter((p: any) => p.source === index);
  // Like the result itself, a photo or video that wasn't flagged draws no boxes.
  const boxesOf = (p: any): DetBox[] => (source.flagged && p.detection?.boxes) || [];
  const top = strongest(frames.flatMap(boxesOf));
  if (top && DET_KEYS[top.class]) slide.top = { key: DET_KEYS[top.class], confident: top.confident };
  const best = top && frames.find((p) => boxesOf(p).includes(top));
  slide.view = best ? await detectionView(best) : null;
  if (m.kind === "video" && source.width) {
    slide.video = {
      w: source.width, h: source.height, start: best?.t ?? 0,
      frames: frames.filter((p) => p.t !== null).map((p) => ({ t: p.t, boxes: drawn(boxesOf(p)).map((b) => onFullPicture(b, p.gate?.box)) })),
    };
  }
  return slide;
}

/* On a face, the detector sees only the mouth, cut out and turned level. This puts its box back on the
   whole picture: `corners` are the cut-out's, clockwise from its top left. */
function onFullPicture(b: DetBox, corners?: Point[] | null): DetBox {
  if (!corners) return b;
  const [o, right, , down] = corners, [x1, y1, x2, y2] = b.box;
  const at = (u: number, v: number): Point => [0, 1].map((i) => o[i] + u * (right[i] - o[i]) + v * (down[i] - o[i])) as Point;
  return { ...b, quad: [at(x1, y1), at(x2, y1), at(x2, y2), at(x1, y2)] };
}

// Turns the server's combined result into what the result card draws.
// `send` is what went to the server (same order as out.sources); `skipped` failed the quick check.
const reasonOf = (counts: Record<string, number>) => (GATE_REASONS[mostCommon(counts || {}) ?? ""] || [])[1] || "it couldn't be checked.";

async function fromModel(out: any, send: Labelled[], skipped: (Labelled & { why: string })[]): Promise<Result | Unclear> {
  if (out.rejected) {
    const counts: Record<string, number> = {};
    out.sources.forEach((s: any) => Object.entries(s.reasons as Record<string, number>).forEach(([k, v]) => (counts[k] = (counts[k] || 0) + v)));
    const [title, reason] = GATE_REASONS[mostCommon(counts) ?? ""] || ["We can't read this", "it couldn't be checked."];
    const why = send.length === 1 && send[0].kind === "image" ? `${cap(reason)} ${RETAKE_TIP}`
      : `None of ${send.length > 1 ? "them" : "the frames"} could be checked. Mostly, ${reason} ${RETAKE_TIP}`;
    return { unclear: true, media: send[0], title, why };
  }

  // Notes on photos skipped here or by the mouth gate, and a line per video.
  const notes: Note[] = skipped.map((m) => ({ icon: "image-off", bold: m.label, text: ` skipped. ${m.why}` }));
  out.sources.forEach((s: any) => {
    const m = send[s.index];
    if (!s.accepted) {
      notes.push({ icon: s.kind === "video" ? "video-off" : "image-off", bold: m.label, text: ` skipped: ${reasonOf(s.reasons)}` });
    } else if (s.kind === "video") {
      const flagged = s.flagged_frames ? `, ${s.flagged_frames} worth a check` : "";
      notes.push({ icon: "film", bold: m.label, text: `: ${s.accepted} of ${s.frames} frames checked${flagged}.` });
    }
  });

  const used: Labelled[] = out.sources.filter((s: any) => s.accepted).map((s: any) => send[s.index]);
  const nImg = used.filter((m) => m.kind === "image").length, nVid = used.length - nImg;
  const res: Result = {
    key: "check",
    notes,
    plural: used.length > 1,
    what: used.length === 1 ? `your ${nImg ? "photo" : "video"}`
      : !nVid ? `your ${nImg} photos` : !nImg ? `your ${nVid} videos` : `your photos and video${nVid > 1 ? "s" : ""}`,
  };

  const what = res.what!;
  const findings = (out.findings || []).filter((f: any) => DET_KEYS[f.class]);
  const top = findings[0];
  const shown = out.photos.find((p: any) => p.index === out.show_photo);
  const shownSrc = send[shown.source];
  // A healthy verdict draws no boxes (a video can have a few weak ones without being flagged).
  res.view = !out.flagged ? null : await detectionView(shown);
  res.photoUrl = shown.image || (shownSrc.kind === "image" ? shownSrc.uri : shownSrc.thumb);

  // YOLO's strongest score for each condition, with no cut-off, so nothing shows a made-up 0%.
  res.bars = DET_ORDER.map((k) => ({ key: k, value: (out.scores[Object.keys(DET_KEYS).find((c) => DET_KEYS[c] === k)!] as number) ?? 0 }));
  res.barsTitle = "How strongly each condition showed";
  const value = Math.max(...res.bars.map((b) => b.value));
  const flagAt = percent(out.threshold), sureAt = percent(out.detector_conf);
  if (out.flagged && top) {
    res.key = DET_KEYS[top.class];
    res.kicker = top.confident ? "Looks most like" : "Might be";
    res.ring = { value, title: "Strongest sign", text: `How strongly the clearest sign showed in ${what}. We flag from ${flagAt}, and are confident from ${sureAt}.` };
    if (!top.confident) res.lowConf = `This looks most like ${res.key === "ulcer" ? "a " : ""}${CONDITIONS[res.key].name.toLowerCase()}, but we're not certain. A dentist can confirm.`;
  } else {
    res.key = "normal";
    res.kicker = "Our screening says";
    res.ring = {
      value, title: "Strongest sign",
      text: value >= out.threshold ? "The strongest sign in any one frame. It showed in too few frames to flag. A dentist must confirm."
        : `The strongest sign of any condition in ${what}. We only flag from ${flagAt}. A dentist must confirm.`,
    };
  }
  return res;
}

// The detector's image of the shown photo with its boxes (confident ones, or the weaker
// ones when nothing is confident), drawn as an SVG so the boxes stay aligned at any size.
async function detectionView(photo: any): Promise<DetView | null> {
  const det = photo?.detection;
  if (!det || !det.boxes.length || !det.image) return null;
  const boxes = drawn(det.boxes);
  try {
    const { w, h } = await imageSize(det.image);
    return { src: det.image, w, h, boxes };
  } catch {
    return null;
  }
}

/* ---------------- Samples (simulated) ---------------- */
function mulberry(a: number) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeProbs(top: ConditionKey, topP: number, rand: () => number) {
  const rest = CLASS_ORDER.filter((k) => k !== top);
  const w = rest.map(() => rand() + 0.15);
  const sum = w.reduce((a, b) => a + b, 0);
  const probs = { [top]: topP } as Record<ConditionKey, number>;
  rest.forEach((k, i) => (probs[k] = (w[i] / sum) * (1 - topP)));
  return probs;
}

export function demoResult(key: ConditionKey): Result {
  const seedRand = mulberry(key.length * 977 + key.charCodeAt(0));
  return { key, probs: makeProbs(key, 0.72 + seedRand() * 0.18, seedRand), demo: true, photoUrl: null };
}

/* ---------------- Saving ---------------- */
// What history keeps: the result without its pictures and videos, which are saved separately.
// The detector's boxes are fractions of the picture, so they still line up on the smaller saved copy.
export function toRecord(r: Result) {
  const { photoUrl: _photo, view, demo: _demo, slides: _slides, shown: _shown, ...rest } = r;
  return { ...rest, view: view ? { w: view.w, h: view.h, boxes: view.boxes } : null };
}

export function fromRecord(record: any, photo: string | null): Result {
  const { view, ...rest } = record;
  return { ...rest, photoUrl: photo, view: view && photo ? { ...view, src: photo } : null };
}

/* What is saved beside each photo or video: all its slide needs but the file itself. `kind` is what the
   file is, so a video that was skipped, which only keeps a still, is an image. `shown`: the result came from it. */
export type Track = {
  kind?: MediaKind; label: string; shown: boolean; wasVideo?: boolean; skipped?: string; top?: Slide["top"];
  view?: Omit<DetView, "src"> | null; video?: Slide["video"];
};
export type SavedMedia = { track: Track; uri: string; headers?: Record<string, string> };
export type MediaPart = { data?: string; file?: any; name: string; track: string; optional: boolean };

/* One photo is already saved as the result's own picture. */
export const hasMore = (r: Result) => !!r.slides && (r.slides.length > 1 || !!r.slides[0]?.video);

/* What to send for one slide. Null when there is nothing to keep: a skipped video without a still. */
export async function mediaPart(x: Slide, shown: boolean): Promise<MediaPart | null> {
  const video = !!x.video;
  // The detector's picture when there are outlines, because they are drawn for it.
  const src = video ? x.uri : x.view?.src ?? (x.kind === "image" ? x.uri : x.thumb);
  if (!src) return null;
  const track: Track = {
    kind: video ? "video" : "image", label: x.label, shown, wasVideo: x.kind === "video", skipped: x.skipped, top: x.top, video: x.video,
    view: !video && x.view ? { w: x.view.w, h: x.view.h, boxes: x.view.boxes } : null,
  };
  const mime = video ? x.mime || "video/mp4" : "image/jpeg";
  const name = !video ? "photo.jpg" : VIDEO_EXT.test(x.name ?? "") ? x.name! : `video.${/webm/.test(mime) ? "webm" : /quicktime/.test(mime) ? "mov" : "mp4"}`;
  return {
    name, optional: !!x.skipped,
    ...(!video && src.startsWith("data:") ? { data: src }
      : { file: Platform.OS === "web" ? await (await fetch(src)).blob() : { uri: src, name, type: mime } }),
    track: JSON.stringify(track, (_k, v) => (typeof v === "number" ? Math.round(v * 1e4) / 1e4 : v)),
  };
}

/* A saved result with everything that was added back in place. */
export function withMedia(r: Result, media: SavedMedia[], thumbs: (string | null)[]): Result {
  const slides = media.map(({ track: t, uri, headers }, i): Slide => ({
    kind: t.video || t.wasVideo ? "video" : "image", label: t.label, uri, headers, skipped: t.skipped, top: t.top, video: t.video,
    thumb: !t.video ? uri : t.shown ? r.photoUrl ?? thumbs[i] : thumbs[i],
    view: t.video ? (t.shown ? r.view : null) : t.view ? { ...t.view, src: uri } : null,
  }));
  return { ...r, slides, shown: Math.max(0, media.findIndex((v) => v.track.shown)) };
}

/* The picture to save: the one the result shows (with the detector's crop, so the boxes fit it). */
export async function savedPhotoPart(r: Result): Promise<{ data?: string; file?: any }> {
  const src = r.view?.src ?? r.photoUrl;
  if (!src) return {};
  if (src.startsWith("data:")) return { data: src };
  if (Platform.OS !== "web") return { file: { uri: src, name: "photo.jpg", type: "image/jpeg" } };
  return { file: await (await fetch(src)).blob() };
}

export const isCondition = (k: string | null | undefined): k is ConditionKey => !!k && k in CONDITIONS;
