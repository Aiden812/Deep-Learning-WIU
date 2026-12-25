/* The screening in progress (photos, running it) and the saved ones. Mounted only while
   someone is signed in, so signing out clears all of it. */
import { createContext, use, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, ApiError, errorText, fetchPhoto, savedMedia } from "../api";
import { isWeb } from "../components/ui";
import type { ConditionKey } from "../data";
import { videoThumbnail } from "../platform/media";
import { startRecon, type BuildMethod, type VideoMedia } from "../recon";
import {
  demoResult, fromRecord, hasMore, isCondition, labelled, mediaPart, predict, savedPhotoPart, toRecord, withMedia,
  type Labelled, type MediaItem, type Result, type SavedMedia, type Track, type Unclear,
} from "../screening";
import { useAuth } from "./auth";
import { useServer, type Meta } from "./server";
import { load, store } from "./storage";

export type Saved = { id: string; created_at: number; condition: ConditionKey; has_photo: boolean; media?: number[]; models?: { job: string; name: string }[]; record: any };
export type NewMedia = Omit<MediaItem, "id" | "thumb">;
/* A result made in this visit. `savedId` is empty until the server has stored it, which it only
   does if the user saves their results or asks for this one to be saved. */
type Fresh = { result: Result; clientId: string; savedId: string | null; error: string | null; sending?: Sending };
/* Its photos and videos are sent after the result itself, which can take a while. Empty once done, or if
   there are none. */
type Sending = "sending" | "failed" | null;

/* The 3D view of one checked video. `job` is empty until the server has the video. `video` is only
   there in the visit it was added, for trying again. */
export type VideoModel = { key: string; name: string; job: string | null; error: string | null; video?: VideoMedia };

type Screenings = {
  media: Labelled[];
  addMedia: (items: NewMedia[]) => Promise<void>;
  removeMedia: (id: number) => void;
  startOver: () => void;
  unclear: Unclear | null;
  /* Runs the screening, and saves it if the user keeps a history. Gives the result page's id, or null if nothing could be checked. */
  run: (onProgress: (done: number, total: number | null) => void, signal: AbortSignal) => Promise<string | null>;
  fresh: Record<string, Fresh>;
  /* Saves one result because the user asked to. */
  saveOne: (id: string) => Promise<void>;
  /* Sends the photos and videos of a saved result again, after that failed. */
  saveMedia: (id: string) => void;
  /* The 3D views of a result page, being built or finished: from this visit, or saved with the result. */
  modelsOf: (id: string) => VideoModel[];
  rebuild: (key: string) => void;
  /* Starts the 3D views of a result from this visit that has none. */
  build: (id: string, videos: VideoMedia[]) => void;
  /* The same for a saved result, from the videos the server kept with it. */
  buildSaved: (id: string) => Promise<void>;
  /* How new 3D views are built. Remembered on this device. */
  method: BuildMethod;
  setMethod: (m: BuildMethod) => void;

  saved: Saved[] | null;
  error: string | null;
  reload: () => Promise<void>;
  remove: (id: string) => Promise<void>;
  removeAll: () => Promise<void>;
  photo: (id: string, thumb: boolean) => Promise<string>;
  mediaOf: (item: Saved) => Promise<SavedMedia[]>;
};
const Ctx = createContext<Screenings | null>(null);
export const useScreenings = () => use(Ctx)!;

const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
const MODELS_KEY = "smilecheck.models";
const METHOD_KEY = "smilecheck.3d-method";
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const revoke = (m: { uri: string }) => { if (isWeb && m.uri.startsWith("blob:")) URL.revokeObjectURL(m.uri); };

export function ScreeningsProvider({ children }: { children: ReactNode }) {
  const { user, refresh } = useAuth();
  const { base } = useServer();
  const keep = !!user?.consent?.history;

  /* ---------------- The one in progress ---------------- */
  const [items, setItems] = useState<MediaItem[]>([]);
  const [unclear, setUnclear] = useState<Unclear | null>(null);
  const [fresh, setFresh] = useState<Record<string, Fresh>>({});
  const nextId = useRef(1);
  const media = useMemo(() => labelled(items), [items]);

  // Object URLs still in use by a result page are kept until sign-out.
  const urls = useRef<{ uri: string }[]>([]);
  useEffect(() => () => urls.current.forEach(revoke), []);

  const addMedia = useCallback(async (add: NewMedia[]) => {
    urls.current.push(...add);
    const withThumbs = await Promise.all(add.map(async (m) => ({
      ...m, id: nextId.current++, thumb: m.kind === "image" ? m.uri : await videoThumbnail(m.uri).catch(() => null),
    })));
    setItems((cur) => [...cur, ...withThumbs]);
  }, []);
  const removeMedia = useCallback((id: number) => setItems((cur) => {
    cur.filter((m) => m.id === id).forEach(revoke);
    return cur.filter((m) => m.id !== id);
  }), []);
  const startOver = useCallback(() => {
    setItems([]);
    setUnclear(null);
  }, []);

  /* ---------------- 3D views ---------------- */
  // Built from every checked video without asking. The server carries on if the page is left. Once both
  // the result and its video are there, the server is told they belong together, and keeps them so.
  const [models, setModels] = useState<Record<string, VideoModel[]>>({});
  const [modelsRead, setModelsRead] = useState(false);
  const [method, setMethodState] = useState<BuildMethod>("fast");
  const chosen = useRef<BuildMethod>("fast"); // for a build that starts later in the same step
  const setMethod = useCallback((m: BuildMethod) => {
    chosen.current = m;
    setMethodState(m);
    store(METHOD_KEY, m);
  }, []);
  useEffect(() => { load(METHOD_KEY).then((m) => { if (m === "fast" || m === "detailed") { chosen.current = m; setMethodState(m); } }); }, []);
  const modelsKey = `${MODELS_KEY}.${(user?.email ?? "").toLowerCase().replace(/[^a-z0-9._-]/g, "_")}`;
  useEffect(() => {
    let live = true;
    // Older versions remembered them on the device only.
    load(modelsKey).then((text) => {
      if (!live) return;
      try {
        const old: Record<string, [string, string][]> = JSON.parse(text ?? "{}");
        const read = Object.entries(old).map(([id, list]) => [id, list.map(([job, name]) => ({ key: job, name, job, error: null }))]);
        setModels((cur) => ({ ...Object.fromEntries(read), ...cur }));
      } catch { /* unreadable: start again */ }
      setModelsRead(true);
    });
    return () => { live = false; };
  }, [modelsKey]);

  const uploads = useRef(new Map<string, AbortController>());
  useEffect(() => () => uploads.current.forEach((c) => c.abort()), []); // signing out
  const upload = useCallback(async (key: string, video: VideoMedia) => {
    const change = (x: Partial<VideoModel>) => setModels((cur) => Object.fromEntries(
      Object.entries(cur).map(([id, list]) => [id, list.map((m) => (m.key === key ? { ...m, ...x } : m))])));
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 600000);
    uploads.current.set(key, ctrl);
    change({ job: null, error: null });
    try {
      change({ job: await startRecon(base, video, null, chosen.current, ctrl.signal) });
    } catch (e) {
      change({ error: ctrl.signal.aborted ? "Sending the video took too long. Check your connection, then try again." : errorText(e) });
    } finally {
      clearTimeout(timer);
      uploads.current.delete(key);
    }
  }, [base]);
  const build = useCallback((id: string, videos: VideoMedia[]) => {
    if (!videos.length) return;
    const list = videos.map((video) => ({ key: newId(), name: video.name, job: null, error: null, video }));
    setModels((cur) => ({ ...cur, [id]: list }));
    list.forEach((m) => upload(m.key, m.video));
  }, [upload]);
  const rebuild = useCallback((key: string) => {
    const m = Object.values(models).flat().find((x) => x.key === key);
    if (m?.video) upload(key, m.video);
  }, [models, upload]);

  /* ---------------- Saved ones ---------------- */
  const [saved, setSaved] = useState<Saved[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const reload = useCallback(async () => {
    try {
      const r = await api<{ screenings: Saved[] }>("GET", "/api/history");
      setSaved(r.screenings);
      setError(null);
    } catch (e) {
      setError(errorText(e));
    }
  }, []);
  useEffect(() => { reload(); }, [reload]);

  const links = useRef(new Map<string, "sending" | "refused">());
  const [linkTries, setLinkTries] = useState(0);
  useEffect(() => {
    if (!saved || !modelsRead) return;
    let waiting = false;
    for (const [id, list] of Object.entries(models)) {
      const row = saved.find((x) => x.id === id);
      for (const { job, name } of row ? list : []) {
        if (!job || row!.models?.some((x) => x.job === job) || links.current.get(job) === "refused") continue;
        waiting = true;
        if (links.current.has(job)) continue;
        links.current.set(job, "sending");
        api<Saved>("POST", `/api/history/${encodeURIComponent(id)}/models`, { job_id: job, name: name.slice(0, 80) }).then((r) => {
          links.current.delete(job);
          setSaved((cur) => cur?.map((x) => (x.id === id ? r : x)) ?? null);
        }, (e) => {
          // Gone, or not ours. Anything else, such as no connection or 3D views being off, may pass.
          const refused = e instanceof ApiError && [400, 404, 409, 422].includes(e.status);
          if (refused) links.current.set(job, "refused");
          setTimeout(() => { if (!refused) links.current.delete(job); setLinkTries((n) => n + 1); }, refused ? 0 : 15000);
        });
      }
    }
    if (!waiting) store(modelsKey, null); // the server has them all now
  }, [models, saved, modelsRead, modelsKey, linkTries]);

  const modelsOf = useCallback((id: string) => {
    const mine = models[id] ?? [];
    const kept = saved?.find((x) => x.id === id)?.models ?? [];
    return [...mine, ...kept.filter((k) => !mine.some((m) => m.job === k.job)).map((k) => ({ key: k.job, name: k.name, job: k.job, error: null }))];
  }, [models, saved]);
  const buildSaved = useCallback(async (id: string) => {
    const row = await api<Saved>("POST", `/api/history/${encodeURIComponent(id)}/models/build?method=${chosen.current}`, undefined, 120000);
    setSaved((cur) => cur?.map((x) => (x.id === id ? row : x)) ?? null);
  }, []);

  const photos = useRef(new Map<string, Promise<string>>());
  const photo = useCallback((id: string, thumb: boolean) => {
    const key = `${id}${thumb ? ":thumb" : ""}`;
    let p = photos.current.get(key);
    if (!p) {
      p = fetchPhoto(id, thumb);
      photos.current.set(key, p);
      p.catch(() => photos.current.delete(key)); // try again next time
    }
    return p;
  }, []);

  const kept = useRef(new Map<string, Promise<SavedMedia[]>>());
  const mediaOf = useCallback((item: Saved) => {
    let p = kept.current.get(item.id);
    if (!p) {
      p = Promise.all((item.media ?? []).map(async (n) => {
        const track = await api<Track>("GET", `/api/history/${encodeURIComponent(item.id)}/media/${n}/track`);
        const file = await savedMedia(item.id, n, !!track.video);
        urls.current.push(file);
        return { track, ...file };
      }));
      kept.current.set(item.id, p);
      p.catch(() => kept.current.delete(item.id)); // try again next time
    }
    return p;
  }, []);

  const sendMedia = useCallback(async (result: Result, clientId: string, savedId: string) => {
    const mark = (state: Sending) => setFresh((cur) => Object.fromEntries(
      Object.entries(cur).map(([id, f]) => [id, f.clientId === clientId ? { ...f, sending: state } : f])));
    mark("sending");
    try {
      let row: Saved | null = null;
      for (const [n, slide] of (result.slides ?? []).entries()) {
        const part = await mediaPart(slide, n === result.shown);
        if (!part) continue;
        const form = new FormData();
        form.append("track", part.track);
        if (part.data) form.append("data", part.data);
        else if (isWeb) form.append("file", part.file, part.name);
        else form.append("file", part.file);
        try {
          row = await api<Saved>("POST", `/api/history/${encodeURIComponent(savedId)}/media/${n}`, form, 600000);
        } catch (e) {
          // Skipped because it couldn't be opened, so it can't be kept either.
          if (!(part.optional && e instanceof ApiError && e.status === 400)) throw e;
        }
      }
      if (row) setSaved((cur) => cur?.map((x) => (x.id === savedId ? row! : x)) ?? null);
      mark(null);
    } catch {
      mark("failed");
    }
  }, []);

  // Gives the id its page lives at: the saved one, so a refresh finds it again, else a temporary one.
  const save = useCallback(async (tempId: string, result: Result, clientId: string, once = false) => {
    let savedId: string | null = null, failure: string | null = null;
    try {
      const form = new FormData();
      form.append("record", JSON.stringify(toRecord(result)));
      form.append("client_id", clientId);
      if (once) form.append("save_once", "yes");
      const part = await savedPhotoPart(result);
      if (part.data) form.append("photo_data", part.data);
      else if (part.file) {
        if (isWeb) form.append("photo", part.file, "photo.jpg");
        else form.append("photo", part.file);
      }
      const row = await api<Saved>("POST", "/api/history", form);
      savedId = row.id;
      setSaved((cur) => [row, ...(cur ?? []).filter((x) => x.id !== row.id)]);
    } catch (e) {
      failure = errorText(e);
    }
    const entry = { result, clientId, savedId, error: failure };
    setFresh((cur) => ({ ...cur, [tempId]: entry, ...(savedId ? { [savedId]: entry } : {}) }));
    if (savedId && hasMore(result)) sendMedia(result, clientId, savedId); // the page opens meanwhile
    return savedId ?? tempId;
  }, [sendMedia]);

  const run = useCallback(async (onProgress: (done: number, total: number | null) => void, signal: AbortSignal) => {
    setUnclear(null);
    const [res] = await Promise.all([predict(media, onProgress, signal), wait(1200)]);
    if (signal.aborted) throw new Error("Cancelled.");
    if ("unclear" in res) {
      setUnclear(res);
      // It may have failed because consent was withdrawn on another device.
      if (res.retry) refresh().catch(() => {});
      return null;
    }
    const clientId = newId();
    const tempId = `new-${clientId}`;
    let id = tempId;
    if (keep) id = await save(tempId, res, clientId);
    else setFresh((cur) => ({ ...cur, [tempId]: { result: res, clientId, savedId: null, error: null } }));
    const videos = media.filter((m) => m.kind === "video").map((v) => ({ uri: v.uri, name: v.name, mime: v.mime, file: v.file }));
    // Asked now, not when the app opened: the server may have been restarted with 3D views on since.
    // An unanswered question counts as yes, so a failure shows on the result instead of nothing.
    // Not if the check was cancelled while it was being saved.
    if (videos.length && (await api<Meta>("GET", "/api/meta").catch(() => null))?.recon !== false && !signal.aborted) build(id, videos);
    return id;
  }, [media, save, keep, refresh, build]);

  const saveOne = useCallback(async (id: string) => {
    const f = fresh[id];
    if (!f || f.savedId) return;
    const savedId = await save(id, f.result, f.clientId, true);
    if (savedId !== id) setModels((cur) => (cur[id] ? { ...cur, [savedId]: cur[id] } : cur));
  }, [fresh, save]);

  const saveMedia = useCallback((id: string) => {
    const f = fresh[id];
    if (f?.savedId) sendMedia(f.result, f.clientId, f.savedId);
  }, [fresh, sendMedia]);

  const remove = useCallback(async (id: string) => {
    models[id]?.forEach((m) => uploads.current.get(m.key)?.abort());
    await api("DELETE", `/api/history/${encodeURIComponent(id)}`);
    photos.current.delete(id);
    photos.current.delete(`${id}:thumb`);
    kept.current.delete(id);
    setSaved((cur) => cur?.filter((x) => x.id !== id) ?? null);
    setFresh((cur) => Object.fromEntries(Object.entries(cur).filter(([, f]) => f.savedId !== id)));
    setModels(({ [id]: _, ...rest }) => rest);
  }, [models]);
  const removeAll = useCallback(async () => {
    uploads.current.forEach((c) => c.abort());
    await api("DELETE", "/api/history");
    photos.current.clear();
    kept.current.clear();
    setSaved([]);
    setFresh({});
    setModels({});
  }, []);

  const value = useMemo<Screenings>(() => ({
    media, addMedia, removeMedia, startOver, unclear, run, fresh, saveOne, saveMedia, modelsOf, rebuild, build, buildSaved, method, setMethod,
    saved, error, reload, remove, removeAll, photo, mediaOf,
  }), [media, addMedia, removeMedia, startOver, unclear, run, fresh, saveOne, saveMedia, modelsOf, rebuild, build, buildSaved, method, setMethod, saved, error, reload, remove, removeAll, photo, mediaOf]);
  return <Ctx value={value}>{children}</Ctx>;
}

/* ---------------- One result page ---------------- */
export type ResultState = {
  result: Result | null;
  error: string | null;
  /* Straight from the guided flow, so the page shows all seven steps. */
  guided: boolean;
  savedId: string | null;
  savedAt: number | null;
  saveError: string | null;
  sending?: Sending;
};

/* A saved result with all its photos and videos, which are only fetched where they can be looked through. */
export function useSavedMedia(id: string, result: Result): { result: Result; state: "loading" | "failed" | null; retry: () => void } {
  const { saved, mediaOf } = useScreenings();
  const [got, setGot] = useState<{ id: string; list: SavedMedia[]; thumbs: (string | null)[] } | null>(null);
  const [failed, setFailed] = useState(false);
  const [tries, setTries] = useState(0);
  const item = result.slides || result.demo ? undefined : saved?.find((x) => x.id === id);
  const has = !!item?.media?.length;
  useEffect(() => {
    if (!item || !has) return;
    let live = true;
    setFailed(false);
    mediaOf(item).then(async (list) => {
      const thumbs = await Promise.all(list.map((v) => (isWeb && v.track.video && !v.track.shown ? videoThumbnail(v.uri) : null)));
      if (live) setGot({ id, list, thumbs });
    }).catch(() => live && setFailed(true));
    return () => { live = false; };
  }, [id, has, mediaOf, tries]);
  const full = useMemo(() => (has && got?.id === id ? withMedia(result, got.list, got.thumbs) : result), [result, got, id, has]);
  return { result: full, state: !has || got?.id === id ? null : failed ? "failed" : "loading", retry: () => setTries((n) => n + 1) };
}

/* What /result/<id> shows: "sample-<condition>", a result from this visit, or a saved one. */
export function useResult(id: string): ResultState {
  const { fresh, saved, photo, error } = useScreenings();
  const [picture, setPicture] = useState<{ id: string; uri: string | null } | null>(null);
  const [row, setRow] = useState<Saved | null>(null);
  const [failure, setFailure] = useState<string | null>(null);

  const sampleKey = id.startsWith("sample-") ? id.slice(7) : null;
  const sample = useMemo(() => (isCondition(sampleKey) ? demoResult(sampleKey) : null), [sampleKey]);
  const mine = fresh[id];
  const stored = !sampleKey && !mine ? saved?.find((s) => s.id === id) ?? null : null;

  useEffect(() => {
    if (sampleKey || mine || !saved) return;
    if (stored) setRow(stored);
    else { setRow(null); setFailure("That screening isn't in your history. It may have been deleted."); }
  }, [stored, saved, sampleKey, mine]);

  const hasPhoto = !!stored?.has_photo;
  useEffect(() => {
    if (!stored) return;
    let live = true;
    if (!hasPhoto) { setPicture({ id, uri: null }); return; }
    photo(id, false).then((uri) => live && setPicture({ id, uri }), () => live && setPicture({ id, uri: null }));
    return () => { live = false; };
  }, [id, !!stored, hasPhoto, photo]);

  const past = useMemo(() => (row && row.id === id && picture?.id === id ? fromRecord(row.record, picture.uri) : null), [row, picture, id]);

  if (sampleKey) return { result: sample, error: sample ? null : "There is no sample with that name.", guided: true, savedId: null, savedAt: null, saveError: null };
  if (mine) {
    const at = saved?.find((s) => s.id === mine.savedId)?.created_at ?? null;
    return { result: mine.result, error: null, guided: true, savedId: mine.savedId, savedAt: at, saveError: mine.error, sending: mine.sending };
  }
  return {
    result: stored ? past : null, error: stored ? null : saved ? failure : error,
    guided: false, savedId: stored ? id : null, savedAt: stored?.created_at ?? null, saveError: null,
  };
}
