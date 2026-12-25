/* Talks to the server (prototype/Daniel Expo/server.py): accounts, saved screenings, costs and
   questions as JSON, and POST /api/predict, which streams its progress as NDJSON. */
import Constants from "expo-constants";
import { Platform } from "react-native";

export const API_PORT = "8713";

/* Where the server is, in order:
   1. EXPO_PUBLIC_API_URL, if set when the app was bundled.
   2. Web: the exported build is only ever served by server.py, so it uses its own origin (whatever
      PROTO_PORT is). Under the Expo dev server (`npx expo start --web`, __DEV__), port 8713 on the
      same host.
   3. Expo Go: port 8713 on the computer running `npx expo start`. Its LAN address comes from the
      dev server's hostUri, so the phone reaches the model server on the same Wi-Fi.
   The Server page can change it at run time. */
export function defaultApiBase(): string {
  const env = process.env.EXPO_PUBLIC_API_URL;
  if (env) return env.replace(/\/+$/, "");
  if (Platform.OS === "web" && typeof window !== "undefined") {
    const { protocol, hostname, port } = window.location;
    if (!__DEV__ || port === API_PORT) return "";
    return `${protocol}//${hostname || "127.0.0.1"}:${API_PORT}`;
  }
  const hostUri = Constants.expoConfig?.hostUri ?? (Constants as any).expoGoConfig?.debuggerHost ?? "";
  const host = String(hostUri).replace(/^[a-z]+:\/\//i, "").split("/")[0].split(":")[0];
  return `http://${host || "127.0.0.1"}:${API_PORT}`;
}

/* Turns whatever the user typed ("192.168.1.5", "192.168.1.5:8713", "http://...") into a base URL.
   https addresses keep their standard port. */
export function normaliseBase(input: string): string {
  let s = input.trim().replace(/\/+$/, "");
  if (!s) return defaultApiBase();
  if (!/^https?:\/\//i.test(s)) s = `http://${s}`;
  if (/^http:/i.test(s) && !/:\d+$/.test(s.replace(/^http:\/\//i, ""))) s = `${s}:${API_PORT}`;
  return s;
}

/* What to show for a base URL: "" means "this page's own server". */
export function describeBase(base: string): string {
  if (base) return base;
  return Platform.OS === "web" && typeof window !== "undefined" ? window.location.origin : "this server";
}

/* ---------------- The connection every call uses ---------------- */
// Kept outside React because uploads and polling run outside components. The providers in
// state/server.tsx and state/auth.tsx set these.
let base = "";
let token: string | null = null;
let onExpired: () => void = () => {};
export const setBase = (b: string) => { base = b; };
export const setToken = (t: string | null) => { token = t; };
export const setOnExpired = (f: () => void) => { onExpired = f; };
export const authHeaders = (): Record<string, string> => (token ? { Authorization: `Bearer ${token}` } : {});
export const serverUrl = (path: string) => `${base || (Platform.OS === "web" ? window.location.origin : "")}${path}`;

export class ApiError extends Error {
  constructor(message: string, public status: number) { super(message); }
}
export const errorText = (e: unknown) => (e instanceof Error ? e.message : "Something went wrong. Please try again.");
const unreachable = () => new ApiError("Can't reach the server. Check your connection, then try again.", 0);

function failed(status: number, body: any, sentToken: string | null): ApiError {
  // Only a rejected session signs the user out, not a wrong password on the sign-in form, and not a
  // late reply to a session that has already been replaced.
  if (status === 401 && sentToken && sentToken === token) onExpired();
  return new ApiError(typeof body?.detail === "string" ? body.detail : `The server couldn't do that (error ${status}).`, status);
}

async function send(path: string, init: RequestInit = {}, timeoutMs = 30000): Promise<Response> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  const sent = token;
  let r: Response;
  try {
    r = await fetch(`${base}${path}`, { ...init, headers: { ...authHeaders(), ...init.headers }, signal: ctrl.signal });
  } catch {
    throw unreachable();
  } finally {
    clearTimeout(timer);
  }
  if (!r.ok) throw failed(r.status, await r.json().catch(() => null), sent);
  return r;
}

export async function api<T = any>(method: "GET" | "POST" | "PATCH" | "DELETE", path: string, body?: object | FormData, timeoutMs?: number): Promise<T> {
  const form = typeof FormData !== "undefined" && body instanceof FormData;
  const r = await send(path, {
    method,
    ...(form ? { body: body as FormData } : body ? { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } } : {}),
  }, timeoutMs ?? (path === "/api/ask" ? 105000 : undefined));
  try { return await r.json(); } catch { throw new ApiError("The server sent an answer we couldn't read.", r.status); }
}

const pathOf = (id: string, rest: string) => `/api/history/${encodeURIComponent(id)}/${rest}`;

/* A saved picture as a data: URL. Images can't carry the sign-in token on the web, so it is fetched. */
async function picture(path: string): Promise<string> {
  const blob = await (await send(path)).blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("The photo couldn't be read."));
    reader.readAsDataURL(blob);
  });
}
export const fetchPhoto = (id: string, thumb: boolean) => picture(pathOf(id, `photo${thumb ? "?thumb=1" : ""}`));

/* One of the photos or videos kept with a result. On the web a <video> can't carry the token either, so
   it is fetched whole, which also makes scrubbing instant. Phones stream it. */
export async function savedMedia(id: string, n: number, video: boolean): Promise<{ uri: string; headers?: Record<string, string> }> {
  const path = pathOf(id, `media/${n}`);
  if (!video) return { uri: await picture(path) };
  if (Platform.OS !== "web") return { uri: serverUrl(path), headers: authHeaders() };
  return { uri: URL.createObjectURL(await (await send(path)).blob()) };
}

export async function checkHealth(timeoutMs = 4000): Promise<boolean> {
  try { return (await send("/api/health", {}, timeoutMs)).ok; } catch { return false; }
}

/* /api/predict answers with NDJSON: a start line, one progress line per photo or frame, then the
   result. React Native's fetch can't read a body as a stream, so this uses XMLHttpRequest, whose
   responseText grows with each progress event on both native and web. */
export function streamPredict(
  form: FormData,
  onProgress?: (done: number, total: number | null) => void,
  signal?: AbortSignal,
): Promise<any> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const sent = token;
    let seen = 0, buf = "", result: any = null, error: Error | null = null;

    const pump = () => {
      if (xhr.status && xhr.status >= 400) return;
      const text = xhr.responseText || "";
      buf += text.slice(seen);
      seen = text.length;
      let i: number;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        let msg: any;
        try { msg = JSON.parse(line); } catch { continue; }
        if (msg.type === "start" || msg.type === "progress") onProgress?.(msg.done || 0, msg.total ?? null);
        else if (msg.type === "result") result = msg;
        else if (msg.type === "error") error = new Error(msg.detail);
      }
    };

    xhr.open("POST", `${base}/api/predict`);
    Object.entries(authHeaders()).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.onprogress = pump;
    xhr.onreadystatechange = () => { if (xhr.readyState === 3) pump(); };
    xhr.onload = () => {
      if (xhr.status >= 400) {
        let body: any = null;
        try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
        return reject(failed(xhr.status, body, sent));
      }
      pump();
      if (buf.trim()) { buf += "\n"; pump(); }
      if (error) return reject(error);
      if (!result) return reject(new Error("The server closed the connection without a result."));
      resolve(result);
    };
    // The browser doesn't say why an upload failed, so see whether the server still answers.
    xhr.onerror = () => {
      checkHealth().then((ok) => reject(ok ? new Error("The upload was interrupted. Try again, or go back and add the photo again.") : unreachable()));
    };
    xhr.ontimeout = () => reject(new Error("The server took too long to answer."));
    xhr.onabort = () => reject(new Error("Cancelled."));
    if (signal?.aborted) return reject(new Error("Cancelled."));
    signal?.addEventListener("abort", () => xhr.abort());
    xhr.send(form);
  });
}
