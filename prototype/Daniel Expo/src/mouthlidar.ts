/* Bridge to the optional mouth-lidar iOS module (modules/mouth-lidar). In Expo Go, on
   Android and on web the module does not exist and every call degrades to null/false, so
   the plain-video recon path takes over. */
import { Platform } from "react-native";

type NativeModule = {
  capabilityAsync: () => Promise<{ ar: boolean; lidar: boolean }>;
  recordAsync: (o: { maxSeconds?: number; maxFrames?: number; minInterval?: number }) =>
    Promise<{ path: string; frames: number; seconds?: number; has_depth?: boolean; lidar?: boolean }>;
  stopAsync: () => Promise<{ frames: number }>;
  addListener: (event: "progress", cb: (e: { frames: number; seconds: number }) => void) => { remove: () => void };
};

let mod: NativeModule | null = null;
if (Platform.OS === "ios" || Platform.OS === "android") {
  try {
    // requireOptionalNativeModule returns null in Expo Go instead of throwing.
    mod = require("expo-modules-core").requireOptionalNativeModule("MouthLidar");
  } catch {
    mod = null;
  }
}

export const hasMouthLidar = mod != null;

export async function lidarCapability(): Promise<{ ar: boolean; lidar: boolean }> {
  if (!mod) return { ar: false, lidar: false };
  try { return await mod.capabilityAsync(); } catch { return { ar: false, lidar: false }; }
}

export async function recordMouth(opts: { maxSeconds?: number; maxFrames?: number } = {}) {
  if (!mod) return null;
  return mod.recordAsync(opts);
}

export async function stopRecording() {
  if (!mod) return null;
  return mod.stopAsync();
}

export function onRecordProgress(cb: (frames: number, secs: number) => void): () => void {
  if (!mod) return () => {};
  const sub = mod.addListener("progress", (e) => cb(e.frames || 0, e.seconds || 0));
  return () => sub.remove();
}
