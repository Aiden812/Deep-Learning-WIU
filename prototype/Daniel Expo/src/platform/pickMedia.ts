/* Photos and videos from the library, the camera, or (web) paste and drop. */
import * as ImagePicker from "expo-image-picker";
import { useFocusEffect } from "expo-router";
import { useCallback, useState } from "react";
import { Platform } from "react-native";
import { kindOf } from "../screening";
import type { NewMedia } from "../state/screenings";

const isWeb = Platform.OS === "web";
const OPTIONS: ImagePicker.ImagePickerOptions = {
  mediaTypes: ["images", "videos"],
  quality: 0.92, // JPEG out, so the server never gets HEIC
  preferredAssetRepresentationMode: ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Compatible,
};

/* Web: a copy held by the page. Android can rewrite or remove a camera photo after it is picked, and
   Chrome then refuses to upload it (ERR_UPLOAD_FILE_CHANGED). Very large videos stay on disk. */
const COPY_LIMIT = 100 * 1024 * 1024;
async function keepCopy(a: ImagePicker.ImagePickerAsset): Promise<ImagePicker.ImagePickerAsset> {
  const file = (a as any).file as File | undefined;
  if (!isWeb || !file || file.size > COPY_LIMIT) return a;
  let copy: File;
  try {
    copy = new File([await file.arrayBuffer()], file.name, { type: file.type });
  } catch {
    throw new Error("Your phone didn't let us open that file. Please add it again.");
  }
  URL.revokeObjectURL(a.uri);
  return { ...a, uri: URL.createObjectURL(copy), file: copy } as ImagePicker.ImagePickerAsset;
}

const fromAssets = async (assets: ImagePicker.ImagePickerAsset[]): Promise<NewMedia[]> => (await Promise.all(assets.map(keepCopy))).map((a, i) => {
  const file = (a as any).file as File | undefined;
  const video = a.type === "video" || a.type === "pairedVideo";
  const name = a.fileName || file?.name || `${video ? "video" : "photo"}-${Date.now()}-${i}.${video ? "mp4" : "jpg"}`;
  const mime = a.mimeType || file?.type || (video ? "video/mp4" : "image/jpeg");
  return { kind: video ? "video" : kindOf(mime, name) || "image", uri: a.uri, name, mime, file };
});

/* An empty list means the person closed the picker. */
export async function pickFromLibrary(): Promise<NewMedia[]> {
  if (Platform.OS === "ios") await ImagePicker.requestMediaLibraryPermissionsAsync().catch(() => null);
  const r = await ImagePicker.launchImageLibraryAsync({ ...OPTIONS, allowsMultipleSelection: true, selectionLimit: 0 });
  return r.canceled ? [] : fromAssets(r.assets);
}

export async function pickFromCamera(): Promise<NewMedia[]> {
  if (!isWeb) {
    const perm = await ImagePicker.requestCameraPermissionsAsync();
    if (!perm.granted) throw new Error("The camera is blocked. Allow it for SmileCheck in your phone's settings, or upload a photo instead.");
  }
  const r = await ImagePicker.launchCameraAsync(OPTIONS);
  return r.canceled ? [] : fromAssets(r.assets);
}

/* Web: paste anywhere on the page, or drop files onto it, while the page is open. */
export function usePasteAndDrop(onFiles: (items: NewMedia[]) => void, onNothing: () => void): boolean {
  const [over, setOver] = useState(false);
  useFocusEffect(useCallback(() => {
    if (!isWeb) return;
    const take = (files: File[]) => {
      const items = files.flatMap((f): NewMedia[] => {
        const kind = kindOf(f.type, f.name);
        return kind ? [{ kind, uri: URL.createObjectURL(f), name: f.name || "pasted.png", mime: f.type, file: f }] : [];
      });
      if (items.length) onFiles(items);
      else if (files.length) onNothing();
      return items.length > 0;
    };
    const paste = (e: ClipboardEvent) => { if (take([...(e.clipboardData?.files || [])])) e.preventDefault(); };
    const enter = (e: DragEvent) => { e.preventDefault(); setOver(true); };
    const leave = (e: DragEvent) => { if (!e.relatedTarget) setOver(false); };
    const drop = (e: DragEvent) => { e.preventDefault(); setOver(false); take([...(e.dataTransfer?.files || [])]); };
    document.addEventListener("paste", paste);
    document.addEventListener("dragover", enter);
    document.addEventListener("dragleave", leave);
    document.addEventListener("drop", drop);
    return () => {
      document.removeEventListener("paste", paste);
      document.removeEventListener("dragover", enter);
      document.removeEventListener("dragleave", leave);
      document.removeEventListener("drop", drop);
      setOver(false);
    };
  }, [onFiles, onNothing]));
  return over;
}
