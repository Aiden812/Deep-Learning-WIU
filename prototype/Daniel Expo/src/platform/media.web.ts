/* Web media helpers, using the browser's <video> and <canvas> like prototype/Daniel/js/app.js. */

const loadImage = (src: string) => new Promise<HTMLImageElement>((res, rej) => {
  const i = new Image();
  i.onload = () => res(i);
  i.onerror = rej;
  i.src = src;
});

/* A still at 0.1 s, as a JPEG data URL. Null if the browser can't decode the video. */
export function videoThumbnail(uri: string): Promise<string | null> {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    let done = false;
    const finish = (out: string | null) => {
      if (done) return;
      done = true;
      v.removeAttribute("src");
      v.load();
      resolve(out);
    };
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.onloadeddata = () => { v.currentTime = Math.min(0.1, (v.duration || 1) / 2); };
    v.onseeked = () => {
      try {
        const side = 320, s = Math.min(1, side / Math.max(v.videoWidth, v.videoHeight));
        const c = document.createElement("canvas");
        c.width = Math.max(1, Math.round(v.videoWidth * s));
        c.height = Math.max(1, Math.round(v.videoHeight * s));
        c.getContext("2d")!.drawImage(v, 0, 0, c.width, c.height);
        finish(c.toDataURL("image/jpeg", 0.8));
      } catch {
        finish(null);
      }
    };
    v.onerror = () => finish(null);
    setTimeout(() => finish(null), 8000);
    v.src = uri;
  });
}

/* The part of the picture inside any black bars or borders, which say nothing about the light. */
function insideBorder(lum: number[], S: number): number[][] {
  const rows = Array.from({ length: S }, (_, y) => lum.slice(y * S, (y + 1) * S));
  const lit = (line: number[]) => Math.max(...line) >= 24;
  const ys = rows.flatMap((r, y) => (lit(r) ? [y] : []));
  const xs = rows[0].flatMap((_, x) => (lit(rows.map((r) => r[x])) ? [x] : []));
  return ys.length ? rows.slice(ys[0], ys[ys.length - 1] + 1).map((r) => r.slice(xs[0], xs[xs.length - 1] + 1)) : rows;
}

/* Rejects photos the model should not guess on: too dark, washed out, flat or blurry.
   "Too dark" looks at the brightest tenth, not the average: a well-lit mouth can sit in a black
   surround, or be mostly shadow and decay. In a photo without enough light, nothing is bright.
   Returns a plain-language reason, or null when the photo is usable. */
export function photoQuality(d: Uint8ClampedArray, S: number): string | null {
  const all: number[] = [];
  for (let i = 0; i < d.length; i += 4) all.push(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
  const rows = insideBorder(all, S), lum = rows.flat();
  const bright = lum.slice().sort((a, b) => a - b)[Math.floor(lum.length * 0.9)];
  const mean = lum.reduce((a, b) => a + b, 0) / lum.length;
  const sd = Math.sqrt(lum.reduce((a, b) => a + (b - mean) ** 2, 0) / lum.length);
  let edges = 0;
  for (const r of rows) for (let x = 1; x < r.length; x++) edges += Math.abs(r[x] - r[x - 1]);
  edges /= Math.max(1, rows.length * (rows[0].length - 1));
  if (bright < 60) return "It's too dark. Try near a window or turn on a light.";
  if (mean > 238) return "It's too bright or washed out. Avoid pointing at a lamp.";
  if (sd < 14 || edges < 3) return "We can't see any teeth. Pull your lips back and get closer.";
  return null;
}

/* photoQuality() on a 32 px copy. Photos the browser can't decode (e.g. HEIC) go to the server as they are. */
export async function photoQualityIssue(uri: string): Promise<string | null> {
  try {
    const img = await loadImage(uri), S = 32;
    const c = document.createElement("canvas");
    c.width = c.height = S;
    const ctx = c.getContext("2d")!;
    ctx.drawImage(img, 0, 0, S, S);
    return photoQuality(ctx.getImageData(0, 0, S, S).data, S);
  } catch {
    return null;
  }
}
