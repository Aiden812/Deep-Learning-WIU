/**
 * captureGuidance.ts — pure guided-video-capture helpers for the SmileCheck
 * prototype. No DOM, no React Native, no npm deps: safe to import from
 * Expo (Android/web) and to unit-test under plain Node.
 *
 * Honesty constraints (do not weaken without editing the tests):
 * - The capture flow is a MANUALLY CONFIRMED angle checklist with observed
 *   video quality per take. It never claims measured 3D coverage and never
 *   infers surfaces that were not filmed.
 * - "motion" here is a frame-difference proxy computed from downsampled
 *   webcam pixels. It is NOT physical camera speed and NOT pose tracking.
 *   guidanceForMotion() uses a native gyroscope rate when one exists, and an
 *   explicit `null` when the device has no motion sensor — we never
 *   fabricate a reading.
 */

/** One confirmed checklist view. Shallow arcs only; no medical/unsafe claims. */
export interface CaptureView {
  id: string;
  label: string;
  instruction: string;
}

export const CAPTURE_VIEWS: readonly CaptureView[] = Object.freeze([
  Object.freeze({
    id: 'front',
    label: 'Front',
    instruction:
      'Keep the teeth large and sharp in the guide, at a comfortable distance where the camera can focus. Film straight on while the mouth stays still.',
  }),
  Object.freeze({
    id: 'left',
    label: 'Left side',
    instruction:
      'Keep the teeth still, then move the phone in a slow, shallow arc toward the left corner and back to the centre.',
  }),
  Object.freeze({
    id: 'right',
    label: 'Right side',
    instruction:
      'Keep the teeth still, then move the phone in a slow, shallow arc toward the right corner and back to the centre.',
  }),
  Object.freeze({
    id: 'upper',
    label: 'Upper teeth',
    instruction:
      'Gently tip the phone so the upper teeth are seen from slightly below, tracing one shallow arc — no pressing or forcing.',
  }),
  Object.freeze({
    id: 'lower',
    label: 'Lower teeth',
    instruction:
      'Gently tip the phone so the lower teeth are seen from slightly above, tracing one shallow arc — no pressing or forcing.',
  }),
]);

/** Capture duration limits, in seconds. */
export const MAX_CAPTURE_SECONDS = 45;
export const MIN_CAPTURE_SECONDS = 8;

export type FrameIssue = 'dark' | 'bright' | 'blur' | 'motion' | null;

export interface FrameQuality {
  /** Mean luma of the analysed region, 0 (black) .. 1 (white). */
  brightness: number;
  /** Normalised edge energy of the region, ~0 (featureless/soft) .. ~1 (crisp). */
  sharpness: number;
  /** Mean absolute luma change vs the previous frame, 0 .. 1. 0 when no previous frame. */
  motion: number;
  /** The single most important issue to show, or null when the frame looks usable. */
  issue: FrameIssue;
  /** Short on-screen guidance. Never claims 3D coverage, tracking, or physical speed. */
  message: string;
}

/** Tuning knobs for on-device lighting/motion heuristics. */
export const THRESHOLDS: Readonly<{
  DARK_BELOW: number;
  BRIGHT_ABOVE: number;
  BLUR_BELOW: number;
  MOTION_ABOVE: number;
  GYRO_DEG_PER_SEC_MAX: number;
}> = Object.freeze({
  /** Mean luma below this (0..1) → 'dark'. */
  DARK_BELOW: 0.18,
  /** Mean luma above this (0..1) → 'bright'. */
  BRIGHT_ABOVE: 0.85,
  /** Normalised edge energy below this → 'blur'. */
  BLUR_BELOW: 0.045,
  /** Mean absolute inter-frame luma change above this → 'motion'. */
  MOTION_ABOVE: 0.1,
  /** |gyro rate| above this (deg/s) → 'motion'. */
  GYRO_DEG_PER_SEC_MAX: 35,
});

const SAMPLE_WIDTH = 160;
const SAMPLE_HEIGHT = 120;
/** Fraction of each side kept when centre-cropping before analysis. */
const CENTER_CROP_FRACTION = 0.75;

const MESSAGES: Readonly<Record<'dark' | 'bright' | 'blur' | 'motion' | 'ok' | 'unusable' | 'noSensor' | 'steady', string>> =
  Object.freeze({
    dark: 'Too dark — add light or move closer to the subject.',
    bright: 'Too bright — avoid direct glare on the subject.',
    blur: 'Hold steady — the image is blurry.',
    motion: 'Move more slowly or keep the subject still.',
    ok: 'Looks clear — keep this view steady.',
    unusable: 'No usable frame yet — check the camera preview.',
    noSensor:
      'No motion sensor available — no steadiness reading. Move slowly by feel and follow the view guide.',
    steady: 'Steady enough — keep following the view guide at this pace.',
  });

type PixelBuffer = ArrayLike<number> | null | undefined;

function isPositiveInt(n: number): boolean {
  return typeof n === 'number' && Number.isInteger(n) && n > 0;
}

function usable(buf: PixelBuffer, width: number, height: number): buf is ArrayLike<number> {
  return (
    buf != null &&
    isPositiveInt(width) &&
    isPositiveInt(height) &&
    typeof (buf as { length?: unknown }).length === 'number' &&
    (buf as ArrayLike<number>).length >= width * height * 4
  );
}

function degradedResult(): FrameQuality {
  return { brightness: 0, sharpness: 0, motion: 0, issue: null, message: MESSAGES.unusable };
}

interface LumaGrid {
  luma: Float64Array;
  cols: number;
  rows: number;
}

/** Centre-crops, then samples the frame down to at most 160x120 luma points. */
function sampleLuma(buf: ArrayLike<number>, width: number, height: number): LumaGrid {
  const cropW = Math.max(1, Math.floor(width * CENTER_CROP_FRACTION));
  const cropH = Math.max(1, Math.floor(height * CENTER_CROP_FRACTION));
  const x0 = Math.floor((width - cropW) / 2);
  const y0 = Math.floor((height - cropH) / 2);
  const cols = Math.max(1, Math.min(SAMPLE_WIDTH, cropW));
  const rows = Math.max(1, Math.min(SAMPLE_HEIGHT, cropH));
  const luma = new Float64Array(cols * rows);
  for (let r = 0; r < rows; r += 1) {
    const y = y0 + Math.floor((r * cropH) / rows);
    const rowBase = y * width;
    const outBase = r * cols;
    for (let c = 0; c < cols; c += 1) {
      const x = x0 + Math.floor((c * cropW) / cols);
      const i = (rowBase + x) * 4;
      // `| 0` keeps exotic ArrayLike input (NaN, non-integers) finite.
      const red = buf[i] | 0;
      const green = buf[i + 1] | 0;
      const blue = buf[i + 2] | 0;
      luma[outBase + c] = 0.299 * red + 0.587 * green + 0.114 * blue;
    }
  }
  return { luma, cols, rows };
}

/** Mean luma, 0..1. */
function meanLuma(grid: LumaGrid): number {
  const { luma, cols, rows } = grid;
  let sum = 0;
  for (let i = 0; i < cols * rows; i += 1) sum += luma[i];
  return sum / (cols * rows) / 255;
}

/** Mean local gradient magnitude, normalised so a 0/255 checkerboard ≈ 1. */
function edgeEnergy(grid: LumaGrid): number {
  const { luma, cols, rows } = grid;
  if (cols < 3 || rows < 3) return 0;
  let sum = 0;
  for (let r = 1; r < rows - 1; r += 1) {
    const base = r * cols;
    for (let c = 1; c < cols - 1; c += 1) {
      const i = base + c;
      const dx = Math.abs(luma[i - 1] - luma[i + 1]) / 2;
      const dy = Math.abs(luma[i - cols] - luma[i + cols]) / 2;
      sum += Math.sqrt(dx * dx + dy * dy);
    }
  }
  return sum / ((cols - 2) * (rows - 2)) / 255;
}

/** Mean absolute luma change between two equally-sized grids, 0..1. */
function frameDifference(a: LumaGrid, b: LumaGrid): number {
  const n = a.cols * a.rows;
  let sum = 0;
  for (let i = 0; i < n; i += 1) sum += Math.abs(a.luma[i] - b.luma[i]);
  return sum / n / 255;
}

/**
 * Analyse one RGBA webcam frame (e.g. a ~160x120 canvas downsample).
 * Reads only — never mutates the given buffers. Malformed dimensions or
 * short buffers yield a safe FrameQuality with finite numbers, never NaN;
 * a malformed/missing `previous` only means motion 0.
 *
 * The 'motion' warning has top priority, then lighting, then blur. Remember:
 * frame difference is not physical camera speed, and none of this measures
 * 3D coverage.
 */
export function analyseFrame(
  current: Uint8ClampedArray,
  width: number,
  height: number,
  previous?: Uint8ClampedArray | null,
): FrameQuality {
  if (!usable(current, width, height)) return degradedResult();

  const currentGrid = sampleLuma(current, width, height);
  const brightness = meanLuma(currentGrid);
  const sharpness = edgeEnergy(currentGrid);

  let motion = 0;
  if (usable(previous, width, height)) {
    motion = frameDifference(currentGrid, sampleLuma(previous, width, height));
  }

  let issue: FrameIssue = null;
  let message = MESSAGES.ok;
  if (motion > THRESHOLDS.MOTION_ABOVE) {
    issue = 'motion';
    message = MESSAGES.motion;
  } else if (brightness < THRESHOLDS.DARK_BELOW) {
    issue = 'dark';
    message = MESSAGES.dark;
  } else if (brightness > THRESHOLDS.BRIGHT_ABOVE) {
    issue = 'bright';
    message = MESSAGES.bright;
  } else if (sharpness < THRESHOLDS.BLUR_BELOW) {
    issue = 'blur';
    message = MESSAGES.blur;
  }

  return { brightness, sharpness, motion, issue, message };
}

export interface MotionGuidance {
  issue: 'motion' | null;
  message: string;
}

/**
 * Guidance from a native gyroscope rate (deg/s), or `null` when the device
 * exposes no motion sensor. A null (or non-finite) rate is reported honestly
 * as "no sensor / no reading" — we never fabricate one. A non-null rate is a
 * rotation-speed hint only; it does not claim position tracking.
 */
export function guidanceForMotion(rateDegreesPerSecond: number | null): MotionGuidance {
  if (rateDegreesPerSecond == null || !Number.isFinite(rateDegreesPerSecond)) {
    return { issue: null, message: MESSAGES.noSensor };
  }
  if (Math.abs(rateDegreesPerSecond) > THRESHOLDS.GYRO_DEG_PER_SEC_MAX) {
    return { issue: 'motion', message: MESSAGES.motion };
  }
  return { issue: null, message: MESSAGES.steady };
}

/** Format elapsed capture time as m:ss (floor). Non-finite or negative → "0:00". */
export function formatElapsed(seconds: number): string {
  const total = Number.isFinite(seconds) && seconds > 0 ? Math.floor(seconds) : 0;
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return `${minutes}:${String(rest).padStart(2, '0')}`;
}
