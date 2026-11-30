/**
 * Tests for src/captureGuidance.ts — deterministic, synthetic frames.
 *
 * Runs on the bundled Node with no new npm deps: the TypeScript module is
 * transpiled in-memory with the project's already-installed `typescript`
 * package and imported from a data: URL, so no build artifacts are written
 * and nothing touches the existing scan data.
 *
 * Run: node "tests/capture_guidance.test.mjs"  (from "prototype/Daniel Expo")
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const ts = require(path.join(here, '..', 'node_modules', 'typescript'));
const tsPath = path.join(here, '..', 'src', 'captureGuidance.ts');
const source = readFileSync(tsPath, 'utf8');
const js = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  fileName: tsPath,
}).outputText;
const g = await import(`data:text/javascript;charset=utf-8,${encodeURIComponent(js)}`);

// ---------------------------------------------------------------------------
// Synthetic frame helpers (deterministic PRNG, no Math.random)
// ---------------------------------------------------------------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeFrame(width, height, painter) {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, gr, b] = painter(x, y);
      const i = (y * width + x) * 4;
      buf[i] = r;
      buf[i + 1] = gr;
      buf[i + 2] = b;
      buf[i + 3] = 255;
    }
  }
  return buf;
}

const W = 160;
const H = 120;

const darkFrame = () => makeFrame(W, H, () => [24, 24, 24]);
const brightFrame = () => makeFrame(W, H, () => [246, 246, 246]);
// Smooth mid-tone horizontal ramp: correct exposure, no edges → blur.
const blurFrame = () =>
  makeFrame(W, H, (x) => {
    const v = Math.round(110 + (40 * x) / (W - 1));
    return [v, v, v];
  });
// Deterministic mid-tone random texture: correct exposure, crisp edges.
function textureFrame(seed, shiftX = 0) {
  const rnd = mulberry32(seed);
  const noise = new Float64Array(W * H);
  for (let y = 0; y < H; y += 1)
    for (let x = 0; x < W; x += 1) noise[y * W + x] = 70 + rnd() * 120;
  return makeFrame(W, H, (x, y) => {
    const v = Math.round(noise[y * W + ((x + shiftX) % W)]);
    return [v, v, v];
  });
}
const clearFrame = () => textureFrame(42, 0);

function assertFiniteQuality(q) {
  assert.equal(typeof q, 'object');
  for (const key of ['brightness', 'sharpness', 'motion']) {
    assert.ok(Number.isFinite(q[key]), `${key} must be finite, got ${q[key]}`);
    assert.ok(!Number.isNaN(q[key]), `${key} must not be NaN`);
  }
  assert.ok(
    ['dark', 'bright', 'blur', 'motion', null].includes(q.issue),
    `issue must be a valid enum value, got ${q.issue}`,
  );
  assert.equal(typeof q.message, 'string');
  assert.ok(q.message.length > 0, 'message must not be empty');
}

// ---------------------------------------------------------------------------
// Checklist views + duration constants
// ---------------------------------------------------------------------------
test('CAPTURE_VIEWS: five frozen, non-empty checklist entries in fixed order', () => {
  assert.deepEqual(
    g.CAPTURE_VIEWS.map((v) => v.id),
    ['front', 'left', 'right', 'upper', 'lower'],
  );
  assert.equal(g.CAPTURE_VIEWS.length, 5);
  assert.ok(Object.isFrozen(g.CAPTURE_VIEWS), 'CAPTURE_VIEWS must be frozen');
  for (const view of g.CAPTURE_VIEWS) {
    assert.ok(Object.isFrozen(view), `view ${view.id} must be frozen`);
    for (const key of ['id', 'label', 'instruction']) {
      assert.equal(typeof view[key], 'string');
      assert.ok(view[key].trim().length > 0, `${view.id}.${key} must not be empty`);
    }
    // No measured-coverage or unsafe/medical claims in checklist copy.
    const text = `${view.label} ${view.instruction}`.toLowerCase();
    for (const banned of ['3d', 'coverage', 'complete', 'surface', 'diagnos', 'gum diseas', 'cavity']) {
      assert.ok(!text.includes(banned), `view ${view.id} must not claim "${banned}"`);
    }
  }
});

test('duration limits are 8..45 seconds', () => {
  assert.equal(g.MIN_CAPTURE_SECONDS, 8);
  assert.equal(g.MAX_CAPTURE_SECONDS, 45);
  assert.ok(Object.isFrozen(g.THRESHOLDS));
});

// ---------------------------------------------------------------------------
// analyseFrame — quality classification
// ---------------------------------------------------------------------------
test('clear frame: no issue, sane brightness/sharpness, motion 0 without previous', () => {
  const q = g.analyseFrame(clearFrame(), W, H);
  assertFiniteQuality(q);
  assert.equal(q.issue, null);
  assert.ok(q.brightness > 0.25 && q.brightness < 0.85, `brightness ${q.brightness}`);
  assert.ok(q.sharpness >= g.THRESHOLDS.BLUR_BELOW, `sharpness ${q.sharpness}`);
  assert.equal(q.motion, 0);
});

test('dark frame is flagged dark (before blur) with low brightness', () => {
  const q = g.analyseFrame(darkFrame(), W, H);
  assertFiniteQuality(q);
  assert.equal(q.issue, 'dark');
  assert.ok(q.brightness < g.THRESHOLDS.DARK_BELOW, `brightness ${q.brightness}`);
  // A constant frame also has zero sharpness — dark must still win.
  assert.equal(q.sharpness, 0);
});

test('overexposed frame is flagged bright with high brightness', () => {
  const q = g.analyseFrame(brightFrame(), W, H);
  assertFiniteQuality(q);
  assert.equal(q.issue, 'bright');
  assert.ok(q.brightness > g.THRESHOLDS.BRIGHT_ABOVE, `brightness ${q.brightness}`);
});

test('smooth mid-tone frame is flagged blur (not dark/bright)', () => {
  const q = g.analyseFrame(blurFrame(), W, H);
  assertFiniteQuality(q);
  assert.equal(q.issue, 'blur');
  assert.ok(q.sharpness < g.THRESHOLDS.BLUR_BELOW, `sharpness ${q.sharpness}`);
});

test('brightness ordering: dark < clear < blur-ramp < bright', () => {
  const order = [
    g.analyseFrame(darkFrame(), W, H).brightness,
    g.analyseFrame(clearFrame(), W, H).brightness,
    g.analyseFrame(blurFrame(), W, H).brightness,
    g.analyseFrame(brightFrame(), W, H).brightness,
  ];
  for (let i = 1; i < order.length; i += 1) assert.ok(order[i] > order[i - 1], `order ${order}`);
});

test('shifted texture triggers motion and it takes priority over everything else', () => {
  const prev = textureFrame(42, 0);
  const curr = textureFrame(42, 7); // same scene, camera moved: sharp + well lit
  const alone = g.analyseFrame(curr, W, H);
  assert.equal(alone.issue, null); // without previous it looks perfectly fine
  const q = g.analyseFrame(curr, W, H, prev);
  assertFiniteQuality(q);
  assert.equal(q.issue, 'motion');
  assert.ok(q.motion > g.THRESHOLDS.MOTION_ABOVE, `motion ${q.motion}`);
  assert.match(q.message, /Move more slowly or keep the subject still/);
});

test('constant / repeated frames are robust: identical prev==curr gives motion exactly 0', () => {
  const a = clearFrame();
  const b = clearFrame(); // equal content, different buffer
  assert.deepEqual(a, b);
  for (const q of [g.analyseFrame(a, W, H, b), g.analyseFrame(a, W, H, a), g.analyseFrame(a, W, H, null)]) {
    assertFiniteQuality(q);
    assert.equal(q.motion, 0);
    assert.equal(q.issue, null);
  }
  // Uniform mid-gray constant frame: sharpness 0 → blur, still no NaN anywhere.
  const flat = makeFrame(W, H, () => [128, 128, 128]);
  const q = g.analyseFrame(flat, W, H, flat);
  assertFiniteQuality(q);
  assert.equal(q.issue, 'blur');
  assert.equal(q.motion, 0);
});

// ---------------------------------------------------------------------------
// analyseFrame — malformed input, purity
// ---------------------------------------------------------------------------
test('malformed dimensions/buffers never throw and never produce NaN', () => {
  const ok = clearFrame();
  const badCases = [
    [ok, 0, H], // zero width
    [ok, W, -3], // negative height
    [ok, Number.NaN, H], // NaN width
    [ok, W, 12.5], // non-integer height
    [ok, W + 1, H], // buffer shorter than w*h*4
    [ok.subarray(0, 16), W, H], // badly short buffer
    [null, W, H], // missing buffer
    [undefined, W, H],
    [[], W, H], // empty array-like
    [ok, Infinity, H],
  ];
  for (const [buf, w, h] of badCases) {
    const q = g.analyseFrame(buf, w, h);
    assertFiniteQuality(q);
    assert.equal(q.issue, null, `malformed input ${w}x${h} must degrade, not classify`);
  }
});

test('malformed previous frame is ignored (motion 0, same result as none)', () => {
  const cur = clearFrame();
  const badPrevious = [
    null,
    undefined,
    new Uint8ClampedArray(10), // wrong length
    {}, // no length at all
    new Uint8ClampedArray(cur.length - 1),
  ];
  const reference = g.analyseFrame(cur, W, H);
  for (const prev of badPrevious) {
    const q = g.analyseFrame(cur, W, H, prev);
    assertFiniteQuality(q);
    assert.equal(q.motion, 0);
    assert.deepEqual(q, reference);
  }
});

test('analyseFrame never mutates current or previous buffers', () => {
  const cur = clearFrame();
  const prev = textureFrame(42, 7);
  const curCopy = Uint8ClampedArray.from(cur);
  const prevCopy = Uint8ClampedArray.from(prev);
  g.analyseFrame(cur, W, H, prev);
  g.analyseFrame(cur, W, H);
  assert.deepEqual(cur, curCopy, 'current buffer mutated');
  assert.deepEqual(prev, prevCopy, 'previous buffer mutated');
});

test('alpha channel is ignored, extra trailing bytes are tolerated', () => {
  const a = makeFrame(W, H, () => [200, 100, 50]);
  const b = makeFrame(W, H, () => [200, 100, 50]);
  for (let i = 3; i < b.length; i += 4) b[i] = 0; // fully transparent, same colors
  const qa = g.analyseFrame(a, W, H);
  const qb = g.analyseFrame(b, W, H);
  assert.equal(qa.brightness, qb.brightness);
  const padded = new Uint8ClampedArray(a.length + 1024);
  padded.set(a);
  assert.deepEqual(g.analyseFrame(padded, W, H), qa);
});

// ---------------------------------------------------------------------------
// guidanceForMotion
// ---------------------------------------------------------------------------
test('guidanceForMotion(null) is honest about a missing sensor and fabricates no reading', () => {
  const gd = g.guidanceForMotion(null);
  assert.equal(gd.issue, null);
  assert.equal(typeof gd.message, 'string');
  assert.match(gd.message.toLowerCase(), /sensor/);
  assert.ok(!/\d/.test(gd.message), `no fabricated numeric reading allowed: "${gd.message}"`);
  // Non-finite rates degrade to the same honest no-reading branch.
  for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, undefined]) {
    assert.deepEqual(g.guidanceForMotion(bad), gd);
  }
});

test('guidanceForMotion flags fast rotation in either direction with the exact wording', () => {
  for (const rate of [120, -120, 35.1, -35.1]) {
    const gd = g.guidanceForMotion(rate);
    assert.equal(gd.issue, 'motion', `rate ${rate}`);
    assert.equal(gd.message, 'Move more slowly or keep the subject still.');
  }
});

test('guidanceForMotion accepts slow/zero rates without claiming tracking', () => {
  for (const rate of [0, 5, -5, 35, -35]) {
    const gd = g.guidanceForMotion(rate);
    assert.equal(gd.issue, null, `rate ${rate}`);
    assert.equal(typeof gd.message, 'string');
    assert.ok(gd.message.length > 0);
    assert.ok(!/track/i.test(gd.message), `must not claim tracking: "${gd.message}"`);
  }
});

// ---------------------------------------------------------------------------
// formatElapsed
// ---------------------------------------------------------------------------
test('formatElapsed: m:ss, floored, clamped at zero, no NaN', () => {
  assert.equal(g.formatElapsed(0), '0:00');
  assert.equal(g.formatElapsed(8), '0:08');
  assert.equal(g.formatElapsed(45), '0:45');
  assert.equal(g.formatElapsed(59), '0:59');
  assert.equal(g.formatElapsed(60), '1:00');
  assert.equal(g.formatElapsed(65), '1:05');
  assert.equal(g.formatElapsed(7.9), '0:07');
  assert.equal(g.formatElapsed(120.7), '2:00');
  assert.equal(g.formatElapsed(3600), '60:00');
  assert.equal(g.formatElapsed(-5), '0:00');
  assert.equal(g.formatElapsed(Number.NaN), '0:00');
  assert.equal(g.formatElapsed(Infinity), '0:00');
});
