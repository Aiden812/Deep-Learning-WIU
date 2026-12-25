// The light and sharpness check that photos go through in the browser before they are sent.
// Run from prototype/Daniel Expo:  node --experimental-strip-types --test tests/photo_quality.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { photoQuality } from "../src/platform/media.web.ts";

const S = 32;
/* A 32 px picture from a brightness for each pixel. */
const picture = (at) => {
  const d = new Uint8ClampedArray(S * S * 4);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) d.fill(at(x, y), (y * S + x) * 4, (y * S + x) * 4 + 4);
  return d;
};
const teeth = (x, y) => ((x + y) % 2 ? 130 : 50);
const barred = (at) => (x, y) => (y >= 8 && y < 18 && x >= 2 && x < 29 ? at(x, y) : 0);

test("a lit mouth passes, with or without black bars", () => {
  assert.equal(photoQuality(picture(teeth), S), null);
  assert.equal(photoQuality(picture(barred(teeth)), S), null);
});
test("a photo without enough light is still turned away", () => {
  for (const at of [() => 0, (x, y) => teeth(x, y) * 0.3, barred((x, y) => teeth(x, y) * 0.3)]) assert.match(photoQuality(picture(at), S), /too dark/);
});
test("black bars don't hide a washed-out or empty photo", () => {
  assert.match(photoQuality(picture(barred(() => 250)), S), /too bright/);
  assert.match(photoQuality(picture(barred(() => 120)), S), /can't see any teeth/);
});
