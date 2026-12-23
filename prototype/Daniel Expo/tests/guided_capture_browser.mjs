// Optional end-to-end check. Requires Playwright + a served web export; never opens a real camera.
// GUIDED_TEST_URL=http://127.0.0.1:18472 PLAYWRIGHT_MODULE=/path/to/playwright/index.mjs node tests/guided_capture_browser.mjs
import assert from 'node:assert/strict';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({ headless: true, args: ['--disable-gpu'], ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}) });
const origin = process.env.GUIDED_TEST_URL || 'http://127.0.0.1:18472';
const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
let uploads = 0;
await context.route('**/api/meta', route => route.fulfill({ json: { recon: { enabled: true }, task: 'test' } }));
await context.route('**/api/health', route => route.fulfill({ json: { ok: true } }));
await context.route('**/api/recon', route => { uploads++; return route.fulfill({ status: 500, json: { detail: 'Test: builds are disabled' } }); });
// The recorder is behind sign-in: a stand-in session, with the account calls answered here.
const user = { email: 'test@example.com', name: 'Test', prefs: {}, created_at: 0 };
await context.route('**/api/me', route => route.fulfill({ json: user }));
await context.route('**/api/history', route => route.fulfill({ json: { screenings: [] } }));
await context.addInitScript(session => localStorage.setItem('smilecheck.session', session), JSON.stringify({ token: 'test', user }));
// Synthetic pixels and captureStream are deliberately separate from all device APIs.
await context.addInitScript(({ mockRecorder }) => {
  window.__cameraCalls = 0; window.__stopped = false; window.__frame = 'clear';
  // Model recording callbacks deterministically; browser/device encoding needs a real-device check.
  if (mockRecorder) window.MediaRecorder = class {
    static isTypeSupported() { return true; }
    constructor(_stream, options) { this.mimeType = options.mimeType; this.state = 'inactive'; }
    start() { this.state = 'recording'; }
    stop() { this.state = 'inactive'; queueMicrotask(() => { this.ondataavailable?.({ data: new Blob(['synthetic recording'], { type: this.mimeType }) }); this.onstop?.(); }); }
  };
  Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { configurable: true, value: async () => {
    window.__cameraCalls++;
    if (window.__deny) throw new DOMException('Denied by test', 'NotAllowedError');
    if (window.__defer) await new Promise(resolve => { window.__grantCamera = resolve; });
    const canvas = document.createElement('canvas'); canvas.width = 640; canvas.height = 480;
    const ctx = canvas.getContext('2d');
    function draw() {
      if (window.__frame === 'dark') { ctx.fillStyle = '#050505'; ctx.fillRect(0, 0, 640, 480); return; }
      if (window.__frame === 'blur') { ctx.fillStyle = '#888'; ctx.fillRect(0, 0, 640, 480); return; }
      for (let y = 0; y < 480; y += 16) for (let x = 0; x < 640; x += 16) { ctx.fillStyle = ((x + y) / 16) % 2 ? '#ddd' : '#444'; ctx.fillRect(x, y, 16, 16); }
    }
    draw(); const timer = setInterval(draw, 100);
    const stream = canvas.captureStream(30);
    for (const track of stream.getTracks()) { const stop = track.stop.bind(track); track.stop = () => { window.__stopped = true; clearInterval(timer); stop(); }; }
    return stream;
  } });
}, { mockRecorder: process.env.GUIDED_REAL_ENCODER !== '1' });
const page = await context.newPage();
const errors = [];
page.on('pageerror', error => errors.push(error.message));
const button = name => page.getByRole('button', { name, exact: true });
async function openRecorder() {
  await page.goto(`${origin}/scan`);
  await page.getByRole('switch').click();
  await button('Record a guided scan').click();
  await page.getByRole('heading', { name: 'Guided recording', exact: true }).waitFor();
}
async function waitEnabled(name) {
  await page.waitForFunction(label => [...document.querySelectorAll('button')].some(b => b.textContent === label && !b.disabled), name);
}
try {
  await openRecorder();
  assert.equal(await page.evaluate(() => window.__cameraCalls), 0, 'Opening intro must not open camera');
  await button('Enable camera').click(); await waitEnabled('Start recording');
  await button('Start recording').click();
  await page.getByText('0 of 5 marked', { exact: true }).waitFor();
  await waitEnabled('Mark front angle');
  assert.equal(await page.getByText('0 of 5 marked', { exact: true }).count(), 1, 'Time alone must not mark any angle');
  await button('Mark front angle').click();
  await page.getByText('1 of 5 marked', { exact: true }).waitFor();
  // Camera-image quality is feedback, never an automatic coverage percentage.
  await page.evaluate(() => { window.__frame = 'dark'; });
  await page.getByRole('status').filter({ hasText: /light|dark/i }).waitFor();
  await page.evaluate(() => { window.__frame = 'blur'; });
  await page.getByRole('status').filter({ hasText: /sharp|blur|focus/i }).waitFor();
  await page.evaluate(() => { window.__frame = 'clear'; });
  await waitEnabled('Finish recording');
  for (const viewport of [{ width: 320, height: 620 }, { width: 844, height: 390 }, { width: 390, height: 844 }]) {
    await page.setViewportSize(viewport);
    const box = await button('Finish recording').boundingBox();
    assert.ok(box && box.y >= 0 && box.y + box.height <= viewport.height, 'Finish must remain visible without scrolling');
    assert.equal(await page.locator('.guided-capture').evaluate(node => node.scrollWidth <= node.clientWidth), true, 'No horizontal overflow');
  }
  if (process.env.GUIDED_SCREENSHOT) await page.screenshot({ path: process.env.GUIDED_SCREENSHOT, fullPage: true });
  await button('Finish recording').click();
  await button('Use recording').waitFor();
  assert.equal(await page.evaluate(() => window.__stopped), true, 'Camera must be released on review');
  assert.equal(uploads, 0, 'Recording/review must never upload');
  await page.getByText('4 angles remain unmarked.', { exact: false }).waitFor();
  await button('Use recording').click();
  await button('Build preview').waitFor();
  assert.equal(uploads, 0, 'Use recording only selects a local source');
  await page.getByText(/Source: guided-scan-/).waitFor();
  await button('Build preview').click();
  await page.getByText('Test: builds are disabled', { exact: false }).waitFor();
  assert.equal(uploads, 1, 'Only explicit Build may upload');
  console.log('PASS: capture, manual checklist, quality warnings, incomplete review, camera cleanup, local handoff and explicit-only upload');

  await openRecorder(); await page.evaluate(() => { window.__deny = true; });
  await button('Enable camera').click();
  await page.getByRole('alert').filter({ hasText: 'Camera access was denied' }).waitFor();
  await button('Close').click();
  assert.equal(await page.getByRole('heading', { name: 'Guided recording', exact: true }).count(), 0);
  console.log('PASS: denied permission and close');

  await openRecorder(); await button('Enable camera').click(); await waitEnabled('Start recording');
  await button('Close').click();
  assert.equal(await page.evaluate(() => window.__stopped), true, 'Closing a ready preview releases the camera');
  await openRecorder(); await page.evaluate(() => { window.__defer = true; });
  await button('Enable camera').click(); await button('Close').click();
  await page.evaluate(() => window.__grantCamera());
  await page.waitForFunction(() => window.__stopped);
  assert.equal(await page.getByRole('heading', { name: 'Guided recording', exact: true }).count(), 0, 'Late permission must not reopen the recorder');
  console.log('PASS: closing preview and discarding a late camera permission grant');

  await openRecorder();
  await page.evaluate(() => Object.defineProperty(window, 'isSecureContext', { configurable: true, value: false }));
  await button('Enable camera').click();
  await page.getByRole('alert').filter({ hasText: 'HTTPS' }).waitFor();
  assert.equal(await page.evaluate(() => window.__cameraCalls), 0, 'Insecure context must fail before camera permission');
  console.log('PASS: Android HTTP requires HTTPS, with upload/native fallback');
  assert.deepEqual(errors, [], 'No uncaught browser errors');
} finally { await browser.close(); }
