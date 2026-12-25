# SmileCheck SG: Expo + React Native version

The [SmileCheck SG web prototype](../Daniel/README.md) rebuilt as one Expo app. The same code runs:

- **on the web**, served by `server.py` at http://127.0.0.1:8713/ (or `npx expo start --web` while developing), and
- **on a phone in Expo Go**, connected to the same screening server over Wi-Fi.

Screening works the same way as in the web prototype. `server.py` imports `prototype/Daniel/server.py`, so both front ends run the same models, thresholds, video handling and result combining: mouth gate, then the YOLO detector, on every photo and every video frame. The sample results opened with `?demo=` (see below) are simulated, and never saved.

People sign in, are guided through a check one page at a time, and keep a history they can reopen and compare.

| Page | What it does |
| --- | --- |
| Welcome, Create account, Sign in, Reset password | Email and password. A recovery code, shown once, resets a forgotten password (no email is sent). |
| 1 Get ready | Photo tips |
| 2 Add photos | Upload, camera, or (web) paste and drop. The result page (step 4) then lets you look through all of them and scrub videos. A saved result keeps all of them; otherwise they are gone once you leave or reload the app |
| 3 Checking | Progress, or what to do about a photo that can't be read |
| 4 Your result | The finding, saved to history if the user chose that |
| 5 What it means | The condition and how urgent it is |
| 6 What it may cost | An estimate after CHAS and MediSave, from `cost/` |
| 7 Get it checked | Clinics and home care |
| History, Compare | Saved results; two of them side by side |
| Smiley (AI chat, on every signed-in page) | Answers with sources, from `genai/rag/` |
| 3D view | Guided recording and 3D builds, on servers with `recon3d` installed. Videos you check get one automatically |
| Account | Permissions (saving results, photo checks), terms, profile, password, recovery code, data download, deletion, server address |

## Run it

### One command

```powershell
cd "prototype\Daniel Expo"
.\run.ps1            # dev (default): opens http://localhost:8081, and saved edits show up by themselves
.\run.ps1 phone      # phone: the same, scan the QR in Expo Go
.\run.ps1 web        # web: the finished build at http://127.0.0.1:8713, for demos. No live edits
```

In dev and phone mode you don't restart anything after an edit. Expo reloads the pages, and `live.py` runs the server: it swaps in edited server code in about a second and keeps the models loaded. An edit with an error is printed in the server's window, and the last working version keeps running. Edits to the model code or `.env` reload the models too, which takes longer. New npm or Python packages, and edits to `app.json`, still need a restart.

In web mode, the app is rebuilt when its source has changed. If an older SmileCheck server (from before accounts) is still running, the script asks you to stop it first.

Switches: `-Rebuild` (force a fresh web build), `-Setup` (force reinstalling dependencies), `-NoBrowser`. If script execution is blocked, run `powershell -ExecutionPolicy Bypass -File run.ps1`.

### From scratch

You need Node.js 20 or later, and the Python requirements from the web prototype:

```bash
pip install -r models/classifier/demo/Daniel/Codex/requirements.txt
cd "prototype/Daniel Expo"
npm install
```

### On the web

```bash
cd "prototype/Daniel Expo"
npx expo export -p web          # builds the web app into dist/ (rerun after code changes)
python server.py                # or double-click run.bat, which does everything
```

Then open http://127.0.0.1:8713/. Other devices on your Wi-Fi can open the network address the server prints, such as `http://192.168.1.5:8713`.

The web URL options from the original page still work: `?demo=calculus` (also `caries`, `discolouration`, `ulcer`, `hypodontia`, `normal`, `check`) opens a sample result once you're signed in.

### On a phone (Expo Go)

1. Install **Expo Go** from the App Store or Play Store. The app targets Expo SDK 58, so use an Expo Go version that supports SDK 58.
2. Start the screening server: `python "prototype/Daniel Expo/server.py"`. It listens on your local network (see [Network access](#network-access)).
3. In another terminal, start the dev server: `cd "prototype/Daniel Expo"` then `npx expo start`.
4. Scan the QR code: on Android, from Expo Go; on iPhone, with the Camera app. The phone and the computer must be on the same Wi-Fi.

The app finds the screening server by itself. It takes the computer's address from the Expo dev server and uses port 8713 on it. The **Server** page (linked from the welcome page and Account) shows whether it is connected. If it says *Not reachable*, type the address `server.py` printed (for example `192.168.1.5:8713`) and tap **Connect**.

`npx expo start --web` also works while you develop. That page runs on port 8081 and calls the screening server on port 8713 of the same host.

To bake a server address into a build, set `EXPO_PUBLIC_API_URL` (for example `EXPO_PUBLIC_API_URL=http://192.168.1.5:8713`) before running `npx expo start` or `npx expo export`.

## Guided scan recording (Android + web)

3D views are on when `recon3d/.venv` exists (see `recon3d/README.md`); set `RECON=0` to turn them off.

**Every video that is checked is also built into a 3D model**, whatever the result. The result page shows the progress and then the model. The build continues if you leave the page, and one saved to history opens again on any device. If it fails, **Try again** rebuilds it from the video on the server. Videos are built one at a time. Restarting the server stops a build in progress, and editing `recon3d/*.py` in dev mode restarts it. A guided scan is separate:

```powershell
.\run.cmd web -Rebuild   # website
# or: .\run.cmd phone   # native Android / Expo Go
```

Stop an older server first; the launcher reuses an already answering server. Then:

1. Sign in, choose **Build a 3D view** on Home, turn on the switch, and select **Record a guided scan**. No flagged 2D result is required.
2. Enable the rear camera. Keep the teeth sharp and the mouth still. Move the phone slowly along a short arc, rather than only rotating it in place. A helper can operate the rear camera if you cannot see the screen yourself.
3. Record **8–45 seconds**. Follow front, left, right, upper and lower instructions. Hold for two seconds, then manually **Mark** each angle. Nothing is marked automatically. A motion warning means slow down; it does not mean the app has tracked a 3D camera pose.
4. Finish, review the clip, then **Use recording**. The camera is released on review. Missing angles are called out, but you can continue or record again.
5. Choose **Build preview** or **Build detailed model**. Only this explicit build action uploads the guided recording to the connected server. The recording is not automatically sent through 2D screening.

**Android browser camera requires HTTPS.** Your computer's `http://localhost` can use its own camera, but `http://192.168…:8713` on a phone cannot. Use a trusted HTTPS deployment/proxy for the website, the native Android app, or ordinary video upload. Do not bypass browser security. Guided recording lives at `/scan`. The standalone uploader, `/recon-demo`, has no sign-in, so it is off unless you set `PROTO_RECON_DEMO=1`; that setting also lets anyone on the network use `/api/recon`.

**What the guidance measures:** web checks central-image brightness, edge detail and frame-to-frame changes; these are heuristics, not reliable teeth detection or physical speed measurements. Native Android uses the motion sensor for rotation warnings; without a usable reading, the hold is explicitly manual. Neither implementation creates a live depth map or verifies which tooth surfaces are reconstructed. The five angles are a **manual checklist, not measured 3D coverage**. Marking all angles does not guarantee usable depth. Ordinary RGB video still needs sharp, overlapping views, translation/parallax, a still subject and stable light.

The recorder captures no audio. Closing/retaking asks before discarding a take. Leaving the page/app stops recording; interrupted or sub-8-second takes require review or retaking. Browser object URLs are released when replaced or the app unmounts. Native temporary recordings remain subject to the OS cache lifecycle; server-side 3D captures/results use the reconstruction job-retention policy, **not** screening's immediate-delete policy. New native camera/sensor/video dependencies require restarting Expo and rebuilding a custom development client if you use one.

Validation:

```bash
npm run typecheck
node --test tests/capture_guidance.test.mjs
node --experimental-strip-types --test tests/photo_quality.test.mjs   # too dark, washed out, no teeth
python -m unittest discover -s tests -p "test_*.py"   # accounts, history, costs, questions, access
```

An optional Playwright smoke check, `tests/guided_capture_browser.mjs`, runs against a served web export (`GUIDED_TEST_URL`). It injects a synthetic canvas video stream and deterministic recorder callbacks, never accesses a real camera, mocks reconstruction requests and verifies manual marking, quality warnings, review/cleanup, responsive controls, permission denial, HTTPS guidance, and that only Build uploads. Set `GUIDED_REAL_ENCODER=1` to exercise the browser's actual MediaRecorder encoder instead of the deterministic callback model. Install Playwright separately or provide `PLAYWRIGHT_MODULE`; `CHROMIUM_PATH` can select an installed test browser. Native camera/gyro behaviour still needs testing on an Android device.

## Accounts and saved data

Accounts and history live on the server, in `prototype/Daniel Expo/userdata/` (ignored by git; `PROTO_USERDATA` moves it): a SQLite database, and for each account a folder of result photos (`photos/`) and one of everything that was added (`media/`). Back up or delete that folder to back up or reset everything.

- Consent is given **at sign-up** and stored as a dated log (`consents` table). Accepting the Terms of Service covers having photos checked (required for `/api/predict`); saving results is a separate choice, asked in a pop-up after the first sign-in (off until they say yes). Accounts that haven't accepted the current terms are asked on Get ready. Either can be withdrawn under **Account > Your permissions**. The user can also save a single result from its page.
- If you change what is collected or why, update `src/app/terms.tsx`, and `CONSENT_VERSION` in both `src/components/Consent.tsx` and `accounts.py`. Everyone is then asked again.
- A saved screening keeps its result and every photo and video that was added, each with its own finding and outlines. Photos are resized to 1280 px with their metadata removed. Videos keep their size and quality; the tags of MP4 and MOV files, such as the location, are blanked. The photos of results that aren't saved are deleted after the check, and so are their videos when 3D views are off.
- Passwords and recovery codes are stored only as salted scrypt hashes, and sign-in tokens only as hashes. Repeated failed sign-ins are slowed down.
- Photos and results are **not encrypted on disk**, and the server speaks plain HTTP, so passwords and photos can be read by others on an untrusted network. Use it on a network you trust, or put it behind HTTPS.
- 3D views are kept by `recon3d` in `data/recon/`, with a copy of their video. Those of a saved result (`models` table) stay until it is deleted, and are then deleted with it; older ones are trimmed to just the model. Of the rest, such as guided scans and unsaved results, the newest 20 builds are kept, and they aren't removed when someone deletes their history or account. A backup of `userdata/` doesn't include the models.
- **Smiley**, the AI chat, opens in a right-side panel from the button at the bottom right of every signed-in page. On a result page it includes that screening label. Add `SMILECHECK_AI_KEY=your-key` to the repository root `.env` (beside `.env.example`, not in the Expo folder), then restart the Python server. This selects `qwen3.8-flash-next-uncensored-radiance` with medium reasoning effort at `http://192.168.1.148:8080/v1/chat/completions`. Use only on a trusted LAN: HTTP is unencrypted. With this key, every nonempty message goes to Qwen after identifier redaction. The system prompt guides dental scope, citations and emergency advice; replies are not independently screened and can be wrong or delayed. Without this key the existing `LLM_PROVIDER` configuration applies. Missing or unusable AI replies fall back to labelled reference excerpts where available.
- The server checks the question and up to four previous exchanges for personal identifiers before sending them with the condition label and retrieved references. No photos are sent to chat. Clearing, switching screening contexts, signing out or reloading discards the in-memory conversation.

## Network access

`prototype/Daniel/server.py` only listens on 127.0.0.1. This app's `server.py` listens on all network interfaces (`0.0.0.0`), so that phones can reach it. Anyone on the same network can open it and create an account, but screening, costs, questions and history all need a signed-in user.

- On Windows, allow Python through the firewall for **private** networks the first time it asks.
- To keep it on this computer only, set `PROTO_HOST=127.0.0.1` (PowerShell: `$env:PROTO_HOST = "127.0.0.1"`). Expo Go can't connect then, but the web app still works.
- Browser calls are only accepted from `localhost` and private LAN addresses (`10.x`, `172.16–31.x`, `192.168.x`). Expo Go sends no `Origin` header, so this check doesn't apply to it.

Every setting from the web prototype also works here: `PROTO_PORT`, `VIDEO_MAX_FRAMES`, `VIDEO_FLAG_FRACTION`, `VIDEO_MAX_MB`, `DEMO_MOUTH_GATE` and `DEMO_DETECTOR`. If you change `PROTO_PORT`, the app's automatic address won't match, so type the new address on the **Server** page or set `EXPO_PUBLIC_API_URL`.

## Differences from the web prototype

| | Web prototype | This app |
| --- | --- | --- |
| Adding photos and videos | Upload, camera, drag and drop, paste | Upload and camera everywhere. Drag and drop and paste work on the web build only. |
| Photo pre-check (too dark, washed out, blurry) | In the browser | In the browser on the web build. On a phone, every photo goes to the server, and its mouth gate still rejects unusable ones. |
| Clinic map | Leaflet on the page | The same Leaflet map and tiles, inside a WebView on phones and an `<iframe>` on the web |
| Area picker | `<select>` | A pop-up list |
| Pages | One long page | Separate pages, with sign-in and history |
| Server address | Fixed to the page's server | Detected automatically, and can be changed on the Server page |
| Scroll-in animations on cards | Yes | Not ported. The floating hero teeth, scan line, ring and bars still animate. |

## Files

| File | What it holds |
| --- | --- |
| `server.py` | Serves `dist/` and `prototype/Daniel/server.py`'s API on the LAN, and checks sign-in |
| `live.py` | Runs `server.py` while developing, and picks up edits without a restart |
| `accounts.py`, `history.py`, `guidance.py` | Accounts, saved screenings, and cost estimates and questions |
| `run.bat` | Double-click to run `run.ps1` in web mode (Windows) |
| `run.ps1` | One command for all modes: `.\run.ps1 [dev&#124;phone&#124;web]`, sets up, builds, serves and opens the page (Windows) |
| `src/app/` | One file per page (Expo Router). `(auth)/` is for signed-out visitors, `(app)/` for signed-in ones. |
| `src/state/` | The server connection, the signed-in user, and the screening in progress and saved ones |
| `src/screening.ts` | `predict()` and `fromModel()`: the client side of a screening, ported from `js/app.js` |
| `src/api.ts` | Every server call with its sign-in token, finding the server, and reading `/api/predict`'s NDJSON stream through `XMLHttpRequest`, because React Native's `fetch` can't stream |
| `src/data.ts`, `src/art.ts` | Content and SVG illustrations, ported from `js/data.js` and `js/art.js` |
| `src/theme.ts` | Colours, neumorphic shadows and fonts from `css/styles.css` |
| `src/icons.tsx` | Lucide icons by the names the web page used |
| `src/platform/media*.ts` | Video thumbnails and the photo pre-check: `.web.ts` for browsers, `.ts` for phones |
| `src/components/` | The page frame (`Shell.tsx`), forms, and the parts of each page |
| `src/components/map/` | One Leaflet page (`mapHtml.ts`), hosted by `ClinicMap.tsx` (WebView) and `ClinicMap.web.tsx` (iframe) |

`src/data.ts` and `src/art.ts` are copies of the web prototype's content. If you change wording, clinics or drawings there, change them here too.

## Prototype data to replace

The same placeholders as the web prototype:

- The three "CHAS dental clinic" entries are samples.
- Clinic coordinates are approximate, and the HealthHub link goes to the homepage.
- Fees and subsidies come from `cost/`; check its figures before relying on them.
