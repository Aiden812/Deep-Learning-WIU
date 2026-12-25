# SmileCheck SG: front-end prototype

A patient-facing web page that covers the Detection, Understanding and Action gaps from the brief, with Cost as a one-line placeholder. Photos and videos (uploaded, dropped, or pasted with Ctrl+V) go through Daniel's models, using the mouth gate and YOLO detector from [`models/classifier/demo/Daniel/Codex`](../../models/classifier/demo/Daniel/Codex/README.md). The "Try a sample" chips still show simulated results.

## Run it

```bash
pip install -r models/classifier/demo/Daniel/Codex/requirements.txt
python prototype/Daniel/server.py
```

Run these from the repo root, or double-click `run.bat`. Then open http://127.0.0.1:8713/. `server.py` serves this page and the `/api/predict` and `/api/meta` endpoints.

Jump straight to a sample result with `?demo=calculus`, `caries`, `discolouration`, `ulcer`, `hypodontia`, `normal` or `check`.

## How a screening works

`server.py` imports the demo's mouth gate and detector instead of copying them. The demo's issue classifier isn't loaded or used: YOLO alone decides. There is no limit on how many photos or videos you add. Every photo, and every frame of every video, goes through:

1. **Mouth gate** (`mouth_gate.py`): a close-up is used as it is. For a face photo, the gate crops to the mouth. A photo with no usable mouth is skipped and the page says why (no mouth, mouth closed, too small).
2. **YOLO detector** (`yolo_caries/weights/Daniel/best.pt`): outlines calculus, caries, hypodontia, mouth ulcers and discolouration, and scores each one.

What the score of the strongest box means:

| Score | Result |
| --- | --- |
| Under 15% (`weak_conf` in `detector.py`) | *Looks healthy*. No boxes are drawn |
| 15% to 45% | *Needs a check*, "Might be ...", with dashed boxes |
| 45% and over (`conf` in `best.json`, 0.451 for the current model) | *Needs a check*, "Looks most like ..." |

On our test set, flagging from 15% caught all 2,315 photos with a condition and wrongly flagged 6.3% of the 621 healthy ones. Flagging from 45% caught 98.7% and wrongly flagged 1.8%. Expect worse on photos from other cameras: see [`benchmark/results/benchmark_report.md`](../../benchmark/results/benchmark_report.md).

The scores are how strongly YOLO reacted, not calibrated probabilities.

Videos are decoded with OpenCV from a temporary file that is deleted when the request ends. Videos longer than `VIDEO_MAX_FRAMES` (default 1800, one minute at 30 fps) are sampled evenly down to that many frames. `/api/predict` streams NDJSON (a start line, one progress line per photo or frame, then the result), so the page shows a frame counter while a video runs.

The results are then combined per source (each photo or video), then across sources:

- **Video verdict:** a video counts as flagged when at least 10% of its readable frames are flagged (`VIDEO_FLAG_FRACTION`), and at least 2 frames, so one blurry frame can't flag a whole video. The frame that decides is the k-th strongest one.
- **Verdict:** if any photo or video is flagged, the screening says *Needs a check*, because an issue may show from only one angle. If nothing is flagged, it says *Looks healthy*. The ring shows the strongest score of any condition either way.
- **Condition:** the strongest detector finding sets the condition shown and the Understand and Clinics sections. If it isn't confident, the name says "Might be" and the boxes are dashed.
- **Bars:** each condition's strongest score over the flagged photos and videos (all of them when nothing is flagged). These are YOLO's real scores before any cut-off, so a condition with no box still shows its number.
- **Hero photo:** the photo or video frame with the strongest finding, drawn with its boxes. Only that image is sent back, so long videos stay light.
- **Notes:** skipped photos say why; each video gets a line like "60 of 60 frames checked, 45 worth a check".

The demo's environment overrides apply here too: `DEMO_MOUTH_GATE=0` turns the mouth gate off, and `DEMO_DETECTOR` can point at other YOLO weights. `VIDEO_MAX_FRAMES`, `VIDEO_FLAG_FRACTION` and `VIDEO_MAX_MB` (default 300) tune video handling. `PROTO_PORT` changes the port. If you change it, the page has to be opened from that same server.

## Files

| File | What it holds |
| --- | --- |
| `server.py` | Backend: serves the page, runs each photo and video frame through the mouth gate and YOLO, streams progress and combines the results |
| `run.bat` | Starts `server.py` on Windows |
| `index.html` | Page structure: hero, screening, then (after a result) explainer and clinics and care |
| `css/styles.css` | Neumorphic design tokens and components |
| `js/data.js` | Plain-language content per condition, products, clinics, areas |
| `js/art.js` | Hand-drawn SVG teeth, conditions and products |
| `js/app.js` | Upload, paste and consent, photo-quality check, streamed model call, detector boxes, results, Leaflet map |

## Prototype data to replace

- The three "CHAS dental clinic" entries are samples. The agent will fetch live CHAS clinics.
- Clinic coordinates are approximate and only cover the north-east, and the HealthHub link goes to the homepage.
- The cost estimator is a placeholder.
