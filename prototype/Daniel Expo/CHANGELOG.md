# SmileCheck SG changes

## Unreleased

- 3D views are now ready in under a minute (38 to 53 seconds in our tests, down from 2 to 6 minutes). A Fast / Detailed switch lets you choose the old, slower method, which takes 2 to 5 minutes and keeps a little more fine shape. You can choose when you add a video, and switch on any finished 3D view. Both versions are kept, so going back is instant. Your choice is remembered on the device. A newly set-up server first needs a few minutes in the background to prepare its graphics card; until then a 3D view can take a little over a minute.
- 3D views now belong to the saved result: they open on any device you sign in on, stay until you delete the result, and are in your data download. They used to be remembered by one browser and could be cleaned up by the server. Ones this browser remembers are moved over by themselves.
- A 3D view that failed can be tried again from the result page without sending the video again. One that was cut off by a server restart now says that, instead of blaming the video. Saved videos without a 3D view can get one too.
- Results in your history now keep every photo and video you added, not just one photo. You can look through them all as you could right after the check: videos play and scrub with their outlines, and each photo has its own finding. They are deleted and downloaded together with the result. Photos are made smaller, and location data is removed from photos and from MP4 and MOV files. Results saved before this still show one photo.
- The terms now say that saved results keep their photos, videos and 3D views, so everyone is asked to accept them again.
- Photos with black bars or a black surround are no longer skipped as "too dark". The check now looks at how bright the lit part of the picture is, not the average.
- Videos you check are now turned into a 3D model automatically, healthy results included. If one was never started, the result page has a button for it. The result page shows the progress and then the model, and you can leave while it builds. This replaces the "Build a 3D view" button on results.
- 3D models are rebuilt from the ground up. They used to come out as torn, flat pieces with bits of the room attached. They are now one smooth surface with real depth: separate teeth, lips, nose and the inside of an open mouth, in the colours of the video. They take about 2 to 5 minutes instead of 10 to 30. This needs a one-time download on the server, see `recon3d/README.md`. Models built before this keep their old look.
- The 3D view opens the right way up, on the side that was filmed, and "Reset view" returns there. The back of the model is plain dark instead of an inside-out face.
- Findings in the 3D view are now painted onto the model itself, so a mark stays on the same teeth however you turn it. The old boxes cut through the teeth, and could be much smaller than the finding. The same finding is no longer marked twice, and its label fades when you turn it out of sight.
- 3D views are on by default when `recon3d` is installed. `RECON=0` turns them off.
- 3D models now keep the whole mouth and the face around it. The crop used to cut into the upper lip, and could miss the teeth in side views.
- A 3D build that was cut off by a server restart now says so instead of showing as running for ever.
- The terms now say that videos are kept for their 3D view, so everyone is asked to accept them again.
- Result page: you can now look through every photo and video you added, with arrows, thumbnails or a swipe. Each shows its own finding and outlines, and skipped ones say why.
- Result page: videos can be played and scrubbed. The outlines follow the video, coloured parts of the bar show where something stood out, and it opens on the clearest sign. The picture keeps up while you drag.
- Result page: videos now show the whole picture on the web. They were zoomed in on the top-left corner, so the outlines sat in the wrong place.
- Video outlines use each frame's real timestamp, so they stay in step on phone videos with a varying frame rate.
- Screening now uses the YOLO detector alone. The issue classifier is gone, along with its switch on the Server page, `?classifier=` and `PROTO_CLASSIFIER`. A photo is flagged when YOLO scores any condition at 15% or more.
- More details now shows YOLO's real score for all five conditions, on healthy results too. Conditions under 15% used to show as 0%.
- When the detector isn't confident, the result now says "This looks most like a mouth ulcer, but we're not certain. A dentist can confirm." instead of "We're not sure what this is".
- The AI chat is now called Smiley, with its own smiling tooth. A button at the bottom right of every page opens it once you're signed in, including Terms, Your data and Server. It replaces "Ask AI" in the header, and on a result page it opens with that result.
- Motion across the whole app. Pages slide in from the side they sit on: later tabs and steps from the right, earlier ones and going back from the left, with each part following the one above. The highlight glides between tabs, step bars fill and turn green, buttons and cards give when pressed and spring back, pop-ups grow into place, and the AI chat slides in from the right with typing dots. All of it is off when the device asks for reduced motion, which the result bars and the scanning line now respect too.
- On wide screens the header tabs are now one bar with a dark highlight, matching the phone tab bar.
- Result page: the verdict is now in plain words. The percentages, the bars and the video frame counts moved into a closed "More details" section, and the outlines on the photo are labelled with the condition only, in a tag that fits its text.
- Result page: "Delete this screening" is now a small Delete link beside the date it was saved, instead of a button at the bottom.
- Removed "See a sample result" from Home. `?demo=calculus` and the others still open a sample.
- Scroll bars on the web now match the app: a slim rounded thumb in the theme's warm brown.
- Redrew all seven condition pictures as proper 3D renders: real rows of teeth with cusps and gum lines, a carved cavity, crusted tartar, graded stains, an ulcer, a healed gap, and a working magnifying glass. Their source is in `tools/condition_art/`.
- Welcome page: added a picker for the five conditions (what each is, how soon to act, the likely visit), how a check works, what comes after a result, common questions about accuracy and data, and a closing sign-up. The Terms of Service are now linked there too.
- Welcome page motion: the hero arrives in sequence, sections ease in on scroll, the condition picker slides and cross-fades, and questions open smoothly. All of it is off when the device asks for reduced motion. On the web, buttons across the app now ease on hover and press.
- Sign-in and sign-up: the loose buttons under the form are now text links inside it. "Forgot password?" sits by the password field, and the link to the other page sits under the main button. These pages and the password reset are now centred on the screen.
- Switches now animate when turned on or off, unless the device asks for reduced motion.
- `.\run.ps1` now starts in dev mode, where edits to the pages and the server take effect without a restart (new `live.py`). Use `.\run.ps1 web` or `run.bat` for the finished build.
- Added Terms of Service, accepted at sign-up. They cover photo checks, so there is no consent step before a check any more. Photo checks can be stopped under Account > Your permissions. The server records each choice with its date and terms version, and refuses checks without it. Existing accounts are asked once.
- Saving results to history is now a separate, optional choice (off by default), asked once in a pop-up after signing in and changed under Account > Your permissions. Unsaved results can be saved one at a time.

- All nonempty Qwen chat turns use one system prompt, including redirects and emergency guidance. Local reference mode remains available on connection failure.

- Off-topic questions now get a dental question suggestion tailored to the screening instead of a referral to a dentist.

- Greetings and thanks now get conversational replies without requiring dental citations. The panel refreshes AI availability on reopen.

- Replaced the standalone question flow with a right-side AI chat panel and result-specific prompts. Follow-ups use up to four recent exchanges in memory.
- Added server-side Qwen chat with medium reasoning effort, labelled reference fallback, and tests for request settings, redaction and emergency handling. See README for `SMILECHECK_AI_KEY` setup.
