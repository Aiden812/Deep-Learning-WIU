# SmileCheck SG changes

## Unreleased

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
