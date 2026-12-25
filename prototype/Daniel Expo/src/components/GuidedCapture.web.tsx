import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { Modal } from 'react-native';
import { useReducedMotion } from './motion';
import { analyseFrame, CAPTURE_VIEWS, formatElapsed, MAX_CAPTURE_SECONDS, MIN_CAPTURE_SECONDS, type FrameQuality } from '../captureGuidance';
import type { GuidedCaptureProps } from '../guidedCapture';
import { C, FONT } from '../theme';

type Phase = 'intro' | 'requesting' | 'ready' | 'recording' | 'stopping' | 'review' | 'error';
const cameraError = (error: unknown) => {
  const name = error instanceof DOMException ? error.name : '';
  if (name === 'NotAllowedError') return 'Camera access was denied. Allow camera access in your browser’s site settings, then try again.';
  if (name === 'NotFoundError') return 'No camera was found. You can still upload a video instead.';
  if (name === 'NotReadableError') return 'The camera is busy. Close other camera apps or tabs, then try again.';
  return error instanceof Error ? error.message : 'Could not open the camera. You can still upload a video instead.';
};

/** RGB capture assistance only. The checklist never estimates reconstructed surface coverage. */
export default function GuidedCapture({ onComplete, onCancel }: GuidedCaptureProps) {
  const [phase, setPhase] = useState<Phase>('intro');
  const [error, setError] = useState('');
  const [quality, setQuality] = useState<FrameQuality | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [angle, setAngle] = useState(0);
  const [checked, setChecked] = useState<boolean[]>(CAPTURE_VIEWS.map(() => false));
  const [steadyMs, setSteadyMs] = useState(0);
  const [reviewUrl, setReviewUrl] = useState('');
  const [interrupted, setInterrupted] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const phaseRef = useRef<Phase>('intro'); phaseRef.current = phase;
  const live = useRef(false), generation = useRef(0), handedOff = useRef(false);
  const startedAt = useRef(0), goodSince = useRef<number | null>(null);
  const sampleTimer = useRef<ReturnType<typeof setInterval> | null>(null);
  const finishTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const previous = useRef<Uint8ClampedArray | null>(null);
  const saved = useRef<{ url: string; blob: Blob; name: string } | null>(null);
  const complete = checked.filter(Boolean).length;

  function clearTimers() {
    if (sampleTimer.current) clearInterval(sampleTimer.current);
    if (finishTimer.current) clearTimeout(finishTimer.current);
    sampleTimer.current = null; finishTimer.current = null;
  }
  function releaseCamera() {
    clearTimers();
    if (live.current) setCameraReady(false);
    stream.current?.getTracks().forEach(track => track.stop()); stream.current = null;
    if (video.current) video.current.srcObject = null;
    previous.current = null; goodSince.current = null;
  }
  function discardSaved() {
    if (saved.current && !handedOff.current) URL.revokeObjectURL(saved.current.url);
    saved.current = null; setReviewUrl('');
  }
  useEffect(() => {
    live.current = true;
    const onVisibility = () => {
      if (!document.hidden) return;
      if (phaseRef.current === 'recording') finish(true);
      else if (['ready', 'requesting'].includes(phaseRef.current)) {
        generation.current++; releaseCamera(); setError('Camera paused because you left the page. Enable it again when you are ready.'); setPhase('error');
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      live.current = false; generation.current++;
      document.removeEventListener('visibilitychange', onVisibility);
      const current = recorder.current;
      if (current && current.state !== 'inactive') { current.onstop = null; current.stop(); }
      releaseCamera();
      if (saved.current && !handedOff.current) URL.revokeObjectURL(saved.current.url);
    };
  }, []);

  // Attach only after React has mounted the video element; permission can resolve before it exists.
  useEffect(() => {
    if (!['ready', 'recording'].includes(phase) || !stream.current || !video.current) return;
    const currentStream = stream.current;
    const attempt = generation.current;
    video.current.srcObject = currentStream;
    void video.current.play().catch(() => {
      if (live.current && generation.current === attempt && stream.current === currentStream && ['ready', 'recording'].includes(phaseRef.current)) {
        releaseCamera(); setError('The camera preview could not start. Try enabling the camera again.'); setPhase('error');
      }
    });
  }, [phase]);

  async function enableCamera() {
    if (phaseRef.current === 'requesting') return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setError('Live camera recording needs HTTPS on your Android phone. A plain http://192.168… address cannot access the browser camera. Use the native app, a trusted HTTPS address, or upload a video.'); setPhase('error'); return;
    }
    if (typeof MediaRecorder === 'undefined') {
      setError('This browser cannot record video here. Try Chrome on Android, or upload a video.'); setPhase('error'); return;
    }
    const attempt = ++generation.current;
    phaseRef.current = 'requesting'; setPhase('requesting'); setError('');
    let timeout: ReturnType<typeof setTimeout> | undefined;
    try {
      const request = navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } } });
      // getUserMedia cannot be aborted: stop a late grant after timeout/cancel/unmount.
      void request.then(result => { if (!live.current || generation.current !== attempt) result.getTracks().forEach(t => t.stop()); }, () => {});
      const result = await Promise.race([request, new Promise<never>((_, reject) => { timeout = setTimeout(() => { if (generation.current === attempt) generation.current++; reject(new Error('Camera permission is still pending. Check the browser’s camera prompt, then try again.')); }, 20000); })]);
      if (!live.current || generation.current !== attempt) { result.getTracks().forEach(t => t.stop()); return; }
      stream.current = result;
      result.getVideoTracks().forEach(track => { track.onended = () => {
        if (!live.current || generation.current !== attempt || stream.current !== result) return;
        if (phaseRef.current === 'recording') finish(true);
        else if (phaseRef.current === 'ready') { releaseCamera(); setError('Camera access was interrupted. Enable the camera again.'); setPhase('error'); }
      }; });
      previous.current = null; setQuality(null); phaseRef.current = 'ready'; setPhase('ready');
      startSampling();
    } catch (e) {
      if (live.current && (generation.current === attempt || generation.current === attempt + 1)) { releaseCamera(); setError(cameraError(e)); setPhase('error'); }
    } finally { if (timeout) clearTimeout(timeout); }
  }

  function startSampling() {
    if (sampleTimer.current) clearInterval(sampleTimer.current);
    const canvas = document.createElement('canvas'); canvas.width = 160; canvas.height = 120;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    sampleTimer.current = setInterval(() => {
      const element = video.current;
      if (!element || !context || element.readyState < 2 || !element.videoWidth) return;
      const now = performance.now();
      // Analyse the centre where the framing guide asks the user to keep the teeth.
      const w = element.videoWidth * 0.65, h = element.videoHeight * 0.65;
      context.drawImage(element, (element.videoWidth - w) / 2, (element.videoHeight - h) / 2, w, h, 0, 0, 160, 120);
      const pixels = context.getImageData(0, 0, 160, 120).data;
      const next = analyseFrame(pixels, 160, 120, previous.current); previous.current = pixels;
      if (!live.current) return;
      setQuality(next);
      if (phaseRef.current === 'recording') {
        setSeconds(Math.min(MAX_CAPTURE_SECONDS, (now - startedAt.current) / 1000));
        if (next.issue === null) {
          if (goodSince.current === null) goodSince.current = now;
          setSteadyMs(now - goodSince.current);
        } else { goodSince.current = null; setSteadyMs(0); }
      }
    }, 250);
  }

  function start() {
    if (phaseRef.current !== 'ready' || !stream.current || !video.current || video.current.readyState < 2) return;
    const attempt = generation.current;
    const chunks: Blob[] = [];
    let failed = false;
    try {
      const mime = ['video/mp4;codecs=avc1.42E01E', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find(t => MediaRecorder.isTypeSupported(t));
      const next = new MediaRecorder(stream.current, { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: 5000000 });
      recorder.current = next;
      next.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      next.onerror = () => {
        if (!live.current || attempt !== generation.current) return;
        failed = true; releaseCamera();
        if (live.current) { setError('Video recording failed. Try again, or upload a video.'); setPhase('error'); }
      };
      next.onstop = () => {
        if (!live.current || attempt !== generation.current || failed) return;
        const elapsed = (performance.now() - startedAt.current) / 1000;
        releaseCamera(); recorder.current = null;
        const blob = new Blob(chunks, { type: next.mimeType || mime || 'video/webm' });
        if (elapsed < MIN_CAPTURE_SECONDS || !blob.size) {
          setError(`The recording was too short or interrupted. Record at least ${MIN_CAPTURE_SECONDS} seconds, keeping the subject still.`); setPhase('error'); return;
        }
        const extension = blob.type.includes('mp4') ? 'mp4' : 'webm';
        const url = URL.createObjectURL(blob);
        saved.current = { url, blob, name: `guided-scan-${Date.now()}.${extension}` };
        setReviewUrl(url); setSeconds(Math.min(MAX_CAPTURE_SECONDS, elapsed)); setPhase('review');
      };
      next.start(1000);
      startedAt.current = performance.now(); goodSince.current = null;
      setSeconds(0); setSteadyMs(0); setInterrupted(false); setChecked(CAPTURE_VIEWS.map(() => false)); setAngle(0);
      phaseRef.current = 'recording'; setPhase('recording');
      finishTimer.current = setTimeout(() => finish(), MAX_CAPTURE_SECONDS * 1000);
    } catch (e) { releaseCamera(); setError(cameraError(e)); setPhase('error'); }
  }
  function finish(wasInterrupted = false) {
    if (phaseRef.current !== 'recording') return;
    phaseRef.current = 'stopping'; setPhase('stopping'); setInterrupted(wasInterrupted);
    if (finishTimer.current) clearTimeout(finishTimer.current); finishTimer.current = null;
    const current = recorder.current;
    if (current && current.state !== 'inactive') {
      current.stop(); releaseCamera();
      finishTimer.current = setTimeout(() => {
        if (!live.current || phaseRef.current !== 'stopping') return;
        generation.current++; releaseCamera(); recorder.current = null;
        setError('The browser did not finish saving. The camera has been released. Please record again.'); setPhase('error');
      }, 8000);
    } else { releaseCamera(); setError('No video was saved. Please try recording again.'); setPhase('error'); }
  }
  function cancel() {
    if ((phaseRef.current === 'recording' || saved.current) && !window.confirm('Discard this recording and close?')) return;
    generation.current++; releaseCamera(); discardSaved(); onCancel();
  }
  function retake() {
    if (saved.current && !window.confirm('Discard this recording and record again?')) return;
    discardSaved(); setChecked(CAPTURE_VIEWS.map(() => false)); setAngle(0); setSeconds(0); setPhase('intro');
  }
  function markAngle() {
    if (phaseRef.current !== 'recording' || steadyMs < 2000 || checked[angle]) return;
    const next = checked.map((value, i) => i === angle || value); setChecked(next);
    const remaining = next.findIndex(value => !value); if (remaining >= 0) setAngle(remaining);
    goodSince.current = null; setSteadyMs(0);
  }
  function useVideo() {
    if (!saved.current || handedOff.current) return;
    handedOff.current = true;
    const { url, blob, name } = saved.current;
    onComplete({ uri: url, file: blob, name, mime: blob.type });
  }
  const recording = phase === 'recording';
  const showCamera = ['ready', 'recording', 'stopping'].includes(phase);
  const guidance = quality?.message || 'Keep the teeth centred. Move in a slow, shallow arc.';
  const still = useReducedMotion();
  return <Modal visible animationType={still ? 'none' : 'slide'} onRequestClose={cancel}>
    <div className="guided-capture" style={styles.shell}>
      <style>{css}</style>
      <header style={styles.header}><div><h1 style={styles.title}>Guided recording</h1><p style={styles.muted}>Regular video · no depth sensor</p></div><button onClick={cancel} disabled={phase === 'stopping'}>Close</button></header>
      <main style={styles.main}>
        {(phase === 'intro' || phase === 'requesting' || phase === 'error') ? <section style={styles.intro}>
          <h2 style={styles.heading}>A slow sweep, from five angles</h2>
          <p>Keep the mouth still and teeth in the centre. Move the phone—not just its aim—in a small arc. Keep a comfortable distance and steady, diffuse lighting.</p>
          <ol style={{ paddingLeft: 22, lineHeight: 1.7 }}><li>Start directly in front.</li><li>Move a little to each side, then slightly above and below.</li><li>Hold each angle steady and mark it before moving on.</li></ol>
          <p style={styles.muted}>We check changes, brightness and sharpness in the camera image. We do not detect teeth or verify 3D surface coverage. No audio is recorded. Nothing uploads until you choose a build.</p>
          {!!error && <p role="alert" style={styles.error}>{error}</p>}
          <button className="primary" disabled={phase === 'requesting'} onClick={() => void enableCamera()}>{phase === 'requesting' ? 'Waiting for camera permission…' : 'Enable camera'}</button>
          <button onClick={onCancel}>Back to upload</button>
        </section> : <>
          <section style={styles.preview} aria-label={phase === 'review' ? 'Recording review' : 'Camera preview'}>
            {showCamera && <video ref={video} autoPlay muted playsInline onLoadedData={() => setCameraReady(true)} style={styles.video} aria-label="Live rear camera preview" />}
            {phase === 'review' && <video src={reviewUrl} controls playsInline style={styles.video} aria-label="Review your recording" />}
            {showCamera && <><div style={styles.previewTop}><span>{recording ? 'Recording' : phase === 'stopping' ? 'Saving video…' : 'Camera ready'}</span><span>{formatElapsed(seconds)} / {formatElapsed(MAX_CAPTURE_SECONDS)}</span></div><div style={styles.frame} aria-hidden="true" /><div style={styles.previewBottom}><strong>{CAPTURE_VIEWS[angle].label}</strong><span>{CAPTURE_VIEWS[angle].instruction}</span></div></>}
          </section>
          <section style={styles.assist}>
            {phase !== 'review' && <p role="status" aria-live="polite" style={{ ...styles.status, color: quality?.issue ? '#7a391d' : C.ink }}>{phase === 'stopping' ? 'Finishing recording…' : guidance}</p>}
            <div style={styles.checklistHeader}><h2 style={styles.heading}>Capture angles</h2><span>{complete} of {CAPTURE_VIEWS.length} marked</span></div>
            <p style={styles.muted}>Your angle checklist—not a measured 3D coverage map.</p>
            <div style={styles.angles}>{CAPTURE_VIEWS.map((view, index) => <button key={view.id} disabled={!recording} aria-pressed={angle === index} aria-label={`${view.label}, ${checked[index] ? 'marked' : 'not marked'}`} onClick={() => { setAngle(index); goodSince.current = null; setSteadyMs(0); }} style={{ ...styles.angle, background: checked[index] ? C.peach : C.surface, borderColor: angle === index ? C.ink : '#cfc1b5' }}>{checked[index] ? '✓ ' : ''}{view.label}</button>)}</div>
            {recording && <><p style={styles.muted}>{checked[angle] ? 'This angle is marked. Choose an unmarked angle to continue.' : steadyMs >= 2000 ? 'If you have held this angle, mark it and move to the next.' : 'Hold this angle steady for two seconds before marking it.'}</p><button onClick={markAngle} disabled={steadyMs < 2000 || checked[angle]}>Mark {CAPTURE_VIEWS[angle].label.toLowerCase()} angle</button></>}
            {phase === 'ready' && <p style={styles.muted}>Use the rear camera. Keep teeth within the guide; avoid digital zoom. Record {MIN_CAPTURE_SECONDS}–{MAX_CAPTURE_SECONDS} seconds.</p>}
            {phase === 'review' && <><p style={styles.status}>{complete === CAPTURE_VIEWS.length ? 'All five angles marked. Check the video before building.' : `${CAPTURE_VIEWS.length - complete} angles remain unmarked. A new recording with more views may reconstruct better.`}</p>{interrupted && <p role="status">Recording stopped when the camera or page was interrupted. Review it before continuing.</p>}<p style={styles.muted}>Marked angles do not guarantee usable depth. Look for sharp teeth, overlapping views and an unmoving mouth.</p></>}
          </section>
        </>}
      </main>
      {(phase === 'ready' || recording || phase === 'review') && <footer style={styles.actions}>{phase === 'ready' && <button className="primary" disabled={!cameraReady} onClick={start}>{cameraReady ? 'Start recording' : 'Preparing camera…'}</button>}{recording && <button className="primary" disabled={seconds < MIN_CAPTURE_SECONDS} onClick={() => finish()}>Finish recording{seconds < MIN_CAPTURE_SECONDS ? ` (${Math.max(0, Math.ceil(MIN_CAPTURE_SECONDS - seconds))}s)` : ''}</button>}{phase === 'review' && <><button className="primary" onClick={useVideo}>Use recording</button><button onClick={retake}>Record again</button></>}</footer>}
    </div>
  </Modal>;
}
const styles: Record<string, CSSProperties> = {
  shell: { height: '100dvh', display: 'flex', flexDirection: 'column', overflow: 'hidden', background: C.bg, color: C.ink, fontFamily: `${FONT[400]}, Outfit, sans-serif`, fontSize: 15, lineHeight: 1.45 },
  header: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, padding: 'max(12px, env(safe-area-inset-top)) max(16px, env(safe-area-inset-right)) 12px max(16px, env(safe-area-inset-left))', borderBottom: '1px solid #d6c9bd' },
  title: { margin: 0, fontSize: 20, fontWeight: 600 }, muted: { color: C.ink2, margin: '6px 0', fontSize: 14 },
  heading: { margin: '0 0 6px', fontSize: 17, fontWeight: 600 },
  main: { flex: 1, minHeight: 0, overflowY: 'auto', width: '100%', maxWidth: 860, margin: '0 auto', paddingBottom: 'max(20px, env(safe-area-inset-bottom))' },
  intro: { maxWidth: 600, padding: '28px 20px', display: 'grid', gap: 12 },
  error: { color: '#842c20', padding: 12, background: '#f5ddd2', borderRadius: 8 },
  preview: { position: 'relative', background: C.dark, height: 'min(40dvh, 400px)', minHeight: 220, overflow: 'hidden' },
  video: { width: '100%', height: '100%', objectFit: 'contain', display: 'block' },
  previewTop: { position: 'absolute', top: 10, left: 12, right: 12, display: 'flex', justifyContent: 'space-between', gap: 8, color: C.onDark, background: '#121110e8', padding: '6px 10px', borderRadius: 6, fontVariantNumeric: 'tabular-nums' },
  frame: { position: 'absolute', width: '62%', height: '38%', left: '19%', top: '31%', border: '2px solid #f6d8c3', borderRadius: 12, pointerEvents: 'none' },
  previewBottom: { position: 'absolute', bottom: 10, left: 12, right: 12, display: 'grid', gap: 2, background: '#121110ee', color: C.onDark, padding: '8px 12px', borderRadius: 6, fontSize: 14 },
  assist: { display: 'grid', gap: 8, padding: '12px 16px' },
  status: { margin: '0 0 4px', fontSize: 15, fontWeight: 600 },
  checklistHeader: { display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8, flexWrap: 'wrap' },
  angles: { display: 'flex', gap: 6, flexWrap: 'wrap' }, angle: { flex: '1 1 80px', padding: '8px 10px' },
  actions: { display: 'flex', flexShrink: 0, flexWrap: 'wrap', justifyContent: 'center', gap: 8, padding: '12px 16px max(12px, env(safe-area-inset-bottom))', background: C.bg, borderTop: '1px solid #d6c9bd' },
};
const css = `.guided-capture *{box-sizing:border-box}.guided-capture button{font:inherit;color:${C.ink};background:${C.surface};border:1px solid #cfc1b5;border-radius:8px;min-height:44px;padding:10px 16px;cursor:pointer}.guided-capture button.primary{background:${C.dark};color:${C.onDark};border-color:${C.dark}}.guided-capture button:disabled{opacity:.5;cursor:default}.guided-capture button:focus-visible{outline:3px solid #9a5023;outline-offset:2px}.guided-capture button:active:not(:disabled){opacity:.75}@media(prefers-reduced-motion:no-preference){.guided-capture button{transition:transform .2s cubic-bezier(.3,1.6,.5,1),background-color .18s,border-color .18s,opacity .18s}.guided-capture button:active:not(:disabled){transform:scale(.95)}.guided-capture main>section{animation:guided-in .45s cubic-bezier(.2,.8,.2,1) both}@keyframes guided-in{from{opacity:0;transform:translateY(16px)}}}@media(hover:hover){.guided-capture button:hover:not(:disabled){border-color:${C.ink}}}@media(max-height:540px) and (orientation:landscape){.guided-capture main{display:grid;grid-template-columns:1fr 1fr;max-width:1100px}.guided-capture section[aria-label="Camera preview"],.guided-capture section[aria-label="Recording review"]{height:calc(100dvh - 90px);position:sticky;top:0}.guided-capture main>section:first-child:last-child{grid-column:1/-1}}`;
