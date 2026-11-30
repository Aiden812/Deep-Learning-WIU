import { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, AppState, Modal, Pressable, ScrollView, StyleSheet, Text, View, useWindowDimensions } from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { DeviceMotion } from 'expo-sensors';
import { VideoView, useVideoPlayer } from 'expo-video';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import type { EventSubscription } from 'expo-modules-core';

import {
  CAPTURE_VIEWS,
  MAX_CAPTURE_SECONDS,
  MIN_CAPTURE_SECONDS,
  formatElapsed,
  guidanceForMotion,
} from '../captureGuidance';
import type { GuidedCaptureProps } from '../guidedCapture';
import { C, FONT, R } from '../theme';

type Phase = 'intro' | 'requesting' | 'ready' | 'recording' | 'stopping' | 'review' | 'error';
type GyroMode = 'pending' | 'gyro' | 'none';

const STEADY_MS_REQUIRED = 2000;
const GYRO_SAMPLE_MS = 100;
const GYRO_FRESH_MS = 750;
const TICK_MS = 250;
const ISSUE_COLOR = '#f2ae84';
const GYRO_GUIDANCE_DEFAULT = 'Keep the teeth centred. Move in a slow, shallow arc.';
const MANUAL_HOLD_COPY = 'No motion reading; time your hold and confirm this angle yourself';

const VIEW_ORDER = Array.from({ length: CAPTURE_VIEWS.length }, (_, i) => CAPTURE_VIEWS[i]!.id);
const NO_MARKS: Record<string, boolean> = Object.fromEntries(VIEW_ORDER.map((id) => [id, false]));

function discardPrompt(title: string, onConfirm: () => void) {
  Alert.alert(title, 'The recorded clip will be thrown away.', [
    { text: 'Keep it', style: 'cancel' },
    { text: 'Discard', style: 'destructive', onPress: onConfirm },
  ]);
}

function ReviewVideo({ uri }: { uri: string }) {
  const player = useVideoPlayer(uri, (p) => {
    p.loop = false;
    p.muted = true;
  });
  return <VideoView player={player} style={StyleSheet.absoluteFill} contentFit="contain" nativeControls />;
}

export default function GuidedCapture({ onComplete, onCancel }: GuidedCaptureProps) {
  const insets = useSafeAreaInsets();
  const { height } = useWindowDimensions();
  const previewHeight = Math.min(300, Math.max(140, (height - insets.top - insets.bottom) * 0.34));
  const [, requestPermission] = useCameraPermissions();

  const [phase, setPhase] = useState<Phase>('intro');
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [steadyMs, setSteadyMs] = useState(0);
  const [angle, setAngle] = useState(0);
  const [checked, setChecked] = useState<Record<string, boolean>>(NO_MARKS);
  const [gyroMode, setGyroMode] = useState<GyroMode>('pending');
  const [gyroMsg, setGyroMsg] = useState<string | null>(null);
  const [gyroIssue, setGyroIssue] = useState(false);
  const [videoUri, setVideoUri] = useState<string | null>(null);
  const [interrupted, setInterrupted] = useState(false);
  const [errText, setErrText] = useState('');

  const cameraRef = useRef<CameraView | null>(null);
  const recordStartRef = useRef(0);
  const tickRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const stopTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sensorSub = useRef<EventSubscription | null>(null);
  const steadySinceRef = useRef<number | null>(null);
  const gyroFastRef = useRef(false);
  // null = pending (no verdict yet — never treated as validated), true = fresh
  // finite rotationRate samples, false = no reading (absent sensor, null or
  // non-finite rate). Steadiness may only accrue in true (sensor-verified) or
  // false (explicit manual hold) modes, never while pending.
  const gyroKnownRef = useRef<boolean | null>(null);
  const lastSampleAtRef = useRef(0);
  const handedOffRef = useRef(false);
  const phaseRef = useRef<Phase>('intro');
  const cameraReadyRef = useRef(false);
  const videoUriRef = useRef<string | null>(null);
  const mountedRef = useRef(true);
  // Generations invalidate every in-flight async continuation: genRef covers
  // lifecycle (permission prompt, background→intro, cancel, unmount),
  // recordGenRef covers recordAsync sessions, sensorGenRef covers the
  // async availability check + subscription.
  const genRef = useRef(0);
  const recordGenRef = useRef(0);
  const sensorGenRef = useRef(0);

  useEffect(() => {
    phaseRef.current = phase;
  }, [phase]);

  const cameraActive = phase === 'ready' || phase === 'recording' || phase === 'stopping';

  const alive = useCallback(
    (g: number) => mountedRef.current && g === genRef.current,
    [],
  );

  const detachSensor = useCallback(() => {
    sensorGenRef.current++; // also invalidates an in-flight availability check
    if (sensorSub.current) {
      sensorSub.current.remove();
      sensorSub.current = null;
    }
  }, []);

  const clearTick = useCallback(() => {
    if (stopTimeoutRef.current) { clearTimeout(stopTimeoutRef.current); stopTimeoutRef.current = null; }
    if (tickRef.current) {
      clearInterval(tickRef.current);
      tickRef.current = null;
    }
  }, []);

  const invalidateAll = useCallback(() => {
    genRef.current++;
    recordGenRef.current++;
    sensorGenRef.current++;
    clearTick();
    detachSensor();
  }, [clearTick, detachSensor]);

  // Unmount: no late setState — record/permission/sensor continuations all
  // check mountedRef + generations.
  useEffect(
    () => { mountedRef.current = true; return () => {
      mountedRef.current = false;
      invalidateAll();
      try {
        cameraRef.current?.stopRecording();
      } catch {
        // camera already gone
      }
    }; },
    [invalidateAll],
  );

  const stopCameraTo = useCallback(
    (next: Phase) => {
      invalidateAll();
      cameraReadyRef.current = false;
      setCameraReady(false);
      phaseRef.current = next;
      setPhase(next);
    },
    [invalidateAll],
  );

  // Backgrounding: a recording is finished (interrupted); anything still
  // waiting on permission or a live preview releases the camera and returns
  // to the intro, invalidating the pending permission resolution so it can
  // never setPhase('ready') after the camera is gone.
  useEffect(() => {
    const sub = AppState.addEventListener('change', (s) => {
      if (s === 'active') return;
      const p = phaseRef.current;
      if (p === 'recording') {
        finishRef.current(true);
      } else if (p === 'requesting' || p === 'ready') {
        stopCameraTo('intro');
      }
    });
    return () => sub.remove();
  }, [stopCameraTo]);

  const finish = useCallback(
    (wasInterrupted: boolean) => {
      if (phaseRef.current !== 'recording') return;
      phaseRef.current = 'stopping';
      setPhase('stopping');
      clearTick();
      detachSensor();
      setInterrupted(wasInterrupted);
      stopTimeoutRef.current = setTimeout(() => {
        if (!mountedRef.current || phaseRef.current !== 'stopping') return;
        invalidateAll(); phaseRef.current = 'error';
        setErrText('The camera did not finish saving. It has been released. Please record again.'); setPhase('error');
      }, 8000);
      try {
        cameraRef.current?.stopRecording();
      } catch {
        // recording already ended natively (maxDuration) — resolution will land
      }
    },
    [clearTick, detachSensor, invalidateAll],
  );
  const finishRef = useRef(finish);
  useEffect(() => {
    finishRef.current = finish;
  }, [finish]);

  // Device-motion warning. Only real finite rotationRate samples count as a
  // reading; absence/pending never validates a hold, and no rate is fabricated.
  const attachSensor = useCallback(async (g: number) => {
    const sess = ++sensorGenRef.current;
    gyroFastRef.current = false;
    lastSampleAtRef.current = 0;
    gyroKnownRef.current = null;
    setGyroMode('pending');
    setGyroMsg(null);
    setGyroIssue(false);
    steadySinceRef.current = null;
    try {
      const available = await DeviceMotion.isAvailableAsync();
      if (!alive(g) || sess !== sensorGenRef.current || phaseRef.current !== 'recording') return;
      if (!available) {
        gyroKnownRef.current = false;
        setGyroMode('none');
        setGyroMsg(guidanceForMotion(null).message);
        setGyroIssue(true);
        return;
      }
      DeviceMotion.setUpdateInterval(GYRO_SAMPLE_MS);
      sensorSub.current = DeviceMotion.addListener((m) => {
        if (!mountedRef.current || sess !== sensorGenRef.current) return;
        const rr = m.rotationRate;
        const rate = rr
          ? Math.sqrt(rr.alpha * rr.alpha + rr.beta * rr.beta + rr.gamma * rr.gamma)
          : Number.NaN;
        if (!Number.isFinite(rate)) {
          // null rate or non-finite values: no reading, and a hold must not
          // silently accrue as sensor-verified — tick restarts it manually.
          if (gyroKnownRef.current !== false) {
            gyroKnownRef.current = false;
            steadySinceRef.current = null;
            setGyroMode('none');
          }
          gyroFastRef.current = false;
          const gd = guidanceForMotion(null);
          setGyroMsg((prev) => (prev === gd.message ? prev : gd.message));
          setGyroIssue(true);
          return;
        }
        lastSampleAtRef.current = Date.now();
        if (gyroKnownRef.current !== true) {
          // A fresh finite sample restores sensor mode after any null gap.
          gyroKnownRef.current = true;
          steadySinceRef.current = null;
          setGyroMode('gyro');
        }
        const gd = guidanceForMotion(rate);
        const fast = gd.issue === 'motion';
        gyroFastRef.current = fast;
        if (fast) { steadySinceRef.current = null; setSteadyMs(0); }
        setGyroMsg((prev) => (prev === gd.message ? prev : gd.message));
        setGyroIssue((prev) => (prev === fast ? prev : fast));
      });
    } catch {
      if (!alive(g) || sess !== sensorGenRef.current) return;
      gyroKnownRef.current = false;
      setGyroMode('none');
      setGyroMsg(guidanceForMotion(null).message);
      setGyroIssue(true);
    }
  }, [alive]);

  const resetContent = useCallback(() => {
    setVideoUri(null);
    videoUriRef.current = null;
    setSeconds(0);
    setSteadyMs(0);
    setChecked(NO_MARKS);
    setAngle(0);
    setGyroMode('pending');
    setGyroMsg(null);
    setGyroIssue(false);
    setInterrupted(false);
    setErrText('');
    setCameraError(null);
    gyroKnownRef.current = null;
    gyroFastRef.current = false;
    lastSampleAtRef.current = 0;
    steadySinceRef.current = null;
    handedOffRef.current = false;
  }, []);

  const start = useCallback(() => {
    if (phaseRef.current !== 'ready' || !cameraReadyRef.current) return;
    const cam = cameraRef.current;
    if (!cam) return;
    const g = genRef.current;
    const sess = ++recordGenRef.current; // supersedes any previous record session
    resetContent();
    recordStartRef.current = Date.now();
    phaseRef.current = 'recording';
    setPhase('recording');
    void attachSensor(g);
    try {
      cam
        .recordAsync({ maxDuration: MAX_CAPTURE_SECONDS })
        .then((res) => ({ res }))
        .catch(() => ({ res: undefined as { uri: string } | undefined }))
        .then((box) => {
          if (!box) return;
          // Synchronous throw and rejections both land here; a stale session
          // (retake/cancel/background/unmount) never stops or overwrites the
          // new one.
          if (!alive(g) || sess !== recordGenRef.current) return;
          const elapsed = (Date.now() - recordStartRef.current) / 1000;
          clearTick();
          detachSensor();
          if (!box.res?.uri || elapsed < MIN_CAPTURE_SECONDS) {
            setErrText(
              'The recording was too short or interrupted. Record at least 8 seconds, keeping the subject still.',
            );
            phaseRef.current = 'error';
            setPhase('error');
            return;
          }
          setVideoUri(box.res.uri);
          videoUriRef.current = box.res.uri;
          phaseRef.current = 'review';
          setPhase('review');
        });
    } catch {
      // recordAsync rejected/returned synchronously without a session.
      clearTick();
      detachSensor();
      setErrText(
        'The recording could not be started. Check the camera preview and try again.',
      );
      phaseRef.current = 'error';
      setPhase('error');
      return;
    }
    tickRef.current = setInterval(() => {
      const now = Date.now();
      const s = Math.min(MAX_CAPTURE_SECONDS, (now - recordStartRef.current) / 1000);
      setSeconds(s);
      if ((gyroKnownRef.current === null && now - recordStartRef.current > 1500) || (gyroKnownRef.current === true && now - lastSampleAtRef.current > GYRO_FRESH_MS)) {
        gyroKnownRef.current = false; steadySinceRef.current = null;
        setGyroMode('none'); setGyroMsg(guidanceForMotion(null).message); setGyroIssue(true);
      }
      const known = gyroKnownRef.current;
      if (known === true) {
        // Sensor-verified hold: requires a finite sample within GYRO_FRESH_MS
        // and no fast-motion flag. Stale samples reset the hold — no verdict.
        const fresh = now - lastSampleAtRef.current <= GYRO_FRESH_MS;
        if (fresh && !gyroFastRef.current) {
          if (steadySinceRef.current == null) steadySinceRef.current = now;
        } else {
          steadySinceRef.current = null;
        }
      } else if (known === false) {
        // No reading at all: explicit manual hold timing (copy says so).
        if (steadySinceRef.current == null) steadySinceRef.current = now;
      } else {
        steadySinceRef.current = null; // pending: no steadiness accrues
      }
      setSteadyMs(steadySinceRef.current == null ? 0 : now - steadySinceRef.current);
      if (s >= MAX_CAPTURE_SECONDS) finish(false);
    }, TICK_MS);
  }, [alive, attachSensor, clearTick, detachSensor, finish, resetContent]);

  const retake = useCallback(() => {
    const go = () => {
      genRef.current++; // old preview callbacks belong to the discarded take
      recordGenRef.current++; // an unresolved old take can no longer overwrite
      sensorGenRef.current++;
      clearTick();
      detachSensor();
      try {
        cameraRef.current?.stopRecording();
      } catch {
        // not recording
      }
      resetContent();
      setCameraReady(false);
      cameraReadyRef.current = false;
      phaseRef.current = 'ready';
      setPhase('ready');
    };
    if (videoUriRef.current != null || phaseRef.current === 'recording') {
      discardPrompt('Discard this recording and record again?', go);
    } else {
      go();
    }
  }, [clearTick, detachSensor, resetContent]);

  const cancel = useCallback(() => {
    if (phaseRef.current === 'stopping') return;
    const hasContent = phaseRef.current === 'recording' || videoUriRef.current != null;
    const release = () => {
      invalidateAll();
      phaseRef.current = 'intro';
      try {
        cameraRef.current?.stopRecording();
      } catch {
        // already stopped
      }
      onCancel();
    };
    if (hasContent) {
      discardPrompt('Discard this recording and close?', release);
    } else {
      release();
    }
  }, [invalidateAll, onCancel]);

  const selectAngle = useCallback((i: number) => {
    if (phaseRef.current !== 'recording') return;
    setAngle(i);
    steadySinceRef.current = null;
    setSteadyMs(0);
  }, []);

  const currentId = CAPTURE_VIEWS[angle]!.id;
  const currentMarked = checked[currentId] === true;

  const markAngle = useCallback(() => {
    if (phaseRef.current !== 'recording') return;
    const holdMs = steadySinceRef.current == null ? 0 : Date.now() - steadySinceRef.current;
    const id = CAPTURE_VIEWS[angle]!.id;
    if (holdMs < STEADY_MS_REQUIRED || checked[id]) return;
    const nextChecked: Record<string, boolean> = { ...checked, [id]: true };
    setChecked(nextChecked);
    const nextIndex = CAPTURE_VIEWS.findIndex((v) => !nextChecked[v.id]);
    if (nextIndex >= 0) setAngle(nextIndex);
    steadySinceRef.current = null;
    setSteadyMs(0);
  }, [angle, checked]);

  const useRecording = useCallback(() => {
    const uri = videoUriRef.current;
    if (!uri || handedOffRef.current || phaseRef.current !== 'review') return;
    handedOffRef.current = true;
    onComplete({
      uri,
      name: `guided-scan-${new Date().toISOString().replace(/[:.]/g, '-')}.mp4`,
      mime: 'video/mp4',
    });
  }, [onComplete]);

  const enableCamera = useCallback(async () => {
    if (phaseRef.current !== 'intro' && phaseRef.current !== 'error') return;
    const g = ++genRef.current;
    phaseRef.current = 'requesting';
    setPhase('requesting');
    try {
      const res = await requestPermission();
      // If the app was backgrounded or cancelled mid-prompt the generation is
      // stale: never re-arm the camera from a late resolution.
      if (!alive(g)) return;
      if (res.granted) {
        phaseRef.current = 'ready';
        setPhase('ready');
      } else {
        setErrText(
          'Camera permission is needed to record. Allow it in system Settings, then reopen Guided recording.',
        );
        phaseRef.current = 'error';
        setPhase('error');
      }
    } catch {
      if (!alive(g)) return;
      setErrText('The camera could not be started. Close and reopen Guided recording.');
      phaseRef.current = 'error';
      setPhase('error');
    }
  }, [alive, requestPermission]);

  const markedCount = VIEW_ORDER.reduce((n, id) => n + (checked[id] ? 1 : 0), 0);
  const complete = markedCount === CAPTURE_VIEWS.length;
  const remaining = CAPTURE_VIEWS.length - markedCount;
  const secondsLeftToMin = Math.max(0, Math.ceil(MIN_CAPTURE_SECONDS - seconds));
  const canMark = phase === 'recording' && steadyMs >= STEADY_MS_REQUIRED && !currentMarked;
  const cameraGeneration = genRef.current;

  return (
    <Modal visible onRequestClose={cancel} animationType="slide" statusBarTranslucent>
      <View style={[styles.root, { paddingTop: insets.top, paddingBottom: insets.bottom }]}>
        <View style={styles.header}>
          <View style={{ flex: 1 }}>
            <Text style={styles.title}>Guided recording</Text>
            <Text style={styles.subtitle}>Regular video · no depth sensor</Text>
          </View>
          <Pressable
            onPress={cancel}
            disabled={phase === 'stopping'}
            hitSlop={12}
            style={({ pressed }) => [styles.closeBtn, pressed && styles.pressed, phase === 'stopping' && styles.dimmed]}
            accessibilityRole="button"
            accessibilityLabel="Close guided recording"
          >
            <Text style={styles.closeText}>Close</Text>
          </Pressable>
        </View>

        {cameraActive && (
          <View style={[styles.previewWrap, { height: previewHeight }]}>
            <CameraView
              ref={(r) => {
                cameraRef.current = r;
              }}
              style={StyleSheet.absoluteFill}
              facing="back"
              mode="video"
              mute
              videoQuality="720p"
              onCameraReady={() => {
                if (!alive(cameraGeneration) || !['ready', 'recording', 'stopping'].includes(phaseRef.current)) return;
                cameraReadyRef.current = true;
                setCameraReady(true);
              }}
              onMountError={(e) => {
                if (!alive(cameraGeneration) || !['ready', 'recording', 'stopping'].includes(phaseRef.current)) return;
                cameraReadyRef.current = false;
                setCameraReady(false);
                const msg = e?.message ?? 'The camera could not start.';
                if (phaseRef.current === 'ready') {
                  // An unusable camera must not stay live on the ready screen.
                  stopCameraTo('error');
                  setErrText(`${msg} The camera was released. Reopen Guided recording to try again.`);
                } else {
                  setCameraError(msg);
                }
              }}
            />
            <View style={styles.overlayTop} pointerEvents="none">
              <Text style={styles.overlayStatus}>
                {phase === 'recording'
                  ? 'Recording'
                  : phase === 'stopping'
                    ? 'Saving video…'
                    : cameraError
                      ? 'Camera error'
                      : cameraReady
                        ? 'Camera ready'
                        : 'Starting camera…'}
              </Text>
              <Text style={styles.overlayTime}>
                {formatElapsed(seconds)} / {formatElapsed(MAX_CAPTURE_SECONDS)}
              </Text>
            </View>
            <View style={styles.frameGuide} pointerEvents="none" />
            <View style={styles.overlayBottom} pointerEvents="none">
              <Text style={styles.overlayLabel}>{CAPTURE_VIEWS[angle]!.label}</Text>
              <Text style={styles.overlayInstruction}>{CAPTURE_VIEWS[angle]!.instruction}</Text>
            </View>
          </View>
        )}

        <ScrollView style={styles.panel} contentContainerStyle={styles.panelContent}>
          {phase === 'intro' && (
            <>
              <Text style={styles.h2}>A slow sweep, from five angles</Text>
              <Text style={styles.body}>
                Keep the mouth still and teeth in the centre. Move the phone—not just its aim—in a
                small arc. Keep a comfortable distance and steady, diffuse lighting.
              </Text>
              <Text style={styles.body}>
                • Start in front{'\n'}• Move to each side, then slightly above and below{'\n'}• Hold
                each angle steady and mark it before moving on
              </Text>
              <Text style={styles.note}>
                We report steadiness from the motion sensor only. We do not detect teeth or verify
                3D surface coverage. No audio is recorded. Nothing uploads until you choose a
                build.
              </Text>
            </>
          )}

          {phase === 'ready' && (
            <Text style={styles.body}>
              Use the rear camera. Keep teeth within the guide; avoid digital zoom. Record{' '}
              {MIN_CAPTURE_SECONDS}–{MAX_CAPTURE_SECONDS} seconds.
            </Text>
          )}

          {cameraError != null && phase !== 'error' && (
            <Text style={[styles.body, { color: ISSUE_COLOR }]}>
              {cameraError} — try closing and reopening Guided recording.
            </Text>
          )}

          {phase === 'error' && <Text style={[styles.body, { color: ISSUE_COLOR }]}>{errText}</Text>}

          {(phase === 'recording' || phase === 'stopping') && (
            <>
              <View style={styles.statusRow} accessibilityLiveRegion="polite">
                <Text style={[styles.statusText, gyroIssue && { color: ISSUE_COLOR }]}>
                  {phase === 'stopping' ? 'Finishing recording…' : gyroMsg ?? GYRO_GUIDANCE_DEFAULT}
                </Text>
              </View>
            </>
          )}

          {(phase === 'recording' || phase === 'stopping' || phase === 'review') && (
            <>
              <View style={styles.checklistHeader}>
                <Text style={styles.h3}>Capture angles</Text>
                <Text style={styles.countText}>
                  {markedCount} of {CAPTURE_VIEWS.length} marked
                </Text>
              </View>
              <Text style={styles.muted}>Your angle checklist—not a measured 3D coverage map.</Text>

              <View style={styles.angleGrid}>
                {CAPTURE_VIEWS.map((v, i) => {
                  const isMarked = checked[v.id] === true;
                  const isCurrent = phase === 'recording' && i === angle;
                  return (
                    <Pressable
                      key={v.id}
                      onPress={() => selectAngle(i)}
                      onLongPress={i === angle ? markAngle : undefined}
                      disabled={phase !== 'recording'}
                      hitSlop={6}
                      style={({ pressed }) => [
                        styles.angleBtn,
                        isCurrent && styles.angleCurrent,
                        isMarked && styles.angleMarked,
                        pressed && styles.pressed,
                        phase !== 'recording' && styles.dimmed,
                      ]}
                      accessibilityRole="button"
                      accessibilityState={{ selected: isCurrent, disabled: phase !== 'recording' }}
                    >
                      <Text style={[styles.angleText, isMarked && styles.angleTextMarked]}>
                        {isMarked ? '✓ ' : ''}
                        {v.label}
                      </Text>
                    </Pressable>
                  );
                })}
              </View>

              {phase === 'recording' && !currentMarked && gyroMode === 'none' && (
                <Text style={styles.steadyText}>{MANUAL_HOLD_COPY}</Text>
              )}
              {phase === 'recording' && !currentMarked && gyroMode !== 'none' && (
                <Text style={styles.steadyText}>
                  {steadyMs >= STEADY_MS_REQUIRED
                    ? 'If you have held this angle, mark it and move to the next.'
                    : 'Hold this angle steady for two seconds before marking it.'}
                </Text>
              )}
              {phase === 'recording' && currentMarked && (
                <Text style={styles.steadyText}>
                  This angle is marked. Choose an unmarked angle to continue.
                </Text>
              )}
              {phase === 'recording' && (
                <Pressable
                  onPress={markAngle}
                  disabled={!canMark}
                  style={({ pressed }) => [
                    styles.secondaryBtn,
                    !canMark && styles.dimmed,
                    pressed && canMark && styles.pressed,
                  ]}
                  accessibilityRole="button"
                >
                  <Text style={styles.secondaryText}>Mark {CAPTURE_VIEWS[angle]!.label} angle</Text>
                </Pressable>
              )}
            </>
          )}

          {phase === 'review' && (
            <>
              <Text style={styles.body}>
                {complete
                  ? 'All five angles marked. Check the video before building.'
                  : `${remaining} angle${remaining === 1 ? '' : 's'} remain unmarked. A new recording with more views may reconstruct better.`}
              </Text>
              {interrupted && (
                <Text style={[styles.body, { color: ISSUE_COLOR }]}>
                  Recording stopped when the camera or app was interrupted. Review it before
                  continuing.
                </Text>
              )}
              <Text style={styles.note}>
                Marked angles do not guarantee usable depth. Look for sharp teeth, overlapping
                views and an unmoving mouth.
              </Text>
            </>
          )}
        </ScrollView>

        {phase === 'review' && videoUri != null && (
          <View style={[styles.reviewBox, { height: Math.min(220, previewHeight) }]}>
            <ReviewVideo uri={videoUri} />
          </View>
        )}

        <View style={styles.actions}>
          {phase === 'intro' && (
            <Pressable
              onPress={() => void enableCamera()}
              style={({ pressed }) => [styles.primaryBtn, pressed && styles.pressed]}
              accessibilityRole="button"
            >
              <Text style={styles.primaryText}>Enable camera</Text>
            </Pressable>
          )}
          {phase === 'requesting' && (
            <Pressable style={[styles.primaryBtn, styles.dimmed]}>
              <Text style={styles.primaryText}>Waiting for camera permission…</Text>
            </Pressable>
          )}
          {(phase === 'intro' || phase === 'error') && (
            <Pressable
              onPress={cancel}
              style={({ pressed }) => [styles.secondaryBtn, pressed && styles.pressed]}
              accessibilityRole="button"
            >
              <Text style={styles.secondaryText}>Back to upload</Text>
            </Pressable>
          )}
          {phase === 'ready' && (
            <Pressable
              onPress={start}
              disabled={!cameraReady}
              style={({ pressed }) => [
                styles.primaryBtn,
                !cameraReady && styles.dimmed,
                pressed && cameraReady && styles.pressed,
              ]}
              accessibilityRole="button"
            >
              <Text style={styles.primaryText}>Start recording</Text>
            </Pressable>
          )}
          {phase === 'recording' && (
            <Pressable
              onPress={() => finish(false)}
              disabled={seconds < MIN_CAPTURE_SECONDS}
              style={({ pressed }) => [
                styles.primaryBtn,
                seconds < MIN_CAPTURE_SECONDS && styles.dimmed,
                pressed && styles.pressed,
              ]}
              accessibilityRole="button"
            >
              <Text style={styles.primaryText}>
                {seconds < MIN_CAPTURE_SECONDS
                  ? `Finish recording (${secondsLeftToMin}s)`
                  : 'Finish recording'}
              </Text>
            </Pressable>
          )}
          {phase === 'stopping' && (
            <Pressable style={[styles.primaryBtn, styles.dimmed]}>
              <Text style={styles.primaryText}>Finishing recording…</Text>
            </Pressable>
          )}
          {phase === 'review' && (
            <>
              <Pressable
                onPress={useRecording}
                style={({ pressed }) => [styles.primaryBtn, pressed && styles.pressed]}
                accessibilityRole="button"
              >
                <Text style={styles.primaryText}>Use recording</Text>
              </Pressable>
              <Pressable
                onPress={retake}
                style={({ pressed }) => [styles.secondaryBtn, pressed && styles.pressed]}
                accessibilityRole="button"
              >
                <Text style={styles.secondaryText}>Record again</Text>
              </Pressable>
            </>
          )}
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.dark },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingVertical: 12,
  },
  title: { color: C.onDark, fontFamily: FONT[600], fontSize: 18 },
  subtitle: { color: C.onDark2, fontFamily: FONT[400], fontSize: 12, marginTop: 2 },
  closeBtn: {
    minWidth: 44,
    minHeight: 44,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 12,
    borderRadius: R.sm,
    borderWidth: 1,
    borderColor: C.dark3,
  },
  closeText: { color: C.onDark, fontFamily: FONT[500], fontSize: 14 },
  previewWrap: { height: 300, marginHorizontal: 16, borderRadius: R.md, overflow: 'hidden' },
  overlayTop: {
    position: 'absolute',
    top: 10,
    left: 12,
    right: 12,
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  overlayStatus: { color: C.onDark, fontFamily: FONT[500], fontSize: 13, textShadowColor: '#000', textShadowRadius: 4 },
  overlayTime: { color: C.onDark, fontFamily: FONT[400], fontSize: 13, textShadowColor: '#000', textShadowRadius: 4 },
  frameGuide: {
    position: 'absolute',
    alignSelf: 'center',
    top: '18%',
    width: '62%',
    height: '58%',
    borderWidth: 2,
    borderColor: 'rgba(246,216,195,0.75)',
    borderRadius: R.md,
  },
  overlayBottom: { position: 'absolute', left: 14, right: 14, bottom: 10 },
  overlayLabel: { color: C.peach, fontFamily: FONT[600], fontSize: 14, textShadowColor: '#000', textShadowRadius: 4 },
  overlayInstruction: {
    color: C.onDark,
    fontFamily: FONT[400],
    fontSize: 12,
    marginTop: 2,
    textShadowColor: '#000',
    textShadowRadius: 4,
  },
  panel: { flex: 1 },
  panelContent: { padding: 20, gap: 12 },
  h2: { color: C.onDark, fontFamily: FONT[600], fontSize: 20 },
  h3: { color: C.onDark, fontFamily: FONT[600], fontSize: 15 },
  body: { color: C.onDark, fontFamily: FONT[400], fontSize: 14, lineHeight: 20 },
  note: { color: C.onDark2, fontFamily: FONT[300], fontSize: 12, lineHeight: 17 },
  muted: { color: C.onDark2, fontFamily: FONT[300], fontSize: 12 },
  statusRow: { minHeight: 44, justifyContent: 'center' },
  statusText: { color: C.onDark, fontFamily: FONT[500], fontSize: 14 },
  checklistHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'baseline' },
  countText: { color: C.onDark2, fontFamily: FONT[400], fontSize: 13 },
  angleGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  angleBtn: {
    flexGrow: 1,
    flexBasis: '28%',
    minWidth: 90,
    minHeight: 44,
    borderRadius: R.sm,
    borderWidth: 1,
    borderColor: C.dark3,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 10,
  },
  angleCurrent: { borderColor: C.onDark },
  angleMarked: { backgroundColor: C.peach },
  angleText: { color: C.onDark, fontFamily: FONT[500], fontSize: 13 },
  angleTextMarked: { color: C.ink },
  steadyText: { color: C.onDark2, fontFamily: FONT[400], fontSize: 13 },
  reviewBox: {
    height: 220,
    marginHorizontal: 16,
    borderRadius: R.md,
    overflow: 'hidden',
    backgroundColor: C.dark2,
  },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: 10, padding: 16 },
  primaryBtn: {
    flexGrow: 1,
    minHeight: 48,
    borderRadius: R.sm,
    backgroundColor: C.peach,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 16,
  },
  primaryText: { color: C.ink, fontFamily: FONT[600], fontSize: 15 },
  secondaryBtn: {
    flexGrow: 1,
    minHeight: 48,
    borderRadius: R.sm,
    borderWidth: 1,
    borderColor: C.dark3,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 16,
  },
  secondaryText: { color: C.onDark, fontFamily: FONT[500], fontSize: 15 },
  pressed: { opacity: 0.85 },
  dimmed: { opacity: 0.45 },
});
