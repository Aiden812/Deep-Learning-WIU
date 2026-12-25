import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ActivityIndicator, StyleSheet, Text, View, useWindowDimensions } from 'react-native';
import { C, FONT, R, SHADOW } from '../theme';
import { pollRecon, startRecon, viewerUrl, type ReconMode, type ReconStatus, type VideoMedia, type ZipMedia } from '../recon';
import { Enter, Press } from './motion';
import { ReconSteps } from './ReconSteps';

export type ReconSectionProps = { apiBase: string; video: VideoMedia };
const NAMES: Record<ReconMode, { label: string; hint: string }> = {
  fast: { label: 'Fast', hint: 'A full model with findings placed on it, usually in under a minute.' },
  detailed: { label: 'Detailed', hint: 'The same with a little more of the fine shape. Takes 2 to 5 minutes.' },
  preview: { label: 'Preview', hint: 'A view made of 3D points. No surface or marked findings.' },
};
type Phase = 'choose' | 'upload' | 'work' | 'offline' | 'failed' | 'done';
export function Action({ label, onPress, primary = false, disabled = false }: { label: string; onPress: () => void; primary?: boolean; disabled?: boolean }) {
  return <Press accessibilityRole="button" disabled={disabled} accessibilityState={{ disabled }} onPress={onPress}
    style={({ pressed }) => [s.action, primary && s.primary, { opacity: disabled ? 0.55 : pressed ? 0.75 : 1 }]}>
    <Text style={[s.actionText, primary && s.onDark]}>{label}</Text>
  </Press>;
}

export function ReconPanel({ apiBase, video, capture, recording = false, bundle = null, viewer }: ReconSectionProps & {
  capture?: ReactNode; recording?: boolean; bundle?: ZipMedia | null; viewer: (url: string, height: number) => ReactNode;
}) {
  const [mode, setMode] = useState<ReconMode>('fast');
  const [phase, setPhase] = useState<Phase>('choose');
  const [status, setStatus] = useState<ReconStatus | null>(null);
  const [job, setJob] = useState('');
  const [error, setError] = useState('');
  const lock = useRef(false);
  const stop = useRef<() => void>(() => {});
  useEffect(() => () => stop.current(), []);
  const height = Math.min(520, Math.max(320, Math.round(useWindowDimensions().height * 0.62)));
  function watch(id: string) {
    setPhase('work');
    stop.current = pollRecon(apiBase, id, (st) => {
      setStatus(st);
      if (st.status === 'done') { setPhase('done'); lock.current = false; }
      if (st.status === 'failed') {
        setError(st.fallback_reason || st.error || 'The server could not reconstruct this capture. Try a slow sweep with overlapping views and steady lighting.');
        setPhase('failed'); lock.current = false;
      }
    }, (missing) => {
      setError(missing ? 'This job is no longer available on the server.' : 'The server is not responding. Your build may still be running.');
      setPhase(missing ? 'failed' : 'offline'); lock.current = false;
    });
  }
  async function build() {
    if (lock.current || recording) return;
    lock.current = true;
    const controller = new AbortController();
    stop.current = () => controller.abort();
    const timeout = setTimeout(() => controller.abort(), 180000);
    let disposed = false;
    stop.current = () => { disposed = true; controller.abort(); clearTimeout(timeout); };
    setPhase('upload'); setError(''); setStatus(null); setJob('');
    try {
      const id = await startRecon(apiBase, bundle ? null : video, bundle, mode, controller.signal);
      if (disposed) return;
      setJob(id); watch(id);
    } catch (e) {
      if (disposed) return;
      setError(controller.signal.aborted ? 'The upload timed out. Check your connection before trying again.' : e instanceof Error ? e.message : 'The upload failed. Check your connection.');
      setPhase('failed'); lock.current = false;
    } finally { clearTimeout(timeout); }
  }
  const preview = (status?.result?.mode ?? mode) === 'preview';
  const src = status?.result?.viewer_url ?? status?.viewer_url;
  const url = src?.startsWith('/recon-assets/') ? `${apiBase}${src}` : viewerUrl(apiBase, job);
  return <View style={s.card}>
    <Text accessibilityRole="header" style={s.title}>3D check</Text>
    {phase === 'choose' && <Enter style={s.phase}>
      {capture}
      {!recording && <>
        <Text style={s.body}>Choose how to build a 3D view. Your capture is sent to the server only when you build. A 3D preview is not a screening result.</Text>
        <View style={s.choices} accessibilityRole="radiogroup" accessibilityLabel="Reconstruction mode">
          {(['fast', 'detailed', 'preview'] as const).map((key) => <Press key={key} to={0.98} accessibilityRole="radio" accessibilityState={{ checked: key === mode }}
            style={({ pressed }) => [s.option, key === mode && s.selected, pressed && { opacity: 0.75 }]} onPress={() => setMode(key)}>
            <View style={[s.radio, key === mode && s.activeRadio]}>{key === mode && <View style={s.radioDot} />}</View>
            <View style={{ flex: 1 }}><Text style={s.label}>{NAMES[key].label}</Text>
              <Text style={s.small}>{NAMES[key].hint}</Text></View>
          </Press>)}
        </View>
        <Text style={s.small} numberOfLines={2}>Source: {bundle ? 'Recorded 3D scan' : video.name}</Text>
        <Action primary onPress={build} label={mode === 'preview' ? 'Build preview' : 'Build model'} />
      </>}
    </Enter>}
    {(phase === 'upload' || phase === 'work') && <Enter style={s.phase}>
      <View style={s.row}><ActivityIndicator size="small" color={C.check} /><Text accessibilityLiveRegion="polite" style={[s.label, {flex: 1}]}>
        {phase === 'upload' ? 'Sending capture to the 3D server…' : !status || status.status === 'queued' ? 'Waiting for the 3D server…' : mode === 'preview' ? 'Building preview…' : 'Building model…'}
      </Text></View>
      {!!status?.stages?.length && <ReconSteps stages={status.stages} overall={status.overall} />}
      {!status?.stages?.length && !!status?.message && <Text style={s.small}>{status.message}</Text>}
    </Enter>}
    {(phase === 'failed' || phase === 'offline') && <Enter style={s.phase}>
      <Text accessibilityRole="alert" style={s.body}>{error}</Text>
      {phase === 'offline' ? <Action label="Reconnect to this build" onPress={() => { if (!lock.current) { lock.current = true; watch(job); } }} />
        : <Action label="Back to build options" onPress={() => setPhase('choose')} />}
    </Enter>}
    {phase === 'done' && <Enter style={s.phase}>
      <Text style={s.label}>{preview ? 'Point cloud preview' : '3D model'}</Text>
      <Text style={s.body}>{preview ? `${status?.result?.point_count ? status.result.point_count.toLocaleString() + ' points. ' : ''}Gaps are expected. This preview does not mark screening findings.` : 'Drag to rotate and pinch or scroll to zoom. Markers, when available, are approximate.'}</Text>
      {viewer(url, height)}
      {preview && <Action label="Choose a full build" onPress={() => { setMode('fast'); setPhase('choose'); }} />}
    </Enter>}
  </View>;
}
export const s = StyleSheet.create({
  card: { marginTop: 18, padding: 18, gap: 12, borderRadius: R.md, backgroundColor: C.surface, boxShadow: SHADOW.raiseSm, minWidth: 0 },
  phase: { gap: 12 },
  title: { fontFamily: FONT[600], fontSize: 18, color: C.ink },
  label: { fontFamily: FONT[600], fontSize: 15, color: C.ink },
  body: { fontFamily: FONT[400], fontSize: 15, lineHeight: 21, color: C.ink2, maxWidth: 640 },
  small: { fontFamily: FONT[400], fontSize: 14, lineHeight: 20, color: C.ink2 },
  row: { flexDirection: 'row', gap: 10, alignItems: 'center' },
  choices: { gap: 6, maxWidth: 640 },
  option: { flexDirection: 'row', alignItems: 'center', gap: 12, padding: 12, borderWidth: 1, borderColor: C.surface2, borderRadius: R.sm },
  selected: { borderColor: C.ink2, backgroundColor: C.surface2 },
  radio: { width: 18, height: 18, borderWidth: 1, borderColor: C.ink3, borderRadius: 9, alignItems: 'center', justifyContent: 'center' },
  activeRadio: { borderColor: C.ink }, radioDot: { width: 10, height: 10, borderRadius: 5, backgroundColor: C.ink },
  action: { alignSelf: 'flex-start', minHeight: 44, justifyContent: 'center', paddingHorizontal: 14, borderRadius: R.sm, backgroundColor: C.surface2 },
  primary: { backgroundColor: C.dark }, actionText: { fontFamily: FONT[600], fontSize: 15, color: C.ink }, onDark: { color: C.onDark },
});
