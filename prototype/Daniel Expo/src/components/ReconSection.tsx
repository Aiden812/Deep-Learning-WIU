import { useEffect, useRef, useState } from 'react';
import { Linking, Text, View } from 'react-native';
import WebView from 'react-native-webview';
import { hasMouthLidar, lidarCapability, onRecordProgress, recordMouth, stopRecording } from '../mouthlidar';
import type { ZipMedia } from '../recon';
import { R } from '../theme';
import { Action, ReconPanel, s, type ReconSectionProps } from './ReconPanel';

export type { ReconSectionProps } from './ReconPanel';
export default function ReconSection(props: ReconSectionProps) {
  return <NativeScan key={`${props.apiBase}|${props.video.uri}`} {...props} />;
}

function NativeScan(props: ReconSectionProps) {
  const [capable, setCapable] = useState(false);
  const [recording, setRecording] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [frames, setFrames] = useState(0);
  const [error, setError] = useState('');
  const [bundle, setBundle] = useState<ZipMedia | null>(null);
  const active = useRef(false), ending = useRef(false), alive = useRef(false);
  const off = useRef<() => void>(() => {});
  useEffect(() => {
    alive.current = true;
    let live = true;
    if (hasMouthLidar) lidarCapability().then(cap => { if (live) setCapable(cap.ar); }).catch(() => { /* Original-video upload remains available. */ });
    return () => {
      live = false; alive.current = false; off.current();
      if (active.current && !ending.current) void stopRecording().catch(() => {});
    };
  }, []);
  async function record() {
    if (active.current) return;
    active.current = true; ending.current = false;
    setError(''); setFrames(0); setStopping(false); setRecording(true);
    try {
      off.current = onRecordProgress(n => { if (alive.current) setFrames(n); });
      const result = await recordMouth({ maxSeconds: 45 });
      if (!alive.current) return;
      if (!result?.path || result.frames < 6) throw new Error('Too few usable frames. Move more slowly in steady light, or use the original video.');
      setBundle({ uri: result.path, name: 'recording.zip' }); setFrames(result.frames);
    } catch (e) { if (alive.current) setError(e instanceof Error ? e.message : 'Recording failed. You can still use the original video.'); }
    finally {
      off.current(); off.current = () => {}; active.current = false; ending.current = false;
      if (alive.current) { setRecording(false); setStopping(false); }
    }
  }
  async function finish() {
    if (!active.current || ending.current) return;
    ending.current = true; setStopping(true);
    try { await stopRecording(); } catch { if (alive.current) { ending.current = false; setStopping(false); setError('Could not stop early. The recording has a 45-second limit.'); } }
  }
  return <ReconPanel {...props} bundle={bundle} recording={recording} capture={capable ? <View style={{gap: 8}}>
    <Text style={s.body}>{recording ? `Recording · ${frames} frames. Keep the teeth in view as you move slowly from side to side.` : bundle ? `3D recording ready · ${frames} frames` : 'Use the original video, or record a new 3D scan with camera tracking. Move slowly from side to side for up to 45 seconds.'}</Text>
    {!!error && <Text accessibilityRole="alert" style={s.small}>{error}</Text>}
    {recording ? <Action label={stopping ? 'Finishing recording…' : 'Finish recording'} disabled={stopping} onPress={finish} /> :
      bundle ? <Action label="Use original video instead" onPress={() => { setBundle(null); setError(''); }} /> : <Action label="Record a 3D scan" onPress={record} />}
  </View> : null} viewer={(url, height) => <NativeViewer url={url} height={height} />} />;
}
function NativeViewer({url, height}: { url: string; height: number }) {
  const [error, setError] = useState('');
  return <>
    <View style={{ height, borderRadius: R.sm, overflow: 'hidden', backgroundColor: '#171513' }}>
      <WebView source={{uri: url}} style={{flex: 1}} allowsInlineMediaPlayback onError={() => setError('The embedded viewer could not load. Try opening it in your browser.')} />
    </View>
    {!!error && <Text accessibilityRole="alert" style={s.small}>{error}</Text>}
    <Action label="Open viewer in browser" onPress={() => { void Linking.openURL(url).catch(() => setError('Could not open a browser on this device.')); }} />
  </>;
}
