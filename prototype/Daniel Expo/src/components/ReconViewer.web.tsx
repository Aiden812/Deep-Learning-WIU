/* The finished 3D model, in a frame. */
import { R } from '../theme';
import { Action } from './ReconPanel';

export default function ReconViewer({ url, height }: { url: string; height: number }) {
  return <>
    <iframe src={url} title="Interactive 3D scan" allowFullScreen style={{ width: '100%', height, border: 0, borderRadius: R.sm, background: '#171513' }} />
    <Action label="Open viewer in a new tab" onPress={() => window.open(url, '_blank', 'noopener,noreferrer')} />
  </>;
}
