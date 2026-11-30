import { R } from '../theme';
import { Action, ReconPanel, type ReconSectionProps } from './ReconPanel';

export type { ReconSectionProps } from './ReconPanel';
export default function ReconSection(props: ReconSectionProps) {
  return <ReconPanel key={`${props.apiBase}|${props.video.uri}`} {...props} viewer={(url, height) => <>
    <iframe src={url} title="Interactive 3D scan" allowFullScreen style={{ width: '100%', height, border: 0, borderRadius: R.sm, background: '#171513' }} />
    <Action label="Open viewer in a new tab" onPress={() => window.open(url, '_blank', 'noopener,noreferrer')} />
  </>} />;
}
