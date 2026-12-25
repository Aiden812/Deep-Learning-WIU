import { ReconPanel, type ReconSectionProps } from './ReconPanel';
import ReconViewer from './ReconViewer';

export type { ReconSectionProps } from './ReconPanel';
export default function ReconSection(props: ReconSectionProps) {
  return <ReconPanel key={`${props.apiBase}|${props.video.uri}`} {...props} viewer={(url, height) => <ReconViewer url={url} height={height} />} />;
}
