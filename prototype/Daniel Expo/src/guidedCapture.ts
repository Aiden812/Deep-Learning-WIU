import type { VideoMedia } from './recon';

/** A regular RGB video, not a depth recording or a verified surface map. */
export type GuidedCaptureProps = {
  onComplete: (video: VideoMedia) => void;
  onCancel: () => void;
};
