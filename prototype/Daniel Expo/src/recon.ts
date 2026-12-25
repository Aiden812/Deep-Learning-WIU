import { api, authHeaders } from './api';

export type VideoMedia = { uri: string; name: string; mime?: string; file?: Blob };
export type ZipMedia = { uri: string; name: string };
export type BuildMethod = 'fast' | 'detailed';
export type ReconMode = 'preview' | BuildMethod;
export type ReconStage = {
  key: string;
  state: 'pending' | 'running' | 'done' | 'skipped' | 'failed';
  done?: number;
  total?: number | null;
  message?: string;
};
export type ReconStatus = {
  status: 'queued' | 'running' | 'done' | 'failed';
  stage?: string;
  message?: string;
  stages?: ReconStage[];
  overall?: number;
  fallback_reason?: string;
  error?: string;
  result?: { mode?: ReconMode; representation?: string; point_count?: number; note?: string; viewer_url?: string };
  viewer_url?: string;
  finished_at?: number | null;
  // Null where the server has one way of building only.
  methods?: { current: ReconMode; ready: BuildMethod[]; can_build: boolean } | null;
};

export async function startRecon(base: string, media: VideoMedia | null, arkit: ZipMedia | null,
  mode: ReconMode, signal: AbortSignal): Promise<string> {
  const form = new FormData();
  form.append('mode', mode);
  if (arkit) {
    // React Native resolves these URI parts in its native networking implementation.
    form.append('arkit', { uri: arkit.uri, name: arkit.name, type: 'application/zip' } as unknown as Blob);
  } else if (media) {
    if (media.file) form.append('files', media.file, media.name);
    else if (typeof document !== 'undefined') {
      const response = await fetch(media.uri, { signal });
      if (!response.ok) throw new Error('Could not read this video. Choose it again.');
      form.append('files', await response.blob(), media.name);
    } else form.append('files', { uri: media.uri, name: media.name, type: media.mime || 'video/mp4' } as unknown as Blob);
  } else throw new Error('Choose a video or record a scan first.');
  const response = await fetch(`${base}/api/recon`, { method: 'POST', body: form, signal, headers: authHeaders() });
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : `The 3D server returned HTTP ${response.status}.`);
  if (typeof body?.job_id !== 'string' || !body.job_id) throw new Error('The 3D server did not return a job ID.');
  return body.job_id;
}

/* Builds a failed one again. The server still has its video, so nothing is sent. */
export const retryRecon = (id: string) => api<{ job_id: string }>('POST', `/api/recon/${encodeURIComponent(id)}/retry`);

/* Shows the build made with the other method. Resolves at once if there is one, else it starts one. */
export const switchRecon = (id: string, method: BuildMethod) => api<{ job_id: string }>('POST', `/api/recon/${encodeURIComponent(id)}/method`, { method });

// Retry transient status failures, never the upload. A lost connection is not a failed reconstruction.
export function pollRecon(base: string, id: string, update: (s: ReconStatus) => void,
  unavailable: (missing: boolean) => void): () => void {
  let live = true, failures = 0;
  let request: AbortController | undefined;
  const tick = async () => {
    request = new AbortController();
    const timeout = setTimeout(() => request?.abort(), 12000);
    try {
      const res = await fetch(`${base}/api/recon/${encodeURIComponent(id)}/status`, { signal: request.signal, headers: authHeaders() });
      if (!live) return;
      if (res.status === 404 || res.status === 410) { unavailable(true); return; }
      if (!res.ok) throw new Error('Status unavailable');
      const st: ReconStatus = await res.json();
      if (!live) return;
      if (!['queued', 'running', 'done', 'failed'].includes(st?.status)) throw new Error('Invalid status');
      update(st);
      if (st.status === 'done' || st.status === 'failed') return;
      failures = 0;
    } catch {
      if (live && ++failures >= 3) { unavailable(false); return; }
    } finally { clearTimeout(timeout); }
    if (live) timer = setTimeout(tick, 2000);
  };
  let timer = setTimeout(tick, 0);
  return () => { live = false; clearTimeout(timer); request?.abort(); };
}

export const viewerUrl = (base: string, id: string) => `${base}/recon-assets/${encodeURIComponent(id)}/viewer`;
