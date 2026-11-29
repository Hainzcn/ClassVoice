export type Run = { id: string; label: string; lesson: string; duration_s: number; n_utterances: number; n_speakers: number; has_optimized: boolean; has_manual: boolean; kind: string }
export type Utterance = { index: number; start: number; end: number; text: string; speaker: string; is_question: boolean; needs_review?: boolean; decision_source?: string; confidence: number; original?: string }
export type Event = { seq: number; timestamp: string; level: string; message: string; payload: Record<string, unknown> }
export type Task = { task_id: string; task_type: string; status: string; stage: string; progress: number; message: string; result_dir?: string; error?: string; events?: Event[]; result?: { output_dir?: string; result_dir?: string } }
export type Interaction = { question: Utterance; answer: Utterance | null; latency_s: number | null }
export type RunData = { id: string; variant: string; revision: string; summary: Record<string, any>; metrics: Record<string, any>; meta: Record<string, any>; utterances: Utterance[]; files: string[]; has_audio: boolean; interactions: Interaction[] }
export type Model = { enabled: boolean; provider: string; base_url: string; model: string; api_key: string; effort: string; first_pass: boolean; second_pass: boolean; auto_apply: number; correction_strength: string }
export const terminal = (task: Task | null) => !task || ['completed', 'failed', 'cancelled'].includes(task.status)
const idPath = (id: string) => id.split('/').map(encodeURIComponent).join('/')
async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) { let message = `请求失败 (${response.status})`; try { const body = await response.json(); message = typeof body.detail === 'string' ? body.detail : message } catch { /* 保留状态码 */ } throw new Error(message) }
  return response.json()
}
export const api = {
  health: () => json<{ status: string; inference_ready: boolean; ffmpeg_ready: boolean }>('/api/health'),
  models: (model: Model) => json<{ models: string[] }>('/api/models', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(model) }),
  runs: () => json<Run[]>('/api/runs'),
  run: (id: string, variant: string) => json<RunData>(`/api/runs/${idPath(id)}?variant=${variant}`),
  task: (id: string) => json<Task>(`/api/tasks/${id}`),
  cancel: (id: string) => json<Task>(`/api/tasks/${id}/cancel`, { method: 'POST' }),
  audio: (id: string) => `/api/audio/${idPath(id)}`,
  download: (id: string, name: string) => `/api/files/${idPath(id)}?name=${encodeURIComponent(name)}`,
  save: (id: string, body: unknown) => json<{ saved: number; revision: string; variant: string }>(`/api/reviews/${idPath(id)}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  create: (file: File, model: Model, mode: string) => { const body = new FormData(); body.append('audio', file); body.append('model', JSON.stringify(model)); body.append('pipeline_mode', mode); return json<Task>('/api/tasks/new', { method: 'POST', body }) },
  optimize: (id: string, model: Model) => json<Task>(`/api/tasks/historical/${idPath(id)}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(model) }),
}
