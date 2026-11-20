export type Run = { id: string; label: string; lesson: string; duration_s: number; n_utterances: number; n_speakers: number; has_optimized: boolean; path: string }
export type Event = { task_id: string; seq: number; timestamp: string; kind: string; stage: string; progress: number | null; level: string; message: string; payload: Record<string, unknown> }
export type Task = { task_id: string; task_type: string; status: string; stage: string; progress: number; message: string; result_dir?: string; error?: string }

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) throw new Error(await response.text())
  return response.json()
}
export const api = {
  runs: () => json<Run[]>('/api/runs'),
  run: (id: string, variant: string) => json<any>(`/api/runs/${encodeURIComponent(id)}?variant=${variant}`),
  task: (id: string) => json<Task & { events: Event[] }>(`/api/tasks/${id}`),
  create: (file: File, model: Record<string, string | boolean>) => {
    const form = new FormData(); form.append('audio', file); form.append('model', JSON.stringify(model))
    return json<Task>('/api/tasks/new', { method: 'POST', body: form })
  },
  optimize: (id: string, model: Record<string, string | boolean>) =>
    json<Task>(`/api/tasks/historical/${encodeURIComponent(id)}`, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(model) }),
}
