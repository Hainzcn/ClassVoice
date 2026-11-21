import { useEffect, useRef, useState } from 'react'
import { Activity, ArrowUpRight, BrainCircuit, CheckCircle2, ChevronDown, Clock3, FileAudio, History, RefreshCw, Settings2, UploadCloud, X, XCircle } from 'lucide-react'
import { api, Event, Run, Task } from './api'

type Model = { enabled: boolean; provider: string; base_url: string; model: string; api_key: string; effort: string; first_pass: boolean; second_pass: boolean; auto_apply: number; correction_strength: string }
type View = 'new' | 'history' | 'settings' | 'llm'

const defaultModel: Model = { enabled: false, provider: 'mock', base_url: 'https://api.openai.com/v1', model: 'mock-semantic-v1', api_key: '', effort: 'off', first_pass: true, second_pass: true, auto_apply: .75, correction_strength: 'balanced' }
const strategyCopy: Record<string, { label: string; hint: string; preview: string }> = {
  conservative: { label: '保守修复', hint: '只处理明确的识别错误，尽量保持原始句式与说话人的表达。', preview: '明确错误 → 保留原意' },
  balanced: { label: '均衡修复', hint: '在保持原意的前提下修正错词、断句和明显的上下文问题。', preview: '错词与断句 → 保留原意' },
  aggressive: { label: '积极修复', hint: '结合上下文处理低置信句，让转写更连贯；较大的改动会保留在复核记录中。', preview: '上下文修复 → 低置信句复核' },
  maximal: { label: '三阶段深度修复', hint: '分三阶段完成文字纠错、断句重组和说话人重分配，适合需要完整整理的课堂记录。', preview: '文字纠错 → 断句重组 → 说话人重分配' },
}
const stageLabel: Record<string, string> = { task: '任务', config: '配置', input: '输入', pipeline: '流水线', preprocess: '预处理', diarization: '说话人', asr: '识别', llm: 'LLM 优化', export: '导出' }
const fmtTime = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
const speakerPalette = ['#b8f36a', '#7fd1ff', '#ffb86b', '#c9a2ff', '#6ee7c7', '#ff8fa3', '#e8c552', '#9db4ff', '#ff9e6b', '#8fe0b0']
const speakerDisplayMap = (utterances: any[]) => {
  const map = new Map<string, string>()
  const ordered: string[] = []
  utterances.forEach(u => {
    const raw = String(u.speaker ?? u.speakers?.[0] ?? 'unknown')
    if (!map.has(raw)) { map.set(raw, ''); ordered.push(raw) }
  })
  if (map.has('unknown')) map.set('unknown', '未确定')
  const numeric = ordered.filter(s => /^spk\d+$/i.test(s)).sort((a, b) => Number(a.slice(3)) - Number(b.slice(3)))
  const used = new Set<string>()
  numeric.forEach(raw => { const label = raw.toLowerCase(); map.set(raw, label); used.add(label) })
  let next = 1
  ordered.forEach(raw => {
    if (map.get(raw)) return
    while (used.has(`spk${next}`)) next += 1
    map.set(raw, `spk${next}`); used.add(`spk${next}`); next += 1
  })
  return map
}
const summaryOrder = ['total_duration_s', 'speech_duration_s', 'speech_ratio', 'n_utterances', 'n_speakers', 'teacher_talk_ratio_of_speech', 'student_talk_ratio_of_speech', 'questions_total', 'turn_switches']
const summaryLabels: Record<string, string> = {
  total_duration_s: '总时长',
  speech_duration_s: '语音时长',
  speech_ratio: '语音占比',
  n_utterances: '语句数',
  n_speakers: '说话人数',
  teacher: '教师',
  students: '学生',
  teacher_talk_ratio_of_speech: '教师话语占比',
  student_talk_ratio_of_speech: '学生话语占比',
  teacher_speaking_rate_cpm: '教师语速',
  questions_total: '提问总数',
  questions_effective: '有效提问',
  self_questions: '自问自答',
  teacher_questions: '教师提问',
  questions_per_min: '每分钟提问',
  turn_switches: '话轮切换',
  student_turns: '学生话轮',
  mean_response_latency_s: '平均应答间隔',
  mean_confidence: '平均置信度',
  low_confidence_ratio: '低置信占比',
  speaker_conf_mean: '说话人置信均值',
  low_speaker_conf_ratio: '低说话人置信占比',
}
const metricValue = (key: string, value: unknown) => {
  if (value === null || value === undefined) return '—'
  if (typeof value !== 'number') return String(value)
  if (key.endsWith('_s')) return fmtTime(value)
  if (key.includes('ratio')) return `${(value * 100).toFixed(1)}%`
  if (key.endsWith('confidence') || key.endsWith('conf_mean')) return `${(value * 100).toFixed(1)}%`
  return Number.isInteger(value) ? String(value) : String(Math.round(value * 100) / 100)
}
const eventIcon = (e: Event) => e.level === 'error' ? <XCircle size={16}/> : e.level === 'success' ? <CheckCircle2 size={16}/> : <Activity size={16}/>
const llmCalls = (events: Event[]) => {
  const map = new Map<string, { started?: Event; completed?: Event }>()
  for (const event of events.filter(e => e.stage === 'llm' && (e.kind.includes('call_started') || e.kind.includes('call_completed')))) {
    const key = `${event.payload.pass ?? ''}-${event.payload.call_index ?? event.seq}`
    const item = map.get(key) ?? {}
    if (event.kind.includes('call_started')) item.started = event
    else item.completed = event
    map.set(key, item)
  }
  return [...map.values()].sort((a, b) => Number(a.started?.payload.pass ?? a.completed?.payload.pass ?? 0) - Number(b.started?.payload.pass ?? b.completed?.payload.pass ?? 0) || Number(a.started?.payload.call_index ?? a.completed?.payload.call_index ?? 0) - Number(b.started?.payload.call_index ?? b.completed?.payload.call_index ?? 0))
}

function LlmCard({ events, task, onClose }: { events: Event[]; task?: Task | null; onClose?: () => void }) {
  const calls = llmCalls(events)
  const completed = calls.filter(c => c.completed)
  const maximal = calls.filter(e => e.completed?.payload.phase).length
  const p1 = calls.filter(e => !e.completed?.payload.phase && e.completed?.payload.pass === 1).length
  const p2 = calls.filter(e => !e.completed?.payload.phase && e.completed?.payload.pass === 2).length
  const metadata = [...events].reverse().find(e => e.payload.provider || e.payload.model)
  const last = completed[completed.length - 1]?.completed
  const failure = [...events].reverse().find(e => e.kind === 'task_failed' || e.kind === 'semantic_failed')
  const started = events.some(e => e.stage === 'llm' && (e.kind === 'semantic_started' || e.kind.endsWith('_started')))
  const status = failure ? '调用失败' : task?.status === 'cancelled' ? '已停止' : task?.status === 'completed' ? '已完成' : calls.some(c => c.started && !c.completed) ? '调用中' : calls.length ? '调用中' : started ? '已进入 LLM 阶段' : '等待调用'
  const provider = metadata?.payload.provider ?? '—'; const model = metadata?.payload.model ?? '—'
  const compactRounds = maximal ? `极致三阶段 ${maximal} 次` : `${p1 ? `第一轮 ${p1} 次` : '第一轮未完成'}${p2 ? ` / 第二轮 ${p2} 次` : ''}`
  return <section className={`panel llm-card ${failure ? 'llm-failed' : ''}`}><div className="panel-title"><BrainCircuit size={18}/> LLM 调用信息 <span className="llm-state">{status}</span>{onClose && <button className="pop-close" onClick={onClose} aria-label="关闭"><X size={14}/></button>}</div><div className="llm-compact">模型：{String(model)} · 阶段：{compactRounds} · 状态：{status}</div><div className="call-strip">{failure ? `失败：${failure.message}` : last ? `最近：${last.message}` : events.length ? `当前：${events[events.length - 1].message}` : '等待任务事件…'}</div>{calls.map(({ started, completed: call }) => { const item = call ?? started!; const phase = item.payload.phase ? `极致·${String(item.payload.phase)}` : `第 ${String(item.payload.pass)} 轮`; return <details className="llm-call-detail" key={`${item.task_id}-${item.seq}`} open={!call}><summary>{phase} · 调用 {String(item.payload.call_index)}/{String(item.payload.total_calls)} · {call ? call.message : '请求已发送，等待返回…'}</summary><div className="wire-block"><h4>发送</h4><pre>{JSON.stringify((call ?? started)?.payload.request ?? {}, null, 2)}</pre><h4>LLM 返回</h4><pre>{call ? JSON.stringify(call.payload.response ?? {}, null, 2) : '等待模型返回…'}</pre></div></details> })}</section>
}

function Timeline({ events }: { events: Event[] }) {
  return <section className="panel timeline"><div className="panel-title"><Activity size={18}/> 任务事件流 <span className="muted">{events.length} 条</span></div><div className="event-list">{events.slice(-30).map(e => <div className={`event ${e.level}`} key={`${e.task_id}-${e.seq}`}><span className="event-icon">{eventIcon(e)}</span><time>{e.timestamp.slice(11, 19)}</time><span className="stage">{stageLabel[e.stage] ?? e.stage}</span><span>{e.message}</span></div>)}</div></section>
}

function LlmWorkPage({ events, task }: { events: Event[]; task: Task | null }) {
  const calls = llmCalls(events)
  const failure = [...events].reverse().find(e => e.kind === 'task_failed' || e.kind === 'semantic_failed')
  const lastMeta = [...events].reverse().find(e => e.payload.model || e.payload.provider)
  return <section className="llm-work-page"><div className="llm-work-summary panel"><div><small>当前任务</small><strong>{task?.task_type === 'historical_optimization' ? '历史结果优化' : task?.task_type === 'new_analysis' ? '新分析' : '尚未启动'}</strong></div><div><small>状态</small><strong className={failure || task?.status === 'cancelled' ? 'danger-text' : ''}>{failure ? '调用失败' : task?.status === 'cancelled' ? '已停止' : task?.status ?? '等待中'}</strong></div><div><small>模型</small><strong>{String(lastMeta?.payload.model ?? '—')}</strong></div><div><small>事件</small><strong>{events.length} 条</strong></div></div>{failure && <div className="error-banner"><XCircle size={17}/> {failure.message}</div>}<div className="llm-work-layout"><div className="panel llm-call-list"><div className="panel-title"><BrainCircuit size={18}/> 调用列表 <span className="muted">实时更新</span></div>{calls.length === 0 ? <div className="llm-empty">{events.length ? '已进入任务流程，等待模型调用或正在处理失败。' : '等待任务开始…'}</div> : calls.map(({ started, completed: call }, index) => { const item = call ?? started!; return <details className="llm-call-detail work-call" open={!call || index === calls.length - 1} key={`${item.task_id}-${item.seq}`}><summary><span className={`call-badge round-${Math.min(Number(item.payload.pass) || 1, 3)}`}>第 {String(item.payload.pass)} 轮</span><span>调用 {String(item.payload.call_index)}/{String(item.payload.total_calls)}</span><span className="muted">{call ? call.message : '请求已发送，等待返回…'}</span></summary><div className="wire-stack"><div className="wire-panel"><h4>发送</h4><div className="wire-label">System</div><pre>{String((item.payload.request as any)?.system ?? '未记录')}</pre><div className="wire-label">User</div><pre>{String((item.payload.request as any)?.user ?? '未记录')}</pre></div><div className="wire-panel"><h4>返回</h4><pre>{call ? JSON.stringify(call.payload.response ?? {}, null, 2) : '等待模型返回…'}</pre></div></div></details> })}</div><div className="llm-side"><LlmCard events={events} task={task}/><Timeline events={events}/></div></div></section>
}

function Select({ value, options, onChange, disabled }: { value: string; options: { value: string; label: string }[]; onChange: (v: string) => void; disabled?: boolean }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false) }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown); document.addEventListener('keydown', onKey)
    return () => { document.removeEventListener('mousedown', onDown); document.removeEventListener('keydown', onKey) }
  }, [open])
  const current = options.find(o => o.value === value)
  return <div className={`select ${open ? 'open' : ''} ${disabled ? 'disabled' : ''}`} ref={box}>
    <button type="button" className="select-trigger" disabled={disabled} onClick={() => setOpen(v => !v)} aria-haspopup="listbox" aria-expanded={open}>
      <span>{current?.label ?? value ?? '未选择'}</span>
      <ChevronDown size={13} className="select-caret"/>
    </button>
    {open && <ul className="select-menu" role="listbox">{options.map(o => <li key={o.value} role="option" aria-selected={o.value === value} className={o.value === value ? 'selected' : ''} onClick={() => { onChange(o.value); setOpen(false) }}><span>{o.label}</span></li>)}</ul>}
  </div>
}

function LlmSettingsPage({ model, setModel }: { model: Model; setModel: (m: Model) => void }) {
  const [models, setModels] = useState<string[]>([]); const [loading, setLoading] = useState(false); const [message, setMessage] = useState('')
  const change = (p: Partial<Model>) => setModel({ ...model, ...p })
  const strategy = strategyCopy[model.correction_strength] ?? strategyCopy.balanced
  const loadModels = async () => {
    setLoading(true); setMessage('')
    try {
      const result = await api.models(model)
      setModels(result.models)
      if (result.models.length && !result.models.includes(model.model)) change({ model: result.models[0] })
    } catch (e) { setMessage(`读取失败：${String(e)}`) } finally { setLoading(false) }
  }
  return <section className="settings-page">
    <div className="config-layout">
      <div className="panel config-card">
        <div className="panel-title"><Settings2 size={18}/> 接口与凭据 <span className="muted">{model.enabled ? '已启用' : '未启用'}</span></div>
        <p className="config-hint">连接任意 OpenAI 兼容服务，用于对转写结果做语义校正。API Key 只在本次请求中透传，不会写入日志或落盘。</p>
        <label className="toggle config-master"><input type="checkbox" checked={model.enabled} onChange={e => change({ enabled: e.target.checked })}/><span/><div><strong>启用 LLM 转译</strong><small>关闭后直接使用 ASR 原始结果</small></div></label>
        <div className="config-grid">
          <div className="field"><span>Provider</span><Select value={model.provider} options={[{ value: 'mock', label: 'mock · 本地模拟' }, { value: 'openai_compatible', label: 'OpenAI 兼容接口' }, { value: 'openai', label: 'OpenAI 官方' }]} onChange={v => change({ provider: v })}/></div>
          <div className="field"><span>Base URL</span><input value={model.base_url} onChange={e => change({ base_url: e.target.value })}/></div>
          <div className="field span-2"><span>API Key</span><input type="password" value={model.api_key} onChange={e => change({ api_key: e.target.value })} placeholder="仅本次请求使用"/></div>
          <div className="field span-2"><span>模型</span><div className="field-row"><Select value={model.model} options={models.length ? models.map(m => ({ value: m, label: m })) : [{ value: model.model, label: model.model || '先读取模型列表' }]} onChange={v => change({ model: v })}/><button className="small-button" onClick={loadModels} disabled={loading || model.provider === 'mock'}>{loading ? '读取中…' : '读取模型列表'}</button></div></div>
        </div>
        {message && <p className="settings-message">{message}</p>}
      </div>
      <div className="panel config-card">
        <div className="panel-title"><BrainCircuit size={18}/> 优化策略 <span className="muted">{strategy.label}</span></div>
        <p className="config-hint">{strategy.hint}</p>
        <div className="config-grid single">
          <div className="field"><span>思考强度</span><Select value={model.effort} options={[{ value: 'off', label: '关闭' }, { value: 'low', label: '低' }, { value: 'medium', label: '中' }, { value: 'high', label: '高' }]} onChange={v => change({ effort: v })}/></div>
          <div className="field"><span>修正强度</span><Select value={model.correction_strength} options={[{ value: 'conservative', label: '保守：只处理明确错误' }, { value: 'balanced', label: '均衡：常规修复' }, { value: 'aggressive', label: '积极：最大范围优化' }, { value: 'maximal', label: '极致：三阶段深度修复' }]} onChange={v => change({ correction_strength: v })}/><small className="field-help">积极模式允许主题联想；极致模式直接执行文字纠错、断句重组、说话人重分配三次调用。</small></div>
          <div className="field"><span>自动应用阈值</span><input type="number" min="0" max="1" step=".05" value={model.auto_apply} onChange={e => change({ auto_apply: Number(e.target.value) })}/></div>
        </div>
        <div className="config-preview"><small>当前组合</small><strong>{strategy.preview}</strong><span>思考 {model.effort} · 修正 {model.correction_strength} · 阈值 {model.auto_apply}</span></div>
      </div>
    </div>
  </section>
}

function TaskOverview({ task, progress, message }: { task: Task | null; progress: number; message: string }) { return <div className="panel task-overview"><div className="panel-title"><Clock3 size={18}/> 当前任务 <span className="muted">{task?.task_type === 'new_analysis' ? '新分析' : task ? '历史优化' : '未开始'}</span></div><div className="progress-number">{progress}<small>%</small></div><div className="progress-track"><i style={{ width: `${progress}%` }}/></div><strong>{message}</strong><p>{task?.status === 'completed' ? '任务已完成，结果可以查看。' : task?.status === 'failed' ? `任务失败：${task.error ?? message}` : '系统会持续更新阶段、LLM 调用和导出状态。'}</p></div> }

export function App() {
  const [view, setView] = useState<View>('new'); const [model, setModel] = useState(defaultModel); const [runs, setRuns] = useState<Run[]>([]); const [selected, setSelected] = useState<Run | null>(null); const [variant, setVariant] = useState('original'); const [task, setTask] = useState<Task | null>(null); const [events, setEvents] = useState<Event[]>([]); const [file, setFile] = useState<File | null>(null); const [runData, setRunData] = useState<any>(null); const [error, setError] = useState(''); const [llmPop, setLlmPop] = useState(false)
  const refresh = () => api.runs().then(next => { setRuns(next); setSelected(current => current ? next.find(item => item.id === current.id) ?? current : current) }).catch(e => setError(String(e)))
  useEffect(() => { refresh() }, [])
  useEffect(() => { if (!task) return; const source = new EventSource(api.eventsUrl(task.task_id)); source.onmessage = e => { try { const event = JSON.parse(e.data) as Event; setEvents(prev => prev.some(item => item.seq === event.seq) ? prev : [...prev, event]); api.task(task.task_id).then(data => setTask(data)).catch(() => {}) } catch { /* 忽略损坏的单条事件 */ } }; source.onerror = () => source.close(); return () => source.close() }, [task?.task_id])
  useEffect(() => { if (!task || ['completed', 'failed', 'cancelled'].includes(task.status)) return; const timer = window.setInterval(() => api.task(task.task_id).then(data => { setTask(data); setEvents(data.events) }).catch(e => setError(`读取任务状态失败：${String(e)}`)), 1200); return () => clearInterval(timer) }, [task?.task_id, task?.status])
  useEffect(() => { if (!task || !['completed', 'failed', 'cancelled'].includes(task.status)) return; refresh(); if (task.status === 'completed' && selected) { api.run(selected.id, variant).then(setRunData).catch(() => {}) } }, [task?.status, task?.task_id])
  useEffect(() => { if (selected) api.run(selected.id, variant).then(setRunData).catch(e => setError(String(e))) }, [selected, variant])
  useEffect(() => { setLlmPop(false) }, [selected?.id, view])
  const progress = Math.round((task?.progress ?? 0) * 100); const displayed = runData?.utterances ?? []
  const start = async () => { if (!file) return; setError(''); setEvents([]); try { const created = await api.create(file, model); setTask(created); const data = await api.task(created.task_id); setTask(data); setEvents(data.events) } catch (e) { setError(String(e)) } }
  const optimize = async () => { if (!selected) return; setError(''); setLlmPop(true); setEvents([]); setTask(null); setView('llm'); try { const created = await api.optimize(selected.id, model); setTask(created); const data = await api.task(created.task_id); setTask(data); setEvents(data.events) } catch (e) { setError(String(e)) } }
  const stop = async () => { if (!task || ['completed', 'failed', 'cancelled'].includes(task.status)) return; try { const data = await api.cancel(task.task_id); setTask(data); setEvents(data.events) } catch (e) { setError(`停止任务失败：${String(e)}`) } }
  const speakerLabels = speakerDisplayMap(displayed)
  const speakerColors: Record<string, string> = {}
  displayed.forEach((u: any) => { const key = String(u.speaker); if (!(key in speakerColors)) speakerColors[key] = speakerPalette[Object.keys(speakerColors).length % speakerPalette.length] })
  const summary: Record<string, unknown> = runData?.summary ?? {}
  const ordered = summaryOrder.filter(k => summary[k] !== undefined && summary[k] !== null)
  const metricEntries: [string, unknown][] = (ordered.length ? ordered : Object.keys(summary)).slice(0, 4).map(k => [k, summary[k]])
  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">C</div><div><strong>Classroom Signal</strong><small>课堂语音分析工作台</small></div></div>
      <nav>
        <button className={view === 'new' ? 'active' : ''} onClick={() => setView('new')}><UploadCloud size={18}/> 新建分析</button>
        <button className={view === 'history' ? 'active' : ''} onClick={() => setView('history')}><History size={18}/> 历史结果 <span>{runs.length}</span></button>
        <button className={view === 'llm' ? 'active' : ''} onClick={() => setView('llm')}><BrainCircuit size={18}/> LLM 工作详情 {events.length > 0 && <span>{events.length}</span>}</button>
      </nav>
      <nav className="nav-bottom">
        <button className={view === 'settings' ? 'active' : ''} onClick={() => setView('settings')}><Settings2 size={18}/> LLM 配置</button>
      </nav>
      <div className="sidebar-foot"><div className="status-pill"><span className="green-dot"/> Python pipeline online</div></div>
    </aside>
    <main className={`main ${view === 'history' ? 'main-fixed' : ''}`}>
      <header className="topbar">
        <div><p className="eyebrow">{view === 'settings' ? '模型配置' : view === 'llm' ? 'LLM 工作详情' : '课堂分析工作台'}</p><h1>{view === 'new' ? '开始新的课堂分析' : view === 'history' ? '历史结果浏览' : view === 'llm' ? 'LLM 工作详情' : 'LLM 配置'}</h1></div>
        {task && !['completed', 'failed', 'cancelled'].includes(task.status) && <button className="danger-button" onClick={stop}><XCircle size={16}/> 强制停止</button>}
        <button className="ghost-button" onClick={refresh}><RefreshCw size={16}/> 刷新数据</button>
      </header>
      {error && <div className="error-banner"><XCircle size={17}/>{error}</div>}
      {view === 'new' && <>
        <section className="hero-grid">
          <div className="upload-card panel">
            <div className="upload-icon"><FileAudio size={26}/></div>
            <h2>上传课堂录音</h2>
            <p>支持 wav、mp3、m4a、mp4、flac。处理期间会实时显示阶段和模型调用。</p>
            <label className="dropzone"><input type="file" accept="audio/*,video/*" onChange={e => setFile(e.target.files?.[0] ?? null)}/><UploadCloud size={25}/><strong>{file?.name ?? '选择或拖入音频文件'}</strong><small>{file ? `${(file.size / 1024 / 1024).toFixed(1)} MB` : '建议 20–90 分钟，单通道'}</small></label>
            <button className="primary-button" disabled={!file || !!task && !['completed', 'failed'].includes(task.status)} onClick={start}><ArrowUpRight size={17}/> 开始处理</button>
          </div>
          <TaskOverview task={task} progress={progress} message={task?.message ?? '等待开始'}/>
        </section>
        <LlmCard events={events} task={task}/>
        <Timeline events={events}/>
      </>}
      {view === 'history' && <section className="history-layout">
        <div className="panel run-list">
          <div className="panel-title"><History size={18}/> 运行记录 <span className="muted">{runs.length} 次</span></div>
          <div className="run-list-body">{runs.map(run => <button className={`run-item ${selected?.id === run.id ? 'selected' : ''}`} key={run.id} onClick={() => { setSelected(run); setVariant('original') }}><div><strong>{run.lesson} · {fmtTime(run.duration_s)}</strong><small>{run.n_utterances} 句 · {run.n_speakers} 人</small></div><span>{run.has_optimized ? '已优化' : '原始'}</span></button>)}</div>
        </div>
        <div className="history-content">
          {selected ? <>
            <div className="history-header"><div><h2>{selected.label}</h2></div><div className="history-actions"><button className="secondary-button compact-button" onClick={optimize} disabled={!!task && !['completed', 'failed'].includes(task.status)}><BrainCircuit size={15}/> 生成优化版</button><div className="variant-tabs"><button className={variant === 'original' ? 'active' : ''} onClick={() => setVariant('original')}>原始版</button><button disabled={!selected.has_optimized} className={variant === 'optimized' ? 'active' : ''} onClick={() => setVariant('optimized')}>优化版</button></div></div></div>
            <div className="metric-grid">{metricEntries.map(([key, value]) => <div className="metric" key={key}><small>{summaryLabels[key] ?? key}</small><strong>{metricValue(key, value)}</strong></div>)}</div>
            <div className="panel transcript"><div className="panel-title">转写内容 <span className="muted">{displayed.length} 句</span></div><div className="transcript-body">{displayed.slice(0, 80).map((u: any) => { const raw = String(u.speaker ?? u.speakers?.[0] ?? 'unknown'); return <div className="transcript-row" key={u.index}><span>{String(u.start).padStart(6, ' ')}</span><b style={{ color: speakerColors[raw] ?? '#b8f36a' }}>{speakerLabels.get(raw) ?? 'spk1'}</b><p>{u.text}</p></div> })}</div></div>{llmPop && <div className="llm-pop"><LlmCard events={events} task={task} onClose={() => setLlmPop(false)}/></div>}
          </> : <div className="empty-state"><History size={36}/><h2>选择一次历史运行</h2><p>左侧记录会展示原始转写、指标和可用的优化版本。</p></div>}
        </div>
      </section>}
      {view === 'settings' && <LlmSettingsPage model={model} setModel={setModel}/>}
      {view === 'llm' && <LlmWorkPage events={events} task={task}/>}
    </main>
  </div>
}
