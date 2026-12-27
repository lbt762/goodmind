import { useEffect, useRef, useState } from 'react'
import {
  ArrowDownRight, ArrowRight, ArrowUpRight, Check, CircleDot, ClipboardPenLine,
  FileSearch, Layers3, LoaderCircle, ScanSearch, Send, ShieldCheck, Waypoints,
} from 'lucide-react'
import Report, { ReportMessage } from './Report'
import example from './example.md?raw'

const exampleQuestion = '如何提高企业知识库问答的可靠性？请比较检索、重排序与回答校验，并给出分阶段的评估方案。'
const limit = 12000
const stages = [
  { label: '规划研究', icon: Waypoints, nodes: ['plan_research', 'generate_queries', 'revise_configuration'] },
  { label: '检索与核验', icon: ScanSearch, nodes: ['search', 'verify_sources', 'research'] },
  { label: '分析与撰写', icon: ClipboardPenLine, nodes: ['write_reports', 'analyze', 'draft'] },
  { label: '审阅与交付', icon: ShieldCheck, nodes: ['verify_draft', 'review', 'finalize'] },
]
const nodeLabels = {
  controller: '流程调度',
  plan_research: '拟定研究计划',
  generate_queries: '拟定检索词',
  revise_configuration: '修订研究设置',
  search: '检索资料',
  verify_sources: '核验来源',
  research: '整理证据',
  write_reports: '撰写分专题报告',
  analyze: '综合分析',
  draft: '撰写初稿',
  verify_draft: '核验初稿',
  review: '审阅报告',
  finalize: '整理最终报告',
  stop: '结束流程',
}

function Progress({ run }) {
  const completed = run?.completed_nodes ?? []
  const working = run?.status === 'running'
  const ended = run && !working
  const completedGroups = stages.map(({ nodes }) => nodes.some((node) => completed.includes(node)))
  const latestGroup = stages.findIndex(({ nodes }) => nodes.includes(run?.last_node))
  const label = working
    ? (nodeLabels[run.last_node] ? `最近完成 · ${nodeLabels[run.last_node]}` : '正在初始化研究')
    : ({ completed: '已生成报告', candidate: '已生成候选报告', failed: '本次研究已结束' }[run?.status] ?? '等待提交研究问题')

  return <section className="card progress-card" aria-labelledby="progress-title">
    <div className="side-heading">
      <span className="title-icon"><Waypoints size={18} aria-hidden="true" /></span>
      <h2 id="progress-title">研究进度</h2>
    </div>
    <ol className="phase-list">
      {stages.map(({ label: name, icon: Icon }, index) => {
        const active = working && (!run.last_node ? index === 0 : index === latestGroup)
        const visited = completedGroups[index]
        return <li key={name} className={active ? 'phase-active' : visited ? 'phase-visited' : ''}>
          <span className="phase-icon">{active
            ? <LoaderCircle size={16} className="spin" aria-hidden="true" />
            : visited ? <Check size={16} aria-hidden="true" /> : <Icon size={16} aria-hidden="true" />}</span>
          <span>{name}</span>
          {active && <span className="phase-detail">{visited ? '最近执行' : '准备中'}</span>}
          {visited && <span className="sr-only">已执行</span>}
        </li>
      })}
    </ol>
    <div className={`phase-footer${working ? ' phase-live' : ''}`} aria-live="polite">
      {ended && run.status !== 'failed' ? <Check size={14} aria-hidden="true" /> : <CircleDot size={13} aria-hidden="true" />}
      {label}
    </div>
  </section>
}

function QuestionForm({ onSubmit, running, submitting, connected, run }) {
  const [question, setQuestion] = useState('')
  const input = useRef(null)
  const busy = running || submitting
  const value = running ? run.question : question

  return <form className="card question-card" onSubmit={(event) => {
    event.preventDefault()
    if (question.trim() && !busy && connected) onSubmit(question.trim())
  }}>
    <div className="side-heading">
      <span className="title-icon"><ClipboardPenLine size={18} aria-hidden="true" /></span>
      <h2><label htmlFor="question">研究问题</label></h2>
    </div>
    <p className="field-help" id="question-help">描述你想弄清的问题，也可以附上研究范围或约束。</p>
    <textarea id="question" ref={input} placeholder="例如：比较几种方案的优缺点，并给出适用场景。"
      value={value} onChange={(event) => setQuestion(event.target.value)} maxLength={limit}
      readOnly={busy} required aria-describedby="question-help" />
    <div className="field-tools">
      <button type="button" className="example-button" disabled={busy} onClick={() => {
        setQuestion(exampleQuestion)
        input.current.focus()
      }}>填入示例 <ArrowUpRight size={13} aria-hidden="true" /></button>
      <span>{value.length.toLocaleString('zh-CN')} / 12,000</span>
    </div>
    <button type="submit" className="button button-primary" disabled={!question.trim() || busy || !connected}>
      {busy ? <LoaderCircle size={17} className="spin" aria-hidden="true" /> : <Send size={17} aria-hidden="true" />}
      {busy ? '研究运行中' : '开始研究'}
      {!busy && <ArrowRight size={17} className="submit-arrow" aria-hidden="true" />}
    </button>
  </form>
}

export default function App() {
  const [run, setRun] = useState(null)
  const [connection, setConnection] = useState('checking')
  const [submitted, setSubmitted] = useState(false)
  const [submitError, setSubmitError] = useState('')
  const [pollRevision, setPollRevision] = useState(0)
  const [reportRevision, setReportRevision] = useState(0)
  const [download, setDownload] = useState(null)
  const reportId = ['completed', 'candidate'].includes(run?.status) ? run.id : null

  useEffect(() => {
    const controller = new AbortController()
    let timer
    async function poll() {
      let delay = 4000
      try {
        const response = await fetch('/api/run', { cache: 'no-store', signal: controller.signal })
        if (!response.ok) throw new Error()
        const latest = await response.json()
        if (controller.signal.aborted) return
        setRun(latest)
        setConnection('connected')
        if (latest?.status === 'running') delay = 1200
      } catch {
        if (controller.signal.aborted) return
        setConnection('offline')
      }
      timer = setTimeout(poll, delay)
    }
    poll()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [pollRevision])

  useEffect(() => {
    if (!reportId) return
    const controller = new AbortController()
    async function fetchReport() {
      try {
        const response = await fetch(`/api/run/${reportId}/report`, { signal: controller.signal })
        if (!response.ok) throw new Error()
        const markdown = await response.text()
        if (!controller.signal.aborted) setDownload({ id: reportId, markdown })
      } catch {
        if (!controller.signal.aborted) setDownload({ id: reportId, error: true })
      }
    }
    fetchReport()
    return () => controller.abort()
  }, [reportId, reportRevision])

  async function submit(question) {
    setSubmitError('')
    setSubmitted(true)
    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      })
      if (!response.ok) {
        setSubmitError(response.status === 409 ? '已有研究正在运行。' : '提交失败，请重试。')
        return
      }
      setRun(await response.json())
      if (location.hash) history.replaceState(null, '', location.pathname + location.search)
    } catch {
      setSubmitError('无法连接研究服务，请重试。')
    } finally {
      setSubmitted(false)
      setPollRevision((revision) => revision + 1)
    }
  }

  const result = download?.id === reportId ? download : null
  const running = run?.status === 'running'
  const kind = run?.status ?? 'example'
  const badge = { example: '示例', running: '运行中', completed: '已完成', candidate: '候选稿', failed: '未生成' }[kind]
  const connectionLabel = { connected: '本地服务已连接', offline: '本地服务未连接', checking: '正在连接本地服务' }[connection]

  return <>
    <header className="topbar">
      <div className="shell header-inner">
        <a className="brand" href="/" aria-label="GoodMind 研究工作台">
          <span className="brand-mark"><Layers3 size={21} strokeWidth={2.2} aria-hidden="true" /></span>
          <span>GoodMind</span>
        </a>
        <div className={`connection connection-${connection}`} role="status">
          <span aria-hidden="true" />{connectionLabel}
        </div>
      </div>
    </header>
    <main className="shell">
      <section className="hero" aria-labelledby="page-title">
        <div className="hero-copy">
          <h1 id="page-title">研究工作台</h1>
          <p>提出问题，追踪研究进度，阅读完整报告。</p>
        </div>
        <div className="hero-graphic" aria-hidden="true">
          <i /><i /><i /><i />
          <span className="orbit-point point-one" /><span className="orbit-point point-two" />
          <span className="orbit-center"><FileSearch size={34} strokeWidth={1.45} /></span>
          <ArrowDownRight className="orbit-arrow" size={22} strokeWidth={1.2} />
        </div>
      </section>
      <div className="workspace-grid">
        <aside className="sidebar" aria-label="研究设置与进度">
          <div>
            <QuestionForm onSubmit={submit} running={running} submitting={submitted}
              connected={connection === 'connected'} run={run} />
            {submitError && <p className="submit-error" role="alert">{submitError}</p>}
          </div>
          <Progress run={run} />
        </aside>
        <Report key={run?.id ?? 'example'} markdown={run ? result?.markdown : example}
          filename={run ? `goodmind-${run.id}.md` : 'goodmind-example.md'} kind={kind} badge={badge}>
          {running && <ReportMessage loading title="研究正在运行" detail="报告生成后会在这里显示。">
            <p className="run-question">{run.question}</p>
          </ReportMessage>}
          {kind === 'failed' && <ReportMessage title="本次研究未生成报告"
            detail="请检查模型和搜索配置，或根据运行编号查看日志。">
            <code className="run-id">{run.id}</code>
          </ReportMessage>}
          {reportId && (result?.error
            ? <ReportMessage title="报告读取失败">
                <button type="button" className="button button-secondary" onClick={() => {
                  setDownload(null)
                  setReportRevision((revision) => revision + 1)
                }}>重试</button>
              </ReportMessage>
            : <ReportMessage loading title="正在读取报告" />)}
        </Report>
      </div>
    </main>
  </>
}
