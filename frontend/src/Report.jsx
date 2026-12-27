import { memo, useEffect, useRef, useState } from 'react'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { toJsxRuntime } from 'hast-util-to-jsx-runtime'
import { BookOpen, Check, Copy, Download, FileText, List, LoaderCircle } from 'lucide-react'

const components = {
  a: ({ href, ...props }) => {
    const external = /^(https?:)?\/\//i.test(href ?? '')
    const allowed = external || /^(#|mailto:)/i.test(href ?? '')
    return <a {...props} href={allowed ? href : undefined}
      target={external ? '_blank' : undefined} rel={external ? 'noreferrer' : undefined} />
  },
  img: (props) => <img {...props} loading="lazy" referrerPolicy="no-referrer" />,
  table: (props) => <div className="table-scroll" tabIndex={0} role="region" aria-label="报告表格">
    <table {...props} />
  </div>,
}

const ReportBlock = memo(function ReportBlock({ block }) {
  return <section className="report-block">
    {toJsxRuntime(block, { Fragment, jsx, jsxs, components })}
  </section>
})

function Outline({ headings }) {
  const [anchor, setAnchor] = useState(() => location.hash.slice(1))

  useEffect(() => {
    const onHashChange = () => setAnchor(location.hash.slice(1))
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  const level = headings.some((heading) => heading.level === 2)
    ? 2
    : headings[0]?.level ?? 2
  const entries = headings.filter((heading) => heading.text &&
    (heading.level === level || heading.level === level + 1))
  if (!entries.length) return null
  const active = entries.some(({ id }) => id === anchor) ? anchor : entries[0].id

  return <nav className="outline" aria-label="报告目录">
    <h3><List size={16} aria-hidden="true" /> 报告目录</h3>
    <ul>
      {entries.map(({ id, text, level: depth }) => <li key={id} className={depth > level ? 'subheading' : ''}>
        <a href={`#${id}`} aria-current={active === id ? 'location' : undefined} title={text}>{text}</a>
      </li>)}
    </ul>
  </nav>
}

const ReportBody = memo(function ReportBody({ markdown }) {
  const [parsed, setParsed] = useState(null)
  const article = useRef(null)

  useEffect(() => {
    const worker = new Worker(new URL('./report.worker.js', import.meta.url), { type: 'module' })
    const publish = (result) => {
      setParsed(result)
      worker.terminate()
    }
    worker.onmessage = ({ data }) => publish(data)
    worker.onerror = () => publish({ error: true })
    worker.postMessage(markdown)
    return () => worker.terminate()
  }, [markdown])

  useEffect(() => {
    if (!parsed || parsed.error) return
    let frame
    function keepAnchorVisible() {
      cancelAnimationFrame(frame)
      const target = document.getElementById(location.hash.slice(1))
      if (!target || !article.current?.contains(target)) return

      // A jump can reveal blocks whose real heights differ from their
      // placeholders, shifting the destination after the browser's first scroll.
      let attempts = 0
      let visibleFrames = 0
      function settle() {
        const rect = target.getBoundingClientRect()
        if (rect.top < 0 || rect.top > window.innerHeight - 24) {
          target.scrollIntoView({ block: 'start' })
          visibleFrames = 0
        } else {
          visibleFrames += 1
        }
        if (++attempts < 8 && visibleFrames < 2) frame = requestAnimationFrame(settle)
      }
      frame = requestAnimationFrame(settle)
    }
    keepAnchorVisible()
    window.addEventListener('hashchange', keepAnchorVisible)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('hashchange', keepAnchorVisible)
    }
  }, [parsed])

  if (!parsed) return <ReportMessage loading title="正在整理报告目录" />
  if (parsed.error) return <ReportMessage title="报告预览加载失败" detail="可用上方的下载按钮保存原文。" />

  return <div className="report-grid">
    <article className="prose" aria-label="报告正文" ref={article}>
      {parsed.blocks.map((block, index) => <ReportBlock key={index} block={block} />)}
    </article>
    <Outline headings={parsed.headings} />
  </div>
})

export function ReportMessage({ loading, title, detail, children }) {
  const Icon = loading ? LoaderCircle : BookOpen
  return <div className="report-message" role="status">
    <span className="message-icon"><Icon className={loading ? 'spin' : ''} size={25} aria-hidden="true" /></span>
    <h3>{title}</h3>
    {detail && <p>{detail}</p>}
    {children}
  </div>
}

export default function Report({ markdown, filename, badge, kind, children }) {
  const [copyStatus, setCopyStatus] = useState('')

  useEffect(() => {
    if (!copyStatus) return
    const timeout = setTimeout(() => setCopyStatus(''), 2400)
    return () => clearTimeout(timeout)
  }, [copyStatus])

  async function copyReport() {
    try {
      await navigator.clipboard.writeText(markdown)
      setCopyStatus('已复制')
    } catch {
      setCopyStatus('复制失败')
    }
  }

  function downloadReport() {
    const url = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return <section className="card report-card" aria-labelledby="report-title">
    <header className="report-toolbar">
      <div className="report-title">
        <span className="title-icon"><FileText size={18} aria-hidden="true" /></span>
        <h2 id="report-title">研究报告</h2>
        {badge && <span className={`badge badge-${kind}`}>{badge}</span>}
      </div>
      {markdown && <div className="report-actions">
        <button type="button" className="button button-quiet" onClick={copyReport} aria-label="复制 Markdown">
          {copyStatus === '已复制' ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
          <span aria-live="polite">{copyStatus || '复制'}</span>
        </button>
        <button type="button" className="button button-secondary" onClick={downloadReport}>
          <Download size={16} aria-hidden="true" /> 下载 MD
        </button>
      </div>}
    </header>
    {kind === 'candidate' && <p className="candidate-note" role="status">此运行生成了候选报告，质量检查未达到发布条件。</p>}
    {markdown ? <ReportBody markdown={markdown} /> : children}
  </section>
}
