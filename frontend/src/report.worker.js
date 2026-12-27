import rehypeRaw from 'rehype-raw'
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize'
import remarkGfm from 'remark-gfm'
import remarkParse from 'remark-parse'
import remarkRehype from 'remark-rehype'
import { unified } from 'unified'

// The pipeline emits HTML anchors for evidence IDs. Allow those and generated
// footnotes, while keeping arbitrary HTML IDs and executable markup out.
const schema = {
  ...defaultSchema,
  clobber: ['name'],
  attributes: {
    ...defaultSchema.attributes,
    '*': [
      ...defaultSchema.attributes['*'].filter((attribute) => attribute !== 'id'),
      ['id', /^ref-e\d{3}$/, /^user-content-fn(?:ref)?-.+$/, 'footnote-label'],
    ],
  },
}

const parser = unified()
  .use(remarkParse)
  .use(remarkGfm)
  .use(remarkRehype, { allowDangerousHtml: true })
  .use(rehypeRaw, { tagfilter: true })
  .use(rehypeSanitize, schema)

const headingPattern = /^h[1-6]$/

function headingText(node) {
  if (node.type === 'text') return node.value
  if (node.tagName === 'img') return node.properties.alt || ''
  return node.children?.map(headingText).join('') ?? ''
}

self.onmessage = ({ data: markdown }) => {
  try {
    const root = parser.runSync(parser.parse(markdown))
    const blocks = []
    const headings = []
    let block = { type: 'root', children: [] }

    for (const node of root.children) {
      if (node.type === 'text' && !node.value.trim()) continue
      const isHeading = headingPattern.test(node.tagName ?? '')
      if ((isHeading || block.children.length >= 32) && block.children.length) {
        blocks.push(block)
        block = { type: 'root', children: [] }
      }
      if (isHeading) {
        const id = node.properties.id || `report-heading-${headings.length + 1}`
        node.properties.id = id
        headings.push({ id, level: Number(node.tagName[1]), text: headingText(node).trim() })
      }
      block.children.push(node)
    }
    if (block.children.length) blocks.push(block)
    self.postMessage({ blocks, headings })
  } catch {
    self.postMessage({ error: true })
  }
}
