import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'

export interface PrereqMeta {
  title: string
  link: string
  order: number
  /** 分类内的教学顺序（学习阶段内先读什么），未设置的目录没有这个概念 */
  topicOrder: number | null
  tags: string[]
  category: string
}

function scanPrereqs(): PrereqMeta[] {
  const fullDir = path.resolve(__dirname, '../../前置知识')
  if (!fs.existsSync(fullDir)) return []

  const files = fs.readdirSync(fullDir).filter(f => f.endsWith('.md') && f !== 'index.md')

  return files.map(file => {
    try {
      const content = fs.readFileSync(path.join(fullDir, file), 'utf-8')
      const { data } = matter(content)
      if (data.hidden) return null
      const slug = file.replace(/\.md$/, '')
      return {
        title: data.title || slug.replace(/^\d+[a-z]?_前置知识_/, '').replace(/_/g, ' '),
        link: `/前置知识/${slug}`,
        order: data.order ?? 999,
        topicOrder: data.topicOrder ?? null,
        tags: data.tags ?? [],
        category: data.category ?? '前置知识',
      } as PrereqMeta
    } catch (e: any) {
      // 单个文件解析失败只跳过它自己，不拖垮整个列表
      console.warn(`[prereqs.data] 跳过解析失败的文件 前置知识/${file}:`, e?.message ?? e)
      return null
    }
  }).filter(Boolean) as PrereqMeta[]
}

declare const data: PrereqMeta[]
export { data }

export default {
  // dev 模式下监听内容文件，新增/修改/删除自动重算并刷新页面
  watch: ['../../前置知识/*.md'],
  load(): PrereqMeta[] {
    return scanPrereqs().sort((a, b) => a.order - b.order || a.link.localeCompare(b.link))
  }
}
