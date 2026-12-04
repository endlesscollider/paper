import fs from 'node:fs'
import path from 'node:path'
import { execSync } from 'node:child_process'
import matter from 'gray-matter'

export interface SeriesMeta {
  id: string
  totalChapters: number
  dir: string
}

export interface ArticleMeta {
  title: string
  link: string
  order: number
  tags: string[]
  category: string
  star: number
  date: string
  // 收录时间：文章第一次进仓库的时间，用来排"最新收录"。
  // 不用"最后改动时间"——批量改格式/补图会把旧文章顶到前面。
  createdAt: number
  // 文件创建时间，只在 createdAt 打平时做次级排序
  birthAt: number
  series?: SeriesMeta
}

// 扫描全部内容目录，让 /tags 全局搜索和各目录首页都能拿到完整数据
const SCAN_DIRS = [
  { dir: '论文综述', base: '/论文综述' },
  { dir: '工程实践', base: '/工程实践' },
  { dir: '工程项目', base: '/工程项目' },
  { dir: '前置知识', base: '/前置知识' },
  { dir: '硬件基础', base: '/硬件基础' },
  { dir: '数据集', base: '/数据集' },
  { dir: '系列', base: '/系列', indexOnly: true }, // 系列目录只取各系列的 index.md
]

const _repoRoot = path.resolve(__dirname, '../../')
let _gitFirstAdd: Map<string, number> | null = null

/**
 * 一次性批量读取每个文件"第一次被提交进仓库"的时间，缓存到内存。
 * git log 是按时间倒序输出的，同一路径只在"新增"那一次出现，
 * 但文件可能被删掉又加回来，所以后来出现的（更早的）时间覆盖前面的，
 * 最终留下最早的那次新增时间 = 文章的收录时间。
 */
function _buildGitFirstAdd(): void {
  if (_gitFirstAdd) return
  const times = new Map<string, number>()
  try {
    const out = execSync(
      'git -c core.quotePath=false log --diff-filter=A --no-merges --pretty=format:"MARK %ct" --name-only',
      { cwd: _repoRoot, encoding: 'utf-8', maxBuffer: 64 * 1024 * 1024 }
    )
    let ts = 0
    for (const line of out.split('\n')) {
      const t = line.trim()
      if (!t) continue
      const m = t.match(/^MARK (\d+)$/)
      if (m) { ts = parseInt(m[1], 10) * 1000; continue }
      // 倒序遍历，后出现的更早，覆盖前值
      if (ts) times.set(t, ts)
    }
  } catch {}
  _gitFirstAdd = times
}

function _birthMs(p: string): number {
  try {
    const st = fs.statSync(p)
    // 有些文件系统不支持创建时间，会返回 0，退回修改时间
    return st.birthtimeMs || st.mtimeMs
  } catch {}
  return 0
}

/**
 * 文章的收录时间，按优先级取：
 * 1. frontmatter 里写了 date（写作日期）→ 用它，最准，也不受文件拷贝影响
 * 2. 已经在仓库里的文件 → 第一次提交进仓库的时间（git log --diff-filter=A）
 * 3. 还没提交过的新文件 → 文件创建时间（birthtime），没有就退回修改时间
 * 这些都不会因为后来批量改格式、补配图而变，旧文章不会被顶到"最新"前面。
 *
 * 注意 date 的语义不统一：多数文章写的是成稿日期（2026 年），
 * 但数据集那几篇和个别论文写的是原始论文的发表年份（2016–2025）。
 * 所以只把落在合理区间内的 date 当成稿日期，更早的一律退回文件时间。
 */
const _DATE_MIN = Date.UTC(2026, 0, 1)
const _DATE_MAX_MARGIN = 2 * 24 * 3600 * 1000

function _frontmatterDate(data: any): number {
  if (!data?.date) return 0
  const v = data.date instanceof Date ? data.date : new Date(String(data.date))
  const t = v.getTime()
  if (isNaN(t)) return 0
  if (t < _DATE_MIN || t > Date.now() + _DATE_MAX_MARGIN) return 0
  return t
}

function getCreatedAt(filePath: string, data?: any): number {
  const fm = _frontmatterDate(data)
  if (fm) return fm
  const rel = path.relative(_repoRoot, filePath)
  const ts = _gitFirstAdd?.get(rel)
  if (ts) return ts
  return _birthMs(filePath)
}

function scanDir(dir: string, base: string, indexOnly = false): ArticleMeta[] {
  const fullDir = path.resolve(__dirname, '../../', dir)
  if (!fs.existsSync(fullDir)) return []

  // 系列目录：只扫描各子文件夹中的 index.md
  if (indexOnly) {
    const subdirs = fs.readdirSync(fullDir).filter(f => {
      const full = path.join(fullDir, f)
      return fs.statSync(full).isDirectory()
    })

    return subdirs.map(sub => {
      const indexFile = path.join(fullDir, sub, 'index.md')
      if (!fs.existsSync(indexFile)) return null
      try {
        const content = fs.readFileSync(indexFile, 'utf-8')
        const { data } = matter(content)
        if (data.hidden) return null

        const seriesMeta: SeriesMeta | undefined = data.series
          ? { id: data.series.id, totalChapters: data.series.totalChapters, dir: `${base}/${sub}` }
          : undefined

        return {
          title: data.title || sub.replace(/_/g, ' '),
          link: `${base}/${sub}/`,
          order: data.order ?? 999,
          tags: data.tags ?? [],
          category: data.category ?? '系列',
          star: data.star ?? 3,
          date: data.date ?? '',
          createdAt: getCreatedAt(indexFile, data),
          birthAt: _birthMs(indexFile),
          series: seriesMeta,
        } as ArticleMeta
      } catch (e: any) {
        // 单个文件坏了（比如 frontmatter 写错）只跳过它自己，
        // 不能让一篇文章把整个文章列表搞挂
        console.warn(`[articles.data] 跳过解析失败的文件 系列/${sub}/index.md:`, e?.message ?? e)
        return null
      }
    }).filter(Boolean) as ArticleMeta[]
  }

  const files = fs.readdirSync(fullDir).filter(f => f.endsWith('.md') && f !== 'index.md')

  return files.map(file => {
    try {
      const content = fs.readFileSync(path.join(fullDir, file), 'utf-8')
      const { data } = matter(content)
      // 隐藏的文章不出现在卡片列表中（系列章节用）
      if (data.hidden) return null
      const slug = file.replace(/\.md$/, '')

      const seriesMeta: SeriesMeta | undefined = data.series
        ? { id: data.series.id, totalChapters: data.series.totalChapters, dir: data.series.dir }
        : undefined

      return {
        title: data.title || slug.replace(/^\d+[a-z]?_/, '').replace(/_/g, ' '),
        link: `${base}/${slug}`,
        order: data.order ?? 999,
        tags: data.tags ?? [],
        category: data.category ?? inferCategory(dir),
        star: data.star ?? 3,
        date: data.date ?? '',
        createdAt: getCreatedAt(path.join(fullDir, file), data),
        birthAt: _birthMs(path.join(fullDir, file)),
        series: seriesMeta,
      } as ArticleMeta
    } catch (e: any) {
      console.warn(`[articles.data] 跳过解析失败的文件 ${dir}/${file}:`, e?.message ?? e)
      return null
    }
  }).filter(Boolean) as ArticleMeta[]
}

function inferCategory(dir: string): string {
  if (dir.includes('工程实践')) return '工程实践'
  if (dir.includes('工程项目')) return '工程项目'
  if (dir.includes('前置知识')) return '前置知识'
  if (dir.includes('硬件基础')) return '硬件基础'
  return '综述'
}

declare const data: ArticleMeta[]
export { data }

export default {
  // dev 模式下监听这些内容文件，任何新增/修改/删除都会让 VitePress
  // 重新执行 load() 并刷新页面，"最新收录"不再需要重启服务器才更新。
  // 路径相对本文件所在目录（.vitepress/theme/）。
  watch: [
    '../../论文综述/*.md',
    '../../工程实践/*.md',
    '../../工程项目/*.md',
    '../../前置知识/*.md',
    '../../硬件基础/*.md',
    '../../数据集/*.md',
    '../../系列/*/index.md',
  ],
  load(): ArticleMeta[] {
    _buildGitFirstAdd()
    const all: ArticleMeta[] = []
    for (const { dir, base, indexOnly } of SCAN_DIRS as Array<{ dir: string; base: string; indexOnly?: boolean }>) {
      all.push(...scanDir(dir, base, indexOnly))
    }
    return all.sort((a, b) => a.order - b.order || a.link.localeCompare(b.link))
  }
}
