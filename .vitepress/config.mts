import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'
import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'
import { refSectionsPlugin } from './refSectionsPlugin.mts'
import * as searchTokenizer from './searchTokenizer.mts'

// --- Sidebar 缓存（本地开发加速）---
// 原理：每次启动只用 statSync 检查 mtime/size，生成 fingerprint。
// fingerprint 不变则直接读 JSON 缓存，不重新解析任何 .md 文件。
// fingerprint 变了（新增/修改文章）才对该目录重新扫描，其余目录仍走缓存。

const SIDEBAR_CACHE_FILE = path.resolve(__dirname, 'cache', 'sidebar-cache.json')

interface _CacheEntry { fingerprint: string; data: unknown }
let _sidebarCache: Record<string, _CacheEntry> = {}
let _sidebarCacheDirty = false

function _loadSidebarCache(): void {
  try {
    if (fs.existsSync(SIDEBAR_CACHE_FILE))
      _sidebarCache = JSON.parse(fs.readFileSync(SIDEBAR_CACHE_FILE, 'utf-8'))
  } catch { _sidebarCache = {} }
}

function _saveSidebarCache(): void {
  if (!_sidebarCacheDirty) return
  try {
    const dir = path.dirname(SIDEBAR_CACHE_FILE)
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(SIDEBAR_CACHE_FILE, JSON.stringify(_sidebarCache))
  } catch {}
}

/** stat-only walk：只看文件路径/mtime/size，不读内容，速度比 readFileSync 快 10–20x */
function _fingerprint(dir: string): string {
  const root = path.resolve(__dirname, '..', dir)
  if (!fs.existsSync(root)) return ''
  const parts: string[] = []
  function walk(d: string, depth: number) {
    if (depth > 3) return
    let entries: string[]
    try { entries = fs.readdirSync(d).sort() } catch { return }
    for (const e of entries) {
      const p = path.join(d, e)
      let s: fs.Stats
      try { s = fs.statSync(p) } catch { continue }
      if (s.isDirectory()) { parts.push(`D:${e}`); walk(p, depth + 1) }
      else if (e.endsWith('.md')) parts.push(`F:${e}:${s.mtimeMs}:${s.size}`)
    }
  }
  walk(root, 0)
  return parts.join('|')
}

function _cachedSidebar<T>(key: string, dir: string, compute: () => T): T {
  const fp = _fingerprint(dir)
  const hit = _sidebarCache[key]
  if (hit && hit.fingerprint === fp) return hit.data as T
  const data = compute()
  _sidebarCache[key] = { fingerprint: fp, data }
  _sidebarCacheDirty = true
  return data
}

_loadSidebarCache()
process.on('exit', _saveSidebarCache)

// --- 自动 sidebar 生成 ---

interface SidebarItem {
  text: string
  link?: string
  collapsed?: boolean
  items?: SidebarItem[]
}

interface SidebarGroup {
  text: string
  collapsed?: boolean
  items: SidebarItem[]
}

/**
 * 从 markdown 正文中解析"知识链接"区域的链接
 * 格式: - [标题](链接) — 描述
 */
function parseReferencesFromContent(content: string): SidebarItem[] {
  const refs: SidebarItem[] = []
  // 匹配 **知识链接** 区域
  const sectionMatch = content.match(/\*\*知识链接\*\*[：:]?\s*\n([\s\S]*?)(?:\n---|\n##|\n\*\*[^知]|$)/)
  if (!sectionMatch) return refs

  const section = sectionMatch[1]
  // 匹配 markdown 链接: - [title](link)
  const linkRegex = /\[([^\]]+)\]\(([^)]+)\)/g
  let match: RegExpExecArray | null
  while ((match = linkRegex.exec(section)) !== null) {
    refs.push({ text: match[1], link: match[2] })
  }
  return refs
}

/**
 * 为指定目录生成 per-article sidebar：每篇文章的 sidebar 只显示它自己的知识链接
 * 同时返回目录首页的分组式 sidebar
 */
function scanArticleSidebar(dir: string, base: string): Record<string, SidebarGroup[]> {
  const fullDir = path.resolve(__dirname, '..', dir)
  if (!fs.existsSync(fullDir)) return {}

  const result: Record<string, SidebarGroup[]> = {}
  const files = fs.readdirSync(fullDir).filter(f => f.endsWith('.md') && f !== 'index.md')

  const articlesForIndex: Array<{
    title: string
    link: string
    order: number
    category: string
  }> = []

  for (const file of files) {
    const filePath = path.join(fullDir, file)
    const raw = fs.readFileSync(filePath, 'utf-8')
    const { data, content } = matter(raw)
    const slug = file.replace(/\.md$/, '')
    const link = `${base}/${slug}`
    const title = data.title || slug.replace(/^\d+[a-z]?_/, '').replace(/_/g, ' ')

    articlesForIndex.push({
      title,
      link,
      order: data.order ?? 999,
      category: data.category ?? '未分类',
    })

    // 为每篇文章生成独立的 sidebar（显示知识链接）
    const refs = parseReferencesFromContent(raw)
    const groups: SidebarGroup[] = [
      {
        text: '📄 当前文章',
        collapsed: false,
        items: [{ text: title, link }]
      }
    ]

    if (refs.length > 0) {
      groups.push({
        text: '🔗 知识链接',
        collapsed: false,
        items: refs
      })
    }

    // 返回目录首页入口
    groups.push({
      text: '📚 返回目录',
      collapsed: false,
      items: [{ text: `← ${dir}`, link: `${base}/` }]
    })

    result[link] = groups
  }

  // 目录首页（index.md）的 sidebar：按 category 分组显示所有文章列表
  // 每日快报按时间倒序（最新在前），其他按 order 升序
  if (dir === '每日快报') {
    articlesForIndex.sort((a, b) => b.order - a.order || b.link.localeCompare(a.link))
  } else {
    articlesForIndex.sort((a, b) => a.order - b.order || a.link.localeCompare(b.link))
  }
  const groups = new Map<string, typeof articlesForIndex>()
  for (const article of articlesForIndex) {
    const cat = article.category
    if (!groups.has(cat)) groups.set(cat, [])
    groups.get(cat)!.push(article)
  }

  result[`${base}/`] = Array.from(groups.entries()).map(([category, items]) => ({
    text: category,
    collapsed: false,
    items: items.map(a => ({ text: a.title, link: a.link }))
  }))

  return result
}

/**
 * 前置知识目录的分组显示顺序 = 学习路径顺序。
 * 十个方向（数学→深度学习→生成→强化学习→机器人→物理→视觉→平台→量化），
 * 每个方向内部再按学习阶段细分；阶段内文章按 frontmatter 的 topicOrder 排教学顺序。
 * 未列出的分组按字母序排在最后。
 * 新增阶段分类时在这里补一行，并同步 前置知识/index.md 的 group-order。
 */
const PREREQ_GROUP_ORDER = [
  '学习路线',
  '数学基础·概率与统计',
  '数学基础·线性代数与优化',
  '深度学习·网络基础与损失',
  '深度学习·优化器与初始化',
  '深度学习·Transformer与LLM',
  '深度学习·分布式与效率',
  '深度学习·微调与持续学习',
  '生成模型·扩散与Flow基础',
  '强化学习·经典算法',
  '强化学习·离线与策略提取',
  '强化学习·生成策略微调',
  '机器人学·运动学与动力学',
  '机器人学·VLA与数据',
  '物理仿真·刚体与动力学',
  '物理仿真·碰撞与接触',
  '物理仿真·数值求解',
  '物理仿真·柔体与连续力学',
  '物理仿真·控制与辨识',
  '物理仿真·学习型仿真',
  '视觉与3D·相机与几何',
  '视觉与3D·重建与表征',
  '视觉与3D·视觉基础模型',
  '仿真平台与资产',
  '量化金融',
]

/**
 * 旧的 scanSidebar 保留给前置知识等仍需要完整目录的页面
 */
function scanSidebar(dir: string, base: string): SidebarGroup[] {
  const fullDir = path.resolve(__dirname, '..', dir)
  if (!fs.existsSync(fullDir)) return []

  const files = fs.readdirSync(fullDir).filter(f => f.endsWith('.md') && f !== 'index.md')

  const articles = files.map(file => {
    const content = fs.readFileSync(path.join(fullDir, file), 'utf-8')
    const { data } = matter(content)
    const slug = file.replace(/\.md$/, '')
    return {
      title: data.title || slug.replace(/^\d+[a-z]?_/, '').replace(/_/g, ' '),
      link: `${base}/${slug}`,
      order: data.order ?? 999,
      // topicOrder：同一分类内的教学顺序（学习阶段内先读什么后读什么）。
      // 没有该字段的目录（论文综述等）退回 order（写作批次顺序）。
      topicOrder: data.topicOrder ?? null,
      category: data.category ?? '未分类',
    }
  })

  // 按 category 分组
  const groups = new Map<string, typeof articles>()
  for (const article of articles) {
    const cat = article.category
    if (!groups.has(cat)) groups.set(cat, [])
    groups.get(cat)!.push(article)
  }

  // 组内排序：有 topicOrder（教学顺序）优先，否则退回 order（写作批次顺序）
  for (const list of groups.values()) {
    list.sort(
      (a, b) =>
        (a.topicOrder ?? a.order) - (b.topicOrder ?? b.order) ||
        a.order - b.order ||
        a.link.localeCompare(b.link)
    )
  }

  // 分组排序：PREREQ_GROUP_ORDER 里显式列出的按列出顺序（学习路径顺序），未列出的按字母序排在后面
  const catRank = (cat: string) => {
    const i = PREREQ_GROUP_ORDER.indexOf(cat)
    return i === -1 ? Number.MAX_SAFE_INTEGER : i
  }
  const sortedCats = [...groups.keys()].sort(
    (a, b) => catRank(a) - catRank(b) || a.localeCompare(b)
  )

  return sortedCats.map(category => ({
    text: category,
    // 方向·阶段分组多达 25 个，默认全部收起，只展开「学习路线」导航入口，
    // 读者点开自己方向的那一组，避免 sidebar 长到显示不全
    collapsed: category !== '学习路线',
    items: groups.get(category)!.map(a => ({ text: a.title, link: a.link }))
  }))
}

/**
 * 从系列 index.md 的"## 章节目录"区域解析"第N部分：标题"分组信息。
 * 兼容两种写法：
 *   1. 表格内的加粗分组行： | **第一部分：全局认知** | | |
 *   2. 三级标题分组：       ### 第一部分：设计哲学与全局架构
 * 返回：每个分组标题的出现顺序（partOrder），以及章节号 -> 分组标题的映射
 */
function parseSeriesPartsFromIndex(content: string): {
  partOrder: string[]
  chapterPart: Map<number, string>
} {
  const partOrder: string[] = []
  const chapterPart = new Map<number, string>()
  const lines = content.split('\n')

  let inSection = false
  let currentPart: string | null = null

  for (const line of lines) {
    if (/^##\s+章节目录/.test(line)) {
      inSection = true
      continue
    }
    if (!inSection) continue
    // 遇到下一个二级标题，说明"章节目录"区域结束
    if (/^##\s+/.test(line) && !/^##\s+章节目录/.test(line)) break

    // 三级/四级标题式分组： ### 第一部分：xxx
    let m = line.match(/^#{3,4}\s*(第[一二三四五六七八九十百]+部分[:：].*)$/)
    if (m) {
      currentPart = m[1].trim()
      if (!partOrder.includes(currentPart)) partOrder.push(currentPart)
      continue
    }

    // 表格加粗行式分组： | **第一部分：xxx** | | |
    m = line.match(/^\|\s*\*\*(第[一二三四五六七八九十百]+部分[:：][^*]*)\*\*\s*\|/)
    if (m) {
      currentPart = m[1].trim()
      if (!partOrder.includes(currentPart)) partOrder.push(currentPart)
      continue
    }

    // 章节行： | 01 | [标题](链接) | ... |
    m = line.match(/^\|\s*(\d+)\s*\|\s*\[([^\]]+)\]\(([^)]+)\)/)
    if (m && currentPart) {
      chapterPart.set(parseInt(m[1], 10), currentPart)
    }
  }

  return { partOrder, chapterPart }
}

/**
 * 扫描系列文章子目录，为每个系列生成 sidebar。
 * 如果该系列的 index.md 中定义了"第N部分"分组，则 sidebar 按分组显示
 * 二级层级（系列 → 部分 → 章节），并给每章加上两位数序号前缀，
 * 让读者一眼看出章节顺序和所属阶段。
 */
function scanSeriesSidebar(): Record<string, SidebarGroup[]> {
  const seriesRoot = path.resolve(__dirname, '..', '系列')
  if (!fs.existsSync(seriesRoot)) return {}

  const result: Record<string, SidebarGroup[]> = {}
  const subdirs = fs.readdirSync(seriesRoot).filter(f => {
    return fs.statSync(path.join(seriesRoot, f)).isDirectory()
  })

  for (const sub of subdirs) {
    const subDir = path.join(seriesRoot, sub)
    const files = fs.readdirSync(subDir).filter(f => f.endsWith('.md'))

    // 读取 index.md 获取系列标题 + 分组信息
    const indexFile = path.join(subDir, 'index.md')
    let seriesTitle = sub.replace(/_/g, ' ')
    let partOrder: string[] = []
    let chapterPart = new Map<number, string>()
    if (fs.existsSync(indexFile)) {
      const raw = fs.readFileSync(indexFile, 'utf-8')
      const { data, content } = matter(raw)
      seriesTitle = data.title || seriesTitle
      const parsed = parseSeriesPartsFromIndex(content)
      partOrder = parsed.partOrder
      chapterPart = parsed.chapterPart
    }

    // 章节文件（排除 index.md），带上两位数序号前缀方便识别顺序
    const chapters = files
      .filter(f => f !== 'index.md')
      .map(file => {
        const content = fs.readFileSync(path.join(subDir, file), 'utf-8')
        const { data } = matter(content)
        const slug = file.replace(/\.md$/, '')
        const chapterNum: number = data.order ?? (data.series?.chapter ?? 999)
        const rawTitle = data.title || slug.replace(/^\d+[a-z]?_/, '').replace(/_/g, ' ')
        const numLabel = chapterNum < 1000 ? String(chapterNum).padStart(2, '0') : ''
        return {
          title: numLabel ? `${numLabel}. ${rawTitle}` : rawTitle,
          link: `/系列/${sub}/${slug}`,
          order: chapterNum,
          part: chapterPart.get(chapterNum) ?? null,
        }
      })
      .sort((a, b) => a.order - b.order)

    let items: SidebarItem[]
    if (partOrder.length > 0) {
      // 按"第N部分"分组，未被任何分组覆盖的章节归到"其他章节"
      const grouped = new Map<string, typeof chapters>()
      const ungrouped: typeof chapters = []
      for (const c of chapters) {
        if (c.part) {
          if (!grouped.has(c.part)) grouped.set(c.part, [])
          grouped.get(c.part)!.push(c)
        } else {
          ungrouped.push(c)
        }
      }
      items = [
        { text: '系列概览', link: `/系列/${sub}/` },
        ...partOrder
          .filter(p => grouped.has(p))
          .map(p => ({
            text: p,
            collapsed: false,
            items: grouped.get(p)!.map(c => ({ text: c.title, link: c.link })),
          })),
        ...(ungrouped.length > 0
          ? [{
              text: '其他章节',
              collapsed: false,
              items: ungrouped.map(c => ({ text: c.title, link: c.link })),
            }]
          : []),
      ]
    } else {
      // 没有分组信息：保持扁平列表，但仍然带序号前缀
      items = [
        { text: '系列概览', link: `/系列/${sub}/` },
        ...chapters.map(c => ({ text: c.title, link: c.link })),
      ]
    }

    result[`/系列/${sub}/`] = [
      {
        text: seriesTitle,
        collapsed: false,
        items,
      }
    ]
  }

  return result
}

/**
 * 为系列总索引页（/系列/index.md）生成 sidebar，列出所有系列
 */
function scanSeriesIndexSidebar(): SidebarGroup[] {
  const seriesRoot = path.resolve(__dirname, '..', '系列')
  if (!fs.existsSync(seriesRoot)) return []

  const subdirs = fs.readdirSync(seriesRoot).filter(f => {
    return fs.statSync(path.join(seriesRoot, f)).isDirectory()
  })

  const items: SidebarItem[] = subdirs.map(sub => {
    const indexFile = path.join(seriesRoot, sub, 'index.md')
    let title = sub.replace(/_/g, ' ')
    if (fs.existsSync(indexFile)) {
      const { data } = matter(fs.readFileSync(indexFile, 'utf-8'))
      title = data.title || title
    }
    return { text: title, link: `/系列/${sub}/` }
  })

  return [
    {
      text: '📖 全部系列',
      collapsed: false,
      items,
    }
  ]
}

/**
 * 转义 LaTeX 源码，使其可以安全地放进 HTML 属性（data-tex="..."）
 */
function escapeTexForAttr(tex: string): string {
  return tex
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

// --- 配置 ---

export default withMermaid(defineConfig({
  title: '机器人学习笔记',
  description: '从 Transformer 到 ACT/VLA，从行为克隆到 RL 微调',
  lang: 'zh-CN',
  base: process.env.GITHUB_ACTIONS ? '/paper/' : '/',
  cleanUrls: true,
  // 排障开关：BUILD_EXCLUDE='/系列/**,/论文综述/**' 可在构建时排除部分内容，用于定位 OOM
  srcExclude: process.env.BUILD_EXCLUDE ? process.env.BUILD_EXCLUDE.split(',') : undefined,

  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      {
        text: '论文阅读',
        items: [
          { text: '论文综述', link: '/论文综述/' },
          { text: '论文精读', link: '/论文综述/#论文精读' },
        ]
      },
      { text: '前置知识', link: '/前置知识/' },
      {
        text: '工程笔记',
        items: [
          { text: '工程实践', link: '/工程实践/' },
          { text: '工程项目', link: '/工程项目/' },
        ]
      },
      { text: '数据集', link: '/数据集/' },
      { text: '系列文章', link: '/系列/' },
      { text: '硬件基础', link: '/硬件基础/' },
      { text: '每日快报', link: '/每日快报/' },
      { text: '🧭 找文章', link: '/tags' },
    ],

    sidebar: {
      '/前置知识/': _cachedSidebar('前置知识', '前置知识', () => scanSidebar('前置知识', '/前置知识')),
      '/硬件基础/': _cachedSidebar('硬件基础', '硬件基础', () => scanSidebar('硬件基础', '/硬件基础')),
      // 数据集
      ..._cachedSidebar('数据集', '数据集', () => scanArticleSidebar('数据集', '/数据集')),
      // 论文综述、工程实践、工程项目：每篇文章 sidebar 只显示知识链接
      ..._cachedSidebar('论文综述', '论文综述', () => scanArticleSidebar('论文综述', '/论文综述')),
      ..._cachedSidebar('工程实践', '工程实践', () => scanArticleSidebar('工程实践', '/工程实践')),
      ..._cachedSidebar('工程项目', '工程项目', () => scanArticleSidebar('工程项目', '/工程项目')),
      ..._cachedSidebar('每日快报', '每日快报', () => scanArticleSidebar('每日快报', '/每日快报')),
      // 系列文章：sidebar 显示系列章节目录
      // 注意：系列子目录的 key（如 /系列/xxx/）必须在 '/系列/' 之前展开，
      // 否则 VitePress 的 startsWith 最长前缀匹配会优先命中子目录 key
      ..._cachedSidebar('系列', '系列', () => scanSeriesSidebar()),
      // 系列总索引页的 sidebar
      '/系列/': _cachedSidebar('系列-index', '系列', () => scanSeriesIndexSidebar()),

      '/transformer_vla_tutorial/': [
        {
          text: 'Transformer & VLA 教程',
          collapsed: false,
          items: [
            { text: '教程简介', link: '/transformer_vla_tutorial/' },
            { text: '学习大纲', link: '/transformer_vla_tutorial/SYLLABUS' },
            { text: '学习方法', link: '/transformer_vla_tutorial/HOW_TO_STUDY' },
          ]
        },
        {
          text: '正文章节',
          collapsed: false,
          items: [
            { text: '00 全局地图', link: '/transformer_vla_tutorial/chapters/00_big_picture' },
            { text: '01 机器学习最小基础', link: '/transformer_vla_tutorial/chapters/01_ml_minimum' },
            { text: '02 Attention 手算', link: '/transformer_vla_tutorial/chapters/02_attention_by_hand' },
            { text: '03 Transformer 架构', link: '/transformer_vla_tutorial/chapters/03_transformer_architecture' },
            { text: '04 从语言到控制', link: '/transformer_vla_tutorial/chapters/04_from_language_to_control' },
            { text: '05 ACT: Action Chunking', link: '/transformer_vla_tutorial/chapters/05_act_action_chunking' },
            { text: '06 VLA Transformers', link: '/transformer_vla_tutorial/chapters/06_vla_transformers' },
          ]
        },
        {
          text: '练习答案',
          collapsed: true,
          items: [
            { text: '第 0 章答案', link: '/transformer_vla_tutorial/exercises/answers_00' },
            { text: '第 1 章答案', link: '/transformer_vla_tutorial/exercises/answers_01' },
            { text: '第 2 章答案', link: '/transformer_vla_tutorial/exercises/answers_02' },
            { text: '第 3 章答案', link: '/transformer_vla_tutorial/exercises/answers_03' },
            { text: '第 4 章答案', link: '/transformer_vla_tutorial/exercises/answers_04' },
            { text: '第 5 章答案', link: '/transformer_vla_tutorial/exercises/answers_05' },
            { text: '第 6 章答案', link: '/transformer_vla_tutorial/exercises/answers_06' },
          ]
        },
      ],
    },

    socialLinks: [
      // { icon: 'github', link: 'https://github.com/your-username/your-repo' }
    ],

    outline: {
      level: [2, 3],
      label: '目录'
    },

    search: {
      provider: 'local',
      options: {
        // 搜索只覆盖「文章标题 + 标签」,不索引正文,也不索引各级小节标题。
        // 尺寸实测(2026-11-18,952 篇文章):
        //   全文索引 24MB / 全部小节标题 6MB / 只有文章标题+标签 0.37MB。
        // 浏览器首次搜索要下载索引再建表,6MB 在慢网络下仍要卡几秒,
        // 0.37MB 任何网络都秒开。代价:搜不到小节标题,只搜到文章级。
        // 关掉详情视图:那个模式每次查询会把命中的整页 Vue 组件挂载一遍来截摘要,
        // 本站单篇文章极大,一旦用户点过切换按钮(localStorage 记住)每次敲字都卡几秒。
        disableDetailedView: true,
        // 私有钩子(vitepress 1.6.x 支持,非公开 API,升级时需检查):
        // _render 决定搜索插件从每页拿到的 HTML。这里只返回第一个 <h1>
        // 加一个藏起来的标签段落,正文被整个丢掉,所以索引里不会有正文。
        // 注意 vitepress 切分搜索节时会跳过内容为空的标题,所以必须留一段非空内容。
        _render: (
          md_src: string,
          env: { frontmatter?: { search?: boolean; title?: string; tags?: string[] } },
          md: { render: (s: string, e: unknown) => string }
        ) => {
          if (env.frontmatter?.search === false) return ''
          const html = md.render(md_src, env)
          // 真实渲染出的 h1 自带 header-anchor 锚点链接,vitepress 靠它切分标题
          const h1 =
            html.match(/<h1[^>]*>[\s\S]*?<\/h1>/)?.[0] ??
            (env.frontmatter?.title
              ? `<h1>${env.frontmatter.title}<a class="header-anchor" href="#"></a></h1>`
              : '')
          if (!h1) return ''
          // 标签塞进正文槽(text 字段),标题和标签都能搜,且一页只有一条结果
          const tags = env.frontmatter?.tags
          const tail = Array.isArray(tags) && tags.length
            ? `<p style="display:none">${tags.join(' ')}</p>`
            : '<p style="display:none">.</p>'
          return h1 + tail
        },
        miniSearch: {
          options: {
            // text 字段经上面的 _render 只剩标签,没有正文
            fields: ['title', 'text'],
            tokenize: searchTokenizer.tokenize,
            processTerm: searchTokenizer.processTerm
          }
        }
      }
    },

    docFooter: {
      prev: '上一篇',
      next: '下一篇'
    },

    lastUpdated: {
      text: '最后更新'
    }
  },

  // topics/index.md 中有些旧链接目标文件尚未迁移，暂时忽略
  ignoreDeadLinks: true,

  markdown: {
    lineNumbers: true,
    math: true,
    // 自定义 anchor slugify：去掉中文标点，使锚点链接可预测、易书写
    anchor: {
      slugify(str: string) {
        return str
          .trim()
          .toLowerCase()
          // 中文标点和引号替换为空格（后续统一转 -）
          .replace(/[、，。：；！？…""''（）【】《》"']/g, ' ')
          // 全角破折号 ——（\u2014）替换为空格
          .replace(/\u2014+/g, ' ')
          // 百分号替换为空（避免 decodeURI 误认为 percent-encoding）
          .replace(/%/g, '')
          // 空格替换为 -
          .replace(/\s+/g, '-')
          // 连续 - 合并
          .replace(/-{2,}/g, '-')
          // 去掉首尾 -
          .replace(/^-+|-+$/g, '')
      }
    },
    // 给每个公式的 <mjx-container> 注入 data-tex 属性，保存原始 LaTeX 源码。
    // MathJax 把公式渲染成纯 SVG 路径，渲染结果里根本没有可选中的文本，
    // 所以"点击复制公式"功能必须依赖这个属性才能拿到原始 LaTeX。
    config: (md) => {
      const wrap = (renderRule: any) => {
        return (tokens: any, idx: number, options2: any, env: any, self: any) => {
          const html = renderRule(tokens, idx, options2, env, self)
          const tex = escapeTexForAttr(tokens[idx].content ?? '')
          return html.replace(/^<mjx-container /, `<mjx-container data-tex="${tex}" `)
        }
      }
      if (md.renderer.rules.math_inline) {
        md.renderer.rules.math_inline = wrap(md.renderer.rules.math_inline)
      }
      if (md.renderer.rules.math_block) {
        md.renderer.rules.math_block = wrap(md.renderer.rules.math_block)
      }
    }
  },

  mermaid: {
    // mermaid options
  },

  vite: {
    optimizeDeps: {
      include: ['mermaid'],
    },
    build: {
      chunkSizeWarningLimit: 2000,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (id.includes('node_modules/monaco-editor')) return 'monaco-editor'
            if (id.includes('node_modules/three')) return 'three'
            if (id.includes('node_modules/mermaid')) return 'mermaid'
          }
        }
      }
    },
    plugins: [
      // "分栏引用"功能 dev 模式下的即时渲染中间件，
      // 详见 .vitepress/refSectionsPlugin.mts 顶部注释。
      refSectionsPlugin({
        srcDir: path.resolve(__dirname, '..'),
        base: process.env.GITHUB_ACTIONS ? '/paper/' : '/',
        markdown: { math: true }
      })
    ]
  },

  // 分节索引（"分栏引用"功能的静态 JSON）不在构建进程内生成：
  // 全站渲染两遍会让单进程峰值超过 runner 内存，见
  // .vitepress/refSectionsBuild.mts 顶部说明。改由 `vitepress build`
  // 结束后单独起一个进程执行（package.json 的 docs:build）。
}))
