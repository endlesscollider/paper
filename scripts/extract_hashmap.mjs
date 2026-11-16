// 构建后处理：把每个 HTML 页面里内联的 VitePress 全局数据 script 抽出来，
// 存成一份公共 JS，页面里改为同步外链引用。
//
// 被抽的 script 含两个全局赋值：
//   window.__VP_HASH_MAP__   全站 3000+ 页面的 chunk hash 表（约 300KB）
//   window.__VP_SITE_DATA__  站点配置（含完整 sidebar/nav 定义）
// VitePress 会把这一整块内联复制进每一个 HTML。本站 900+ 篇文章产出
// 1000+ 个页面，每页背 300KB 重复数据，合计约 300MB，直接把 GitHub
// Pages 的 1GB 上限挤爆。
//
// 为什么安全：原 script 是同步内联执行，改成同位置的 <script src> 同步
// 外链，执行顺序不变（app.js 读这两个全局时它们已就绪）。文件名带内容
// 指纹，不会被浏览器误缓存，全站只下载一次。
//
// 用法：node scripts/extract_hashmap.mjs [dist目录]（在 vitepress build 之后运行）

import fs from 'node:fs'
import path from 'node:path'
import { createHash } from 'node:crypto'

const distDir = path.resolve(process.argv[2] ?? '.vitepress/dist')

// 匹配以 window.__VP_HASH_MAP__ 开头的整段内联 script（含 __VP_SITE_DATA__）
const INLINE_RE = /<script>(window\.__VP_HASH_MAP__[\s\S]*?)<\/script>/

function* walkHtml(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) yield* walkHtml(full)
    else if (entry.name.endsWith('.html')) yield full
  }
}

const pages = [...walkHtml(distDir)]
if (pages.length === 0) {
  console.error('[extract-hashmap] dist 里没有 HTML，先跑 vitepress build')
  process.exit(1)
}

// 1. 提取公共 script 内容，校验所有页面一致
let sharedCode = null
let totalBefore = 0
for (const page of pages) {
  const html = fs.readFileSync(page, 'utf-8')
  totalBefore += Buffer.byteLength(html)
  const m = html.match(INLINE_RE)
  if (!m) continue
  if (sharedCode === null) sharedCode = m[1]
  else if (sharedCode !== m[1]) {
    console.error(`[extract-hashmap] 不同页面内联数据不一致: ${page}`)
    process.exit(1)
  }
}

if (sharedCode === null) {
  console.log('[extract-hashmap] 没有找到内联 __VP_HASH_MAP__，无需处理')
  process.exit(0)
}

// 2. 写公共 JS（文件名带内容指纹，避免 URL 固定导致的旧缓存问题）
const fp = createHash('sha256').update(sharedCode).digest('base64url').slice(0, 8)
const jsName = `__vp_globals__.${fp}.js`
fs.writeFileSync(path.join(distDir, jsName), sharedCode + '\n')

// 3. 每个页面替换为同步外链
const replacement = `<script src="/${jsName}"></script>`
let totalAfter = 0
let replaced = 0
for (const page of pages) {
  const html = fs.readFileSync(page, 'utf-8')
  if (!INLINE_RE.test(html)) continue
  const out = html.replace(INLINE_RE, replacement)
  fs.writeFileSync(page, out)
  totalAfter += Buffer.byteLength(out)
  replaced++
}

const savedMB = ((totalBefore - totalAfter + Buffer.byteLength(sharedCode)) / 1048576).toFixed(1)
console.log(
  `[extract-hashmap] ${replaced}/${pages.length} 页面已替换为外链 /${jsName}` +
    `（公共文件 ${(Buffer.byteLength(sharedCode) / 1024).toFixed(0)}KB），总计约省 ${savedMB} MB`
)
