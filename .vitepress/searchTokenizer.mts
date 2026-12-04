// 搜索分词器:决定文章标题和标签里的中文怎么切成词(搜索范围见 config.mts)
//
// VitePress 内置的 MiniSearch 默认按空格/标点切词,中文一整个标题会被当成一个词条:
// 标题“策略梯度与PPO”是一个词,搜“梯度”或“策略”只能靠从头前缀匹配撞上,
// 搜“PPO”反而匹配不到(它藏在词条中间)。这里改成:
// 中文用 Intl.Segmenter 按词切,英文数字按普通单词切。
//
// !!! 重要:这两个函数会经过 VitePress 的“函数序列化”通道传给浏览器 ——
// 配置对象在打包/开发服务里会被 JSON.stringify,函数只保留源码字符串,
// 浏览器端用 new Function 凭源码重建。重建后的函数【丢失整个模块作用域】:
// 在本文件顶层定义的任何常量、辅助函数,浏览器端统统不存在,一调用就抛
// ReferenceError,搜索框敲字永远不出结果(2026-11-24 踩过的坑)。
// 所以 tokenize / processTerm 必须完全自包含:正则写在函数体内,
// Intl.Segmenter 实例懒初始化后挂在 globalThis 上缓存。
// 改这两个函数时,不要引用任何模块级变量;自包含验证方法:
// node -e "const f=require('util').inspect; ..." 或直接起浏览器敲一次搜索。

export function tokenize(text: string): string[] {
  // ---- 以下全部为本函数私有依赖,勿提出去(见文件头说明) ----
  const CJK_RE = /[㐀-鿿豈-﫿]/
  // 词条之间的分隔:空白、中英文标点、以及代码里常见的符号
  const CHUNK_SPLIT_RE =
    /[\s,.:;!?'"“”‘’()()[\]{}<>《》【】、,。:;!?…—·|\\/_=+\-*&#@$%^~`°]+/
  const ASCII_WORD_RE = /[A-Za-z0-9_]+/

  // Intl.Segmenter 实例:浏览器(Node 同样)都支持,不支持时为 null,
  // 退化为按两字滑窗切。挂 globalThis 避免每次调用都新建。
  const g = globalThis as { __vpSearchSegmenter?: Intl.Segmenter | null }
  if (g.__vpSearchSegmenter === undefined) {
    g.__vpSearchSegmenter =
      typeof Intl !== 'undefined' && 'Segmenter' in Intl
        ? new Intl.Segmenter('zh-CN', { granularity: 'word' })
        : null
  }
  const segmenter = g.__vpSearchSegmenter ?? null

  const out: string[] = []
  for (const raw of text.split(CHUNK_SPLIT_RE)) {
    const chunk = raw.trim()
    if (!chunk) continue
    if (segmenter && CJK_RE.test(chunk)) {
      for (const { segment } of segmenter.segment(chunk)) {
        const term = segment.trim().toLowerCase()
        if (!term) continue
        // 分词器认不出的长中文串(词典里没有的术语、名字)按两字滑窗切,
        // 保证检索粒度:搜“策略梯度”能命中“策略梯度优化器”这类串
        if (CJK_RE.test(term) && term.length > 4) {
          for (let i = 0; i < term.length - 1; i++) out.push(term.slice(i, i + 2))
        } else {
          out.push(term)
        }
      }
    } else {
      for (const m of chunk.match(ASCII_WORD_RE) || []) out.push(m.toLowerCase())
    }
  }
  return out
}

// 丢掉单个英文字母/数字的词条(编号“1”“2”、实体残渣“quot”这类,
// 它们出现在几乎每一节里,posting list 巨大,检索时还拉低相关性);
// 单个汉字保留,它是合法的检索词
export function processTerm(term: string): string | null {
  // 同上:必须自包含,正则不能放在模块顶层
  const CJK_RE = /[㐀-鿿豈-﫿]/
  if (!term) return null
  if (term.length === 1 && !CJK_RE.test(term)) return null
  return term
}
