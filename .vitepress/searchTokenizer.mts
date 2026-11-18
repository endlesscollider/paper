// 搜索分词器:决定文章标题和标签里的中文怎么切成词(搜索范围见 config.mts)
//
// VitePress 内置的 MiniSearch 默认按空格/标点切词,中文一整个标题会被当成一个词条:
// 标题“策略梯度与PPO”是一个词,搜“梯度”或“策略”只能靠从头前缀匹配撞上,
// 搜“PPO”反而匹配不到(它藏在词条中间)。这里改成:
// 中文用 Intl.Segmenter 按词切,英文数字按普通单词切。
// 该函数在构建期(Node)和浏览器端都会运行,所以必须两边都能跑:
// 不依赖任何 npm 包,浏览器不支持 Intl.Segmenter 时退化为按两字滑窗切。

const CJK_RE = /[㐀-鿿豈-﫿]/

// 词条之间的分隔:空白、中英文标点、以及代码里常见的符号
const CHUNK_SPLIT_RE =
  /[\s,.:;!?'"“”‘’()()[\]{}<>《》【】、,。:;!?…—·|\\/_=+\-*&#@$%^~`°]+/

const ASCII_WORD_RE = /[A-Za-z0-9_]+/

const HAS_SEGMENTER = typeof Intl !== 'undefined' && 'Segmenter' in Intl
const segmenter = HAS_SEGMENTER
  ? new Intl.Segmenter('zh-CN', { granularity: 'word' })
  : null

// 分词器认不出的长中文串(词典里没有的术语、名字)按两字滑窗切,
// 保证检索粒度:搜“策略梯度”能命中“策略梯度优化器”这类串
function splitLongHan(seg: string, out: string[]) {
  for (let i = 0; i < seg.length - 1; i++) out.push(seg.slice(i, i + 2))
}

export function tokenize(text: string): string[] {
  const out: string[] = []
  for (const raw of text.split(CHUNK_SPLIT_RE)) {
    const chunk = raw.trim()
    if (!chunk) continue
    if (segmenter && CJK_RE.test(chunk)) {
      for (const { segment } of segmenter.segment(chunk)) {
        const term = segment.trim().toLowerCase()
        if (!term) continue
        if (CJK_RE.test(term) && term.length > 4) splitLongHan(term, out)
        else out.push(term)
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
  if (!term) return null
  if (term.length === 1 && !CJK_RE.test(term)) return null
  return term
}
