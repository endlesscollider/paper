#!/usr/bin/env python3
"""按标题在 arXiv 上查论文编号（给没写 arXiv 号的文章用）。

用法:
    python3 -I scripts/find_arxiv_id.py "QLoRA efficient finetuning" [更多关键词...]

输出：按相关度排的前 5 条，每行 "arXiv号 | 标题"。
"""

import re
import sys
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (compatible; paper-site-figure-fetcher/1.0)"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    query = " ".join(sys.argv[1:])
    # 取最长的几个英文/术语词做标题检索
    # 先按整句标题匹配，再退化成关键词与
    tries = [urllib.parse.quote(f'ti:"{query}"')]
    words = [w.strip('",.') for w in re.split(r"\s+", query) if re.search(r"[A-Za-z]{3}", w)][:6]
    tries.append(urllib.parse.quote(" AND ".join(f"all:{w}" for w in words)))
    q = None
    for t in tries:
        url = f"https://export.arxiv.org/api/query?search_query={t}&max_results=5"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        xml = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
        if re.search(r"<entry>", xml):
            break
    entries = re.findall(r"<entry>(.*?)</entry>", xml, re.S)
    if not entries:
        print("未找到，换个关键词试试（用论文原标题里的几个特征词）")
        return
    for e in entries:
        aid = re.search(r"<id>http://arxiv\.org/abs/([^<]+)</id>", e)
        title = re.search(r"<title>(.*?)</title>", e, re.S)
        t = re.sub(r"\s+", " ", title.group(1)).strip() if title else ""
        print(f"{aid.group(1) if aid else '?'} | {t}")


if __name__ == "__main__":
    main()
