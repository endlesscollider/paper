#!/usr/bin/env python3
"""抓取论文插图（arXiv HTML 优先，ar5iv 兜底），压缩成 webp 存进 public/。

用法:
    python3 -I scripts/fetch_figures.py <arxiv_id> <prefix> [--dry-run] [--max-width 1200] [--quality 72]

输出 JSON 清单（stdout）:
    {"arxiv_id": "...", "source": "arxiv_html|ar5iv", "title": "...",
     "figures": [{"n":1,"src":"/prefix_1.webp","caption":"...","w":..,"h":..,"bytes":..}]}

依赖：ImageMagick 的 `convert`（webp 压缩）、网络可访问 arxiv.org。
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

UA = "Mozilla/5.0 (compatible; paper-site-figure-fetcher/1.0)"


def fetch(url, timeout=90):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def img_size(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            m = data[i + 1]
            if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                return (int.from_bytes(data[i + 7:i + 9], "big"),
                        int.from_bytes(data[i + 5:i + 7], "big"))
            i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
        return 0, 0
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    return 0, 0


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text)
    for a, b in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                 ("&quot;", '"'), ("&#39;", "'"), ("&#x27;", "'")):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip()


def strip_fig_label(cap):
    return re.sub(r"^(Figure|Fig\.?)\s*[A-Z]?\d+\s*[:.]\s*", "", cap).strip()


def extract(html, base):
    """从 HTML 里抽出 (绝对图片 URL, 图说) 列表，按出现顺序去重。"""
    out, seen = [], set()
    # 优先 <figure> 块；ar5iv/arXiv 都用 figure + figcaption
    blocks = re.findall(r"<figure[^>]*>(.*?)</figure>", html, re.S)
    if not blocks:
        blocks = [html]
    for block in blocks:
        for im in re.finditer(r"<img[^>]+src=\"([^\"]+)\"", block):
            src = im.group(1)
            if src.startswith("data:") or "/static/" in src or "arxiv-logo" in src:
                continue
            # 跳过 latex 公式小图（ar5iv 里 math 是 inline svg，不是 img；保险起见按尺寸后筛）
            cm = re.search(r"<figcaption[^>]*>(.*?)</figcaption>", block, re.S)
            cap = strip_fig_label(clean(cm.group(1))) if cm else ""
            if src.startswith("http"):
                url = src
            elif src.startswith("/html/"):
                url = "https://arxiv.org" + src
            elif src.startswith("/"):
                url = "https://arxiv.org" + src
            else:
                # 图路径形如 2409.00588v3/figures/x.png，相对 arxiv.org/html/ 解析
                url = "https://arxiv.org/html/" + src.lstrip("./")
            if url in seen:
                continue
            seen.add(url)
            out.append((url, cap))
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    aid, prefix = sys.argv[1].strip(), sys.argv[2].strip()
    dry = "--dry-run" in sys.argv
    maxw = sys.argv[sys.argv.index("--max-width") + 1] if "--max-width" in sys.argv else "1200"
    qual = sys.argv[sys.argv.index("--quality") + 1] if "--quality" in sys.argv else "72"
    out_dir = "public"

    pages = [("arxiv_html", f"https://arxiv.org/html/{aid}"),
             ("ar5iv", f"https://ar5iv.labs.arxiv.org/html/{aid}")]
    html, source, page_url, title = None, None, None, ""
    for name, url in pages:
        try:
            html = fetch(url).decode("utf-8", "ignore")
            source, page_url = name, url
            m = re.search(r"<h1[^>]*ltx_title_document[^>]*>(.*?)</h1>", html, re.S)
            title = clean(m.group(1)) if m else ""
            if extract(html, page_url):
                break
        except Exception:  # noqa: BLE001
            html = None
    if not html:
        print(json.dumps({"error": "fetch failed", "arxiv_id": aid}, ensure_ascii=False))
        return

    figs = extract(html, page_url)
    if not figs:
        print(json.dumps({"error": "no figures", "arxiv_id": aid, "source": source, "title": title},
                         ensure_ascii=False))
        return

    results, n = [], 1
    for url, cap in figs:
        rec = {"n": n, "caption": cap, "url": url, "src": f"/{prefix}_{n}.webp",
               "w": 0, "h": 0, "bytes": 0}
        if not dry:
            try:
                data = fetch(url)
                w, h = img_size(data)
                if w and h and (w < 220 or h < 90):
                    rec["skipped"] = "too-small"
                elif len(data) < 6000:
                    rec["skipped"] = "tiny-file"
                else:
                    tmp = f"/tmp/_fig_{os.getpid()}_{n}"
                    ext = os.path.splitext(url.split("?")[0])[1].lower() or ".png"
                    with open(tmp + ext, "wb") as f:
                        f.write(data)
                    webp = os.path.join(out_dir, f"{prefix}_{n}.webp")
                    rc = os.system(f"convert '{tmp + ext}' -resize '{maxw}x>' -strip "
                                   f"-quality {qual} '{webp}' 2>/dev/null")
                    try:
                        os.remove(tmp + ext)
                    except OSError:
                        pass
                    if rc == 0 and os.path.exists(webp):
                        rec.update({"w": w, "h": h, "bytes": os.path.getsize(webp)})
                    else:
                        rec["error"] = "convert failed"
                time.sleep(0.5)
            except Exception as e:  # noqa: BLE001
                rec["error"] = str(e)
        results.append(rec)
        if "skipped" not in rec and "error" not in rec:
            n += 1

    print(json.dumps({"arxiv_id": aid, "source": source, "title": title, "figures": results},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
