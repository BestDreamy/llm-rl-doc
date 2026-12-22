#!/usr/bin/env python3
"""零依赖纯 Python 静态网页版生成器（无需 Rust/mdBook，本地可直接浏览器阅读或配合 HTTP 服务预览）。

默认输出到 gitignored 的 site/book/：
  python scripts/build_web.py          # 生成完整静态网站（含 KaTeX 公式、SVG 配图、全书搜索与一键复制代码）
  python scripts/build_web.py --serve  # 生成并启动本地预览服务器（默认 http://127.0.0.1:8765）
"""
import argparse
import html
import http.server
import json
import re
import shutil
import socketserver
from pathlib import Path

from mdbook_prep import CUSTOM_CSS, WEB_ENHANCE_JS, tex_attr

ROOT = Path(__file__).resolve().parent.parent
GITBOOK_DIR = ROOT / "gitbook"
OUT_DIR = ROOT / "site" / "book"


def parse_summary(summary_path: Path):
    items = []
    cur_part = None
    for raw in summary_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("## "):
            cur_part = line[3:].strip()
            items.append(("part", cur_part, None))
        elif m := re.match(r"^\*\s+\[(.+?)\]\(([^)]+\.md)\)$", line):
            title, md_file = m.group(1), m.group(2)
            html_file = "index.html" if md_file == "README.md" else md_file[:-3] + ".html"
            items.append(("page", title, (md_file, html_file)))
    return items


def render_inline(text: str) -> str:
    # Protect inline code and math $$...$$ cleanly
    tokens = []

    def stash(html_snip: str) -> str:
        key = f"\x00INL{len(tokens)}\x00"
        tokens.append(html_snip)
        return key

    # Allow pre-existing safe HTML tags from sync_gitbook (<strong>, <em>, <br>) by stashing math & code first
    text = re.sub(
        r"`([^`\n]+)`",
        lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
        text,
    )
    text = re.sub(
        r"\$\$(.+?)\$\$",
        lambda m: stash(f'<span class="math" data-tex="{tex_attr(m.group(1))}"></span>'),
        text,
        flags=re.S,
    )
    # Restore structural inline HTML tags safely
    text = text.replace("<strong>", "\x01B\x01").replace("</strong>", "\x01/B\x01")
    text = text.replace("<em>", "\x01I\x01").replace("</em>", "\x01/I\x01")
    text = text.replace("<br>", "\x01BR\x01")
    text = html.escape(text, quote=False)
    text = (
        text.replace("\x01B\x01", "<strong>")
        .replace("\x01/B\x01", "</strong>")
        .replace("\x01I\x01", "<em>")
        .replace("\x01/I\x01", "</em>")
        .replace("\x01BR\x01", "<br>")
    )

    # Links & bold/italic Markdown syntax
    text = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: f'<img src="{html.escape(m.group(2), quote=True)}" alt="{html.escape(m.group(1), quote=True)}">',
        text,
    )
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: f'<a href="{html.escape(m.group(2)[:-3] + ".html" if m.group(2).endswith(".md") and "://" not in m.group(2) else m.group(2), quote=True)}">{m.group(1)}</a>',
        text,
    )
    text = re.sub(r"&lt;(https?://[^&]+)&gt;", r'<a href="\1" target="_blank" rel="noopener">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<em>\1</em>", text)

    for idx, val in enumerate(tokens):
        text = text.replace(f"\x00INL{idx}\x00", val)
    return text


def md_to_html(md: str):
    lines = md.splitlines()
    out = []
    search_chunks = []
    i = 0
    n = len(lines)

    def flush_para(buf):
        if not buf:
            return
        txt = " ".join(s.strip() for s in buf)
        if txt:
            out.append(f"<p>{render_inline(txt)}</p>")
            search_chunks.append(re.sub(r"\$\$[^$]*\$\$", "", txt))
        buf.clear()

    para = []
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Fenced code block
        if stripped.startswith("```"):
            flush_para(para)
            lang = stripped[3:].strip()
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
            i += 1
            continue

        # Display math $$ ... $$
        if stripped == "$$":
            flush_para(para)
            i += 1
            math_lines = []
            while i < n and lines[i].strip() != "$$":
                math_lines.append(lines[i])
                i += 1
            tex = " ".join(math_lines)
            out.append(f'<div class="math display" data-tex="{tex_attr(tex)}"></div>')
            i += 1
            continue

        # Hint block open/close
        if hm := re.match(r'^\{%\s*hint\s+style="(\w+)"\s*%\}$', stripped):
            flush_para(para)
            out.append(f'<div class="hint hint-{hm.group(1)}">')
            i += 1
            continue
        if stripped == "{% endhint %}":
            flush_para(para)
            out.append("</div>")
            i += 1
            continue

        # Headings
        if h := re.match(r"^(#{1,4})\s+(.+)$", stripped):
            flush_para(para)
            lvl = len(h.group(1))
            htxt = h.group(2).strip()
            hid = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff-]+", "-", htxt).strip("-").lower() or f"sec-{i}"
            out.append(f'<h{lvl} id="{html.escape(hid, quote=True)}">{render_inline(htxt)}</h{lvl}>')
            search_chunks.append(htxt)
            i += 1
            continue

        # Image block ![](...)
        if im := re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped):
            flush_para(para)
            out.append(f'<p class="fig-wrap"><img src="{html.escape(im.group(2), quote=True)}" alt="{html.escape(im.group(1), quote=True)}"></p>')
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***"):
            flush_para(para)
            out.append("<hr>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            flush_para(para)
            qlines = []
            while i < n and lines[i].strip().startswith(">"):
                qcontent = lines[i].strip()[1:].strip()
                qlines.append(qcontent)
                i += 1
            inner_html = "<br>".join(render_inline(q) if q else "" for q in qlines)
            out.append(f"<blockquote>{inner_html}</blockquote>")
            continue

        # GFM Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            flush_para(para)
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            thead = "<thead><tr>" + "".join(f"<th>{render_inline(h)}</th>" for h in headers) + "</tr></thead>"
            tbody_rows = []
            for r in rows:
                padded = r + [""] * max(0, len(headers) - len(r))
                tbody_rows.append("<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in padded[: len(headers)]) + "</tr>")
            out.append(f'<table>{thead}<tbody>{"".join(tbody_rows)}</tbody></table>')
            continue

        # Unordered or ordered lists (including indented subitems)
        if re.match(r"^\s*(?:[-*]|\d+\.)\s+", line):
            flush_para(para)
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if ordered else "ul"
            items_html = []
            cur_item = []
            while i < n:
                ln = lines[i]
                st = ln.strip()
                if not st:
                    if i + 1 < n and (re.match(r"^\s*(?:[-*]|\d+\.)\s+", lines[i + 1]) or lines[i + 1].startswith("    ")):
                        i += 1
                        continue
                    break
                if re.match(r"^\s*(?:[-*]|\d+\.)\s+", ln):
                    if cur_item:
                        items_html.append(f'<li>{" ".join(cur_item)}</li>')
                        cur_item = []
                    body = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", ln)
                    cur_item.append(render_inline(body))
                    i += 1
                elif ln.startswith("    "):
                    cur_item.append("<br>" + render_inline(st))
                    i += 1
                else:
                    break
            if cur_item:
                items_html.append(f'<li>{" ".join(cur_item)}</li>')
            out.append(f'<{tag}>{"".join(items_html)}</{tag}>')
            continue

        if not stripped:
            flush_para(para)
            i += 1
            continue

        para.append(line)
        i += 1

    flush_para(para)
    plain = re.sub(r"\s+", " ", " ".join(search_chunks))[:3500]
    return "\n".join(out), plain


LAYOUT_CSS = CUSTOM_CSS + """
:root {
  --sidebar-w: 292px;
  --page-bg: #ffffff;
  --page-fg: #1f2328;
  --sidebar-bg: #f6f8fa;
  --link-color: #0969da;
  --nav-active-bg: #ddf4ff;
  --nav-active-fg: #0969da;
  --topbar-bg: rgba(255, 255, 255, 0.94);
}

html.coal {
  --page-bg: #0f141b;
  --page-fg: #d6dde6;
  --sidebar-bg: #151b24;
  --link-color: #58a6ff;
  --nav-active-bg: rgba(56, 139, 253, 0.16);
  --nav-active-fg: #79c0ff;
  --topbar-bg: rgba(15, 20, 27, 0.94);
}

* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--page-bg);
  color: var(--page-fg);
}
a { color: var(--link-color); text-decoration: none; }
a:hover { text-decoration: underline; }

.topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  height: 54px;
  padding: 0 1rem;
  background: var(--topbar-bg);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--doc-border);
}

.topbar-left, .topbar-right {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}

.brand-title {
  font-weight: 700;
  font-size: 0.96rem;
  color: var(--page-fg);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.icon-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.32rem 0.65rem;
  border: 1px solid var(--doc-border);
  border-radius: 6px;
  background: var(--doc-btn-bg);
  color: var(--page-fg);
  font-size: 0.82rem;
  cursor: pointer;
}
.icon-btn:hover { background: var(--doc-btn-hover); }

.layout {
  display: flex;
  min-height: calc(100vh - 54px);
}

.sidebar {
  width: var(--sidebar-w);
  flex-shrink: 0;
  background: var(--sidebar-bg);
  border-right: 1px solid var(--doc-border);
  padding: 0.9rem 0.85rem 2rem;
  overflow-y: auto;
  max-height: calc(100vh - 54px);
  position: sticky;
  top: 54px;
}

.search-box {
  width: 100%;
  padding: 0.45rem 0.65rem;
  border: 1px solid var(--doc-border);
  border-radius: 6px;
  background: var(--page-bg);
  color: var(--page-fg);
  font-size: 0.85rem;
  margin-bottom: 0.75rem;
}

.search-results {
  margin-bottom: 0.75rem;
  border: 1px solid var(--doc-border);
  border-radius: 6px;
  background: var(--page-bg);
  padding: 0.4rem;
  display: none;
}

.search-results.open { display: block; }
.search-hit {
  display: block;
  padding: 0.38rem 0.5rem;
  border-radius: 4px;
  font-size: 0.82rem;
}
.search-hit:hover { background: var(--nav-active-bg); text-decoration: none; }

.part-label {
  font-size: 0.76rem;
  font-weight: 700;
  color: var(--doc-muted);
  text-transform: uppercase;
  margin: 1rem 0 0.35rem;
  padding: 0 0.45rem;
}

.nav-link {
  display: block;
  padding: 0.35rem 0.55rem;
  border-radius: 6px;
  font-size: 0.86rem;
  color: var(--page-fg);
  line-height: 1.4;
}
.nav-link:hover { background: var(--doc-btn-hover); text-decoration: none; }
.nav-link.active {
  background: var(--nav-active-bg);
  color: var(--nav-active-fg);
  font-weight: 600;
}

.content {
  flex: 1;
  min-width: 0;
  padding: 1.5rem 2rem 3.5rem;
}

.content main {
  margin: 0 auto;
  max-width: 880px;
}

.content main h1 { font-size: 1.85rem; line-height: 1.3; margin-top: 0; }
.content main h2 { font-size: 1.4rem; margin-top: 2rem; border-bottom: 1px solid var(--doc-border); padding-bottom: 0.3rem; }
.content main h3 { font-size: 1.15rem; margin-top: 1.4rem; }
.content main code {
  font-family: var(--doc-font-mono);
  font-size: 0.88em;
  background: var(--doc-surface);
  padding: 0.12em 0.35em;
  border-radius: 4px;
}
.content main pre code { background: transparent; padding: 0; }

.pager {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  margin-top: 2.5rem;
  padding-top: 1.25rem;
  border-top: 1px solid var(--doc-border);
}
.pager-link {
  display: inline-block;
  padding: 0.55rem 0.9rem;
  border: 1px solid var(--doc-border);
  border-radius: 6px;
  font-size: 0.88rem;
  max-width: 48%;
}
.pager-link:hover { background: var(--doc-btn-hover); text-decoration: none; }

table th, table td {
  border: 1px solid var(--doc-border);
  padding: 0.5rem 0.65rem;
  text-align: left;
  vertical-align: top;
}
table th { background: var(--doc-surface); font-weight: 600; }

@media (max-width: 960px) {
  .sidebar {
    position: fixed;
    left: 0;
    top: 54px;
    bottom: 0;
    z-index: 40;
    transform: translateX(-100%);
    transition: transform 0.2s ease;
  }
  .sidebar.open { transform: translateX(0); }
  .content { padding: 1.1rem 1rem 3rem; }
}
"""

LOCAL_READER_JS = r"""(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem("llm-rl-theme") || "light";
  if (saved === "coal") root.classList.add("coal");

  const themeBtn = document.getElementById("theme-toggle");
  function syncThemeLabel() {
    if (!themeBtn) return;
    themeBtn.textContent = root.classList.contains("coal") ? "亮色主题" : "暗色主题";
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      root.classList.toggle("coal");
      localStorage.setItem("llm-rl-theme", root.classList.contains("coal") ? "coal" : "light");
      syncThemeLabel();
    });
  }

  const menuBtn = document.getElementById("menu-toggle");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => {
      const open = sidebar.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  const input = document.getElementById("book-search");
  const results = document.getElementById("search-results");
  if (input && results && window.BOOK_SEARCH_INDEX) {
    input.addEventListener("input", () => {
      const q = input.value.trim().toLowerCase();
      if (!q) {
        results.classList.remove("open");
        results.innerHTML = "";
        return;
      }
      const hits = window.BOOK_SEARCH_INDEX.filter(
        (item) => item.title.toLowerCase().includes(q) || item.text.toLowerCase().includes(q)
      ).slice(0, 12);
      if (hits.length === 0) {
        results.innerHTML = '<div class="search-hit">未找到匹配章节</div>';
      } else {
        results.innerHTML = hits
          .map((h) => `<a class="search-hit" href="${h.href}">${h.title}</a>`)
          .join("");
      }
      results.classList.add("open");
    });
  }
})();
"""


def build_site(out_dir: Path = OUT_DIR):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    if (GITBOOK_DIR / "assets").exists():
        shutil.copytree(GITBOOK_DIR / "assets", out_dir / "assets")

    items = parse_summary(GITBOOK_DIR / "SUMMARY.md")
    pages = [it for it in items if it[0] == "page"]
    search_index = []
    rendered_pages = []

    for kind, title, info in items:
        if kind == "page":
            md_file, html_file = info
            md_txt = (GITBOOK_DIR / md_file).read_text(encoding="utf-8")
            body_html, plain = md_to_html(md_txt)
            search_index.append({"title": title, "href": html_file, "text": plain})
            rendered_pages.append((title, html_file, body_html))

    (out_dir / "style.css").write_text(LAYOUT_CSS, encoding="utf-8")
    (out_dir / "web-enhance.js").write_text(WEB_ENHANCE_JS, encoding="utf-8")
    (out_dir / "reader.js").write_text(LOCAL_READER_JS, encoding="utf-8")
    (out_dir / "search-index.js").write_text(
        f"window.BOOK_SEARCH_INDEX = {json.dumps(search_index, ensure_ascii=False)};\n",
        encoding="utf-8",
    )

    page_seq = [(t, hf) for _, t, (_, hf) in pages]
    for idx, (title, html_file, body_html) in enumerate(rendered_pages):
        nav_html = []
        for kind, label, info in items:
            if kind == "part":
                nav_html.append(f'<div class="part-label">{html.escape(label)}</div>')
            else:
                _, hf = info
                active = " active" if hf == html_file else ""
                nav_html.append(f'<a class="nav-link{active}" href="{hf}">{html.escape(label)}</a>')

        prev_link = (
            f'<a class="pager-link" href="{page_seq[idx - 1][1]}">&larr; {html.escape(page_seq[idx - 1][0])}</a>'
            if idx > 0
            else "<span></span>"
        )
        next_link = (
            f'<a class="pager-link" href="{page_seq[idx + 1][1]}">{html.escape(page_seq[idx + 1][0])} &rarr;</a>'
            if idx + 1 < len(page_seq)
            else "<span></span>"
        )

        page_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} - LLM 强化学习与工程实践讲义</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
  <link rel="stylesheet" href="style.css">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
</head>
<body>
  <header class="topbar">
    <div class="topbar-left">
      <button id="menu-toggle" class="icon-btn" type="button" aria-label="展开或收起目录" aria-expanded="false">目录</button>
      <a class="brand-title" href="index.html">LLM 强化学习与工程实践讲义</a>
    </div>
    <div class="topbar-right">
      <button id="theme-toggle" class="icon-btn" type="button" aria-label="切换亮暗主题">暗色主题</button>
      <a class="icon-btn" href="https://github.com/BestDreamy/llm-rl-doc" target="_blank" rel="noopener">GitHub</a>
    </div>
  </header>
  <div class="layout">
    <nav id="sidebar" class="sidebar" aria-label="章节导航">
      <input id="book-search" class="search-box" type="search" placeholder="搜索全书章节关键词..." aria-label="搜索章节">
      <div id="search-results" class="search-results" aria-live="polite"></div>
      {''.join(nav_html)}
    </nav>
    <div class="content">
      <main>
        {body_html}
        <nav class="pager" aria-label="上下章导航">
          {prev_link}
          {next_link}
        </nav>
      </main>
    </div>
  </div>
  <script src="search-index.js"></script>
  <script src="reader.js"></script>
  <script src="web-enhance.js"></script>
</body>
</html>
"""
        (out_dir / html_file).write_text(page_doc, encoding="utf-8")

    print(f"Built {len(rendered_pages)} HTML pages -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="启动本地 HTTP 预览服务")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    build_site()
    if args.serve:
        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(OUT_DIR), **kw)
        with socketserver.TCPServer(("127.0.0.1", args.port), Handler) as httpd:
            print(f"Serving web book at http://127.0.0.1:{args.port}/")
            httpd.serve_forever()


if __name__ == "__main__":
    main()
