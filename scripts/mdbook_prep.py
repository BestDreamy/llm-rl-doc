#!/usr/bin/env python3
"""把 gitbook/（GitBook 格式）转换成 mdBook 源码，供 GitHub Pages 发布。

用法：python3 scripts/mdbook_prep.py gitbook site
公式改写为带 data-tex 属性的元素，由浏览器端 KaTeX 渲染，避免 Markdown 处理破坏 LaTeX。
"""
import html
import re
import shutil
import sys
from pathlib import Path

BOOK_TOML = """[book]
title = "LLM 强化学习与工程实践讲义"
language = "zh-CN"
src = "src"

[output.html]
default-theme = "light"
preferred-dark-theme = "coal"
additional-css = ["custom.css"]
additional-js = ["katex-init.js"]
"""
HEAD = """<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
"""
KATEX_INIT = """window.addEventListener('load', () => {
  document.querySelectorAll('[data-tex]').forEach(el => {
    katex.render(el.dataset.tex, el, {displayMode: el.tagName === 'DIV', throwOnError: false});
  });
});
"""
CUSTOM_CSS = """/* 主题只保留亮/暗两种 */
#rust, #navy, #ayu { display: none; }
/* 暗色主题：线稿 SVG 反色（保持色相），照片不动 */
.coal img[src$=".svg"] { filter: invert(0.88) hue-rotate(180deg); }
.hint { border-left: 4px solid; border-radius: 4px; padding: 0.2em 1em; margin: 1em 0; }
.hint-info { border-color: #3884ff; background: rgba(56,132,255,.08); }
.hint-success { border-color: #26cb7c; background: rgba(38,203,124,.08); }
.hint-warning { border-color: #f7a000; background: rgba(247,160,0,.08); }
.hint-danger { border-color: #ff4642; background: rgba(255,70,66,.08); }
.math.display { overflow-x: auto; margin: 1em 0; }
"""


def tex_attr(tex):
    return html.escape(" ".join(tex.split()), quote=True)


def convert(md):
    out = []
    for i, part in enumerate(re.split(r"(^[ \t]*```.*?^[ \t]*```[ \t]*$)", md, flags=re.S | re.M)):
        if i % 2 == 0:
            part = re.sub(r"^([ \t]*)\$\$\n(.+?)\n[ \t]*\$\$$",
                          lambda m: f'{m.group(1)}<div class="math display" data-tex="{tex_attr(m.group(2))}"></div>',
                          part, flags=re.S | re.M)
            part = re.sub(r"\$\$(.+?)\$\$",
                          lambda m: f'<span class="math" data-tex="{tex_attr(m.group(1))}"></span>', part)
            part = re.sub(r'\{% hint style="(\w+)" %\}', r'<div class="hint hint-\1">\n', part)
            part = part.replace("{% endhint %}", "\n</div>")
        out.append(part)
    return "".join(out)


def main(src, dst):
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    if (src / "assets").exists():
        shutil.copytree(src / "assets", dst / "src" / "assets")
    else:
        (dst / "src" / "assets").mkdir(parents=True)
    for f in src.glob("*.md"):
        text = f.read_text(encoding="utf-8")
        if f.name == "SUMMARY.md":
            text = re.sub(r"^## ", "# ", text, flags=re.M).replace("* [前言与学习路线]", "[前言与学习路线]")
        else:
            text = convert(text)
        (dst / "src" / f.name).write_text(text, encoding="utf-8")
    (dst / "book.toml").write_text(BOOK_TOML, encoding="utf-8")
    (dst / "theme").mkdir()
    (dst / "theme" / "head.hbs").write_text(HEAD, encoding="utf-8")
    (dst / "katex-init.js").write_text(KATEX_INIT, encoding="utf-8")
    (dst / "custom.css").write_text(CUSTOM_CSS, encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
