#!/usr/bin/env python3
"""把 gitbook/（GitBook 格式）转换成 mdBook 源码，供 GitHub Pages 在线网页版发布。

用法：python3 scripts/mdbook_prep.py gitbook site
特性：
- 行内/行间公式转为 data-tex 属性，由浏览器端 KaTeX + 宏表无失真渲染；
- 每个代码块自动挂载语言标签与高对比度「一键复制」按钮（含 clipboard 与 execCommand 回退）；
- 表格包裹横向滚动容器，支持 320px~1440px 响应式阅读与亮/暗双主题切换。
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
git-repository-url = "https://github.com/BestDreamy/llm-rl-doc"
additional-css = ["custom.css"]
additional-js = ["web-enhance.js"]

[output.html.search]
enable = true
limit-results = 30
teaser-word-count = 40
use-boolean-and = true
boost-title = 2
boost-hierarchy = 1
boost-paragraph = 1
"""

HEAD = """<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
"""

WEB_ENHANCE_JS = r"""(function () {
  const KATEX_MACROS = {
    "\\bm": "\\boldsymbol",
    "\\E": "\\mathbb{E}",
    "\\KL": "D_{\\mathrm{KL}}",
    "\\TV": "D_{\\mathrm{TV}}",
    "\\argmax": "\\operatorname*{arg\\,max}",
    "\\clip": "\\operatorname{clip}",
    "\\ok": "\\text{✓}",
    "\\bad": "\\text{✗}"
  };

  function renderMathAll() {
    if (typeof window.katex === "undefined") return false;
    document.querySelectorAll("[data-tex]:not([data-rendered])").forEach((el) => {
      try {
        window.katex.render(el.dataset.tex || "", el, {
          displayMode: el.tagName === "DIV",
          throwOnError: false,
          strict: false,
          macros: KATEX_MACROS
        });
        el.setAttribute("data-rendered", "1");
      } catch (_err) {
        el.textContent = el.dataset.tex || "";
      }
    });
    return true;
  }

  function scheduleMath(tries) {
    if (renderMathAll()) return;
    if (tries > 0) {
      setTimeout(() => scheduleMath(tries - 1), 120);
    }
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    }
    return fallbackCopy(text);
  }

  function fallbackCopy(text) {
    return new Promise((resolve, reject) => {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      try {
        const ok = document.execCommand("copy");
        document.body.removeChild(ta);
        if (ok) resolve();
        else reject(new Error("execCommand failed"));
      } catch (err) {
        document.body.removeChild(ta);
        reject(err);
      }
    });
  }

  function detectLang(codeEl) {
    if (!codeEl) return "CODE";
    const cls = codeEl.className || "";
    const m = cls.match(/(?:language-|lang-)([a-zA-Z0-9_+-]+)/);
    if (!m) return "CODE";
    const map = {
      py: "PYTHON",
      python: "PYTHON",
      yaml: "YAML",
      yml: "YAML",
      bash: "BASH",
      sh: "SHELL",
      shell: "SHELL",
      tex: "LATEX",
      latex: "LATEX",
      json: "JSON"
    };
    return map[m[1].toLowerCase()] || m[1].toUpperCase();
  }

  const ICON_COPY = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>';
  const ICON_CHECK = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>';

  function enhanceCodeBlocks() {
    document.querySelectorAll("main pre").forEach((pre) => {
      if (pre.closest(".code-card")) return;
      const code = pre.querySelector("code");
      if (!code) return;

      // Remove mdBook's tiny hover-only button inside pre to avoid duplicate controls
      const oldBtns = pre.querySelector(".buttons");
      if (oldBtns) oldBtns.remove();

      const wrapper = document.createElement("div");
      wrapper.className = "code-card";

      const bar = document.createElement("div");
      bar.className = "code-toolbar";

      const langBadge = document.createElement("span");
      langBadge.className = "code-lang";
      langBadge.textContent = detectLang(code);

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-code-btn";
      copyBtn.setAttribute("aria-label", "一键复制代码");
      copyBtn.innerHTML = ICON_COPY + '<span>复制代码</span>';

      let resetTimer = null;
      copyBtn.addEventListener("click", () => {
        const raw = code.textContent || "";
        copyText(raw).then(() => {
          copyBtn.classList.add("copied");
          copyBtn.innerHTML = ICON_CHECK + '<span>已复制</span>';
          copyBtn.setAttribute("aria-label", "代码已复制到剪贴板");
          if (resetTimer) clearTimeout(resetTimer);
          resetTimer = setTimeout(() => {
            copyBtn.classList.remove("copied");
            copyBtn.innerHTML = ICON_COPY + '<span>复制代码</span>';
            copyBtn.setAttribute("aria-label", "一键复制代码");
          }, 1800);
        });
      });

      bar.appendChild(langBadge);
      bar.appendChild(copyBtn);
      pre.parentNode.insertBefore(wrapper, pre);
      wrapper.appendChild(bar);
      wrapper.appendChild(pre);
    });
  }

  function enhanceTables() {
    document.querySelectorAll("main table").forEach((tbl) => {
      if (tbl.parentElement && tbl.parentElement.classList.contains("table-scroll")) return;
      const wrap = document.createElement("div");
      wrap.className = "table-scroll";
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });
  }

  function initAll() {
    enhanceCodeBlocks();
    enhanceTables();
    scheduleMath(40);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initAll);
  } else {
    initAll();
  }
  window.addEventListener("load", () => scheduleMath(20));
})();
"""

CUSTOM_CSS = """:root {
  --doc-font-sans: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "Segoe UI", sans-serif;
  --doc-font-mono: "JetBrains Mono", "Fira Code", "SFMono-Regular", Consolas, monospace;
  --doc-border: #d8dee4;
  --doc-surface: #f6f8fa;
  --doc-code-bg: #f8fafc;
  --doc-code-bar: #eef2f6;
  --doc-code-text: #1f2328;
  --doc-muted: #59636e;
  --doc-btn-bg: #ffffff;
  --doc-btn-hover: #f3f4f6;
  --doc-copy-ok: #1a7f37;
  --doc-copy-ok-bg: #dafbe1;
}

.coal {
  --doc-border: #30363d;
  --doc-surface: #161b22;
  --doc-code-bg: #0d1117;
  --doc-code-bar: #161b22;
  --doc-code-text: #e6edf3;
  --doc-muted: #8b949e;
  --doc-btn-bg: #21262d;
  --doc-btn-hover: #30363d;
  --doc-copy-ok: #3fb950;
  --doc-copy-ok-bg: rgba(46, 160, 67, 0.16);
}

/* 主题只保留亮/暗两种 */
#rust, #navy, #ayu { display: none; }

body {
  font-family: var(--doc-font-sans);
  line-height: 1.72;
}

.content main {
  max-width: 880px;
}

/* 暗色主题：线稿 SVG 反色（保持色相），照片不动 */
.coal img[src$=".svg"] {
  filter: invert(0.88) hue-rotate(180deg);
}

main img[src$=".svg"] {
  display: block;
  max-width: 100%;
  height: auto;
  margin: 1rem auto;
  padding: 0.75rem;
  background: #ffffff;
  border: 1px solid var(--doc-border);
  border-radius: 6px;
  box-sizing: border-box;
}

.coal main img[src$=".svg"] {
  background: #f5f5f5;
}

/* 提示框体系 */
.hint {
  border-left: 4px solid;
  border-radius: 6px;
  padding: 0.75rem 1rem;
  margin: 1.15rem 0;
}
.hint > p:first-child { margin-top: 0; }
.hint > p:last-child { margin-bottom: 0; }
.hint-info { border-color: #2f6feb; background: rgba(47, 111, 235, 0.07); }
.hint-success { border-color: #1a7f37; background: rgba(26, 127, 55, 0.07); }
.hint-warning { border-color: #bf8700; background: rgba(191, 135, 0, 0.08); }
.hint-danger { border-color: #cf222e; background: rgba(207, 34, 46, 0.07); }

/* 原文引述框 */
blockquote {
  margin: 0.9rem 0;
  padding: 0.55rem 1rem;
  border-left: 3px solid var(--doc-muted);
  background: var(--doc-surface);
  border-radius: 0 6px 6px 0;
}

/* 显式一键复制代码卡片 */
.code-card {
  border: 1px solid var(--doc-border);
  border-radius: 8px;
  overflow: hidden;
  margin: 1.1rem 0;
  background: var(--doc-code-bg);
}

.code-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.4rem 0.75rem;
  background: var(--doc-code-bar);
  border-bottom: 1px solid var(--doc-border);
  font-family: var(--doc-font-sans);
}

.code-lang {
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--doc-muted);
}

.copy-code-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.25rem 0.65rem;
  border: 1px solid var(--doc-border);
  border-radius: 5px;
  background: var(--doc-btn-bg);
  color: var(--doc-code-text);
  font-size: 0.78rem;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.copy-code-btn:hover {
  background: var(--doc-btn-hover);
}

.copy-code-btn:focus-visible {
  outline: 2px solid #2f6feb;
  outline-offset: 2px;
}

.copy-code-btn.copied {
  color: var(--doc-copy-ok);
  border-color: var(--doc-copy-ok);
  background: var(--doc-copy-ok-bg);
}

.code-card pre {
  margin: 0 !important;
  border: none !important;
  border-radius: 0 !important;
  background: transparent !important;
}

.code-card pre > code {
  font-family: var(--doc-font-mono);
  font-size: 0.87rem;
  line-height: 1.55;
  padding: 0.9rem 1rem;
  display: block;
  overflow-x: auto;
}

.code-card .buttons {
  display: none !important;
}

/* 响应式表格与公式滚动 */
.table-scroll {
  width: 100%;
  overflow-x: auto;
  margin: 1rem 0;
}

.table-scroll table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.92rem;
}

.math.display {
  overflow-x: auto;
  padding: 0.25rem 0;
  margin: 0.9rem 0;
}
"""


def tex_attr(tex):
    # Encode | as &#124; so Pulldown-cmark never splits GFM tables on math pipes
    return html.escape(" ".join(tex.split()), quote=True).replace("|", "&#124;")


def convert(md):
    out = []
    token_re = re.compile(r"(^[ \t]*```.*?^[ \t]*```[ \t]*$|`[^`\n]+`)", flags=re.S | re.M)
    for i, part in enumerate(token_re.split(md)):
        if i % 2 == 0:
            part = re.sub(
                r"^([ \t]*)\$\$\n(.+?)\n[ \t]*\$\$$",
                lambda m: f'{m.group(1)}<div class="math display" data-tex="{tex_attr(m.group(2))}"></div>',
                part,
                flags=re.S | re.M,
            )
            part = re.sub(
                r"\$\$(.+?)\$\$",
                lambda m: f'<span class="math" data-tex="{tex_attr(m.group(1))}"></span>',
                part,
                flags=re.S,
            )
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
    (dst / "web-enhance.js").write_text(WEB_ENHANCE_JS, encoding="utf-8")
    (dst / "custom.css").write_text(CUSTOM_CSS, encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
