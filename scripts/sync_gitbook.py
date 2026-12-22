#!/usr/bin/env python3
"""纯 Python 将 chapters/*.tex 同步转换为 gitbook/*.md（无需 pandoc / xelatex）。

对齐 scripts/gitbook.py 的输出规范：
- 行内与行间公式统一使用 $$...$$（匹配 scripts/gitbook-math.lua 与 mdbook_prep.py）
- tcolorbox 映射为 {% hint style="..." %} ... {% endhint %}
- 粗体/斜体输出 <strong>/<em>，避免紧邻中文标点触发 CommonMark 定界异常
- 自动计算章/节/图/表编号并解析全部 \\ref{...}
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CH_DIR = ROOT / "chapters"
OUT = ROOT / "gitbook"

BOXES = {
    "goal": ("info", "本课目标"),
    "engineering": ("success", "和系统与工程的联系"),
    "agentic": ("info", "Agentic RL 场景差异"),
    "keypoint": ("warning", "关键点"),
    "intuition": ("warning", "直觉解码"),
    "summary": ("info", "本章小结"),
    "casestudy": ("info", "案例"),
    "tryit": ("success", "动手试试"),
    "timeline": ("warning", "技术年轮：新旧概念图谱"),
    "experiment": ("success", "对照实验与结果实证"),
    "sourcequote": ("info", "同行评审文献原文摘录"),
    "pitfall": ("danger", "常见误区"),
}

CIRCLED = {"1": "①", "2": "②", "3": "③", "4": "④", "5": "⑤", "6": "⑥", "7": "⑦", "8": "⑧", "9": "⑨"}

MATH_MACRO_REPL = [
    (r"\\argmax\b", r"\\operatorname*{arg\\,max}"),
    (r"\\clip\b", r"\\operatorname{clip}"),
    (r"\\E\b", r"\\mathbb{E}"),
    (r"\\KL\b", r"D_{\\mathrm{KL}}"),
    (r"\\TV\b", r"D_{\\mathrm{TV}}"),
    (r"\\ok\b", r"\\text{✓}"),
    (r"\\bad\b", r"\\text{✗}"),
]


def match_brace(s, i):
    depth = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError(f"Unbalanced brace near: {s[max(0, i-40):i+40]}")


def expand_math_macros(m):
    for pat, rep in MATH_MACRO_REPL:
        m = re.sub(pat, rep, m)
    return m.strip()


def unescape_code(s):
    s = s.replace(r"\allowbreak", "")
    s = s.replace(r"\_", "_").replace(r"\&", "&").replace(r"\%", "%").replace(r"\#", "#")
    s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\^{}", "^").replace(r"\^", "^")
    s = s.replace(r"\textasciitilde ", "~").replace(r"\textasciitilde", "~")
    s = s.replace(r"\$", "$").replace(r"\textbackslash{}", "\\").replace(r"\textbackslash", "\\")
    return s


def parse_toc():
    main_tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    items = re.findall(r"\\(part)\{([^}]*)\}|\\include\{chapters/([^}]*)\}|\\(appendix)", main_tex)
    toc = []
    chap_idx = 0
    in_app = False
    for _, part, ch, app in items:
        if part:
            toc.append(("part", part, None))
        elif app:
            in_app = True
            toc.append(("appendix", "附录", None))
        elif ch:
            if in_app:
                cnum = "A"
            else:
                chap_idx += 1
                cnum = str(chap_idx)
            toc.append(("chapter", ch, cnum))
    return main_tex, toc


def collect_labels(toc):
    labels = {}
    for kind, val, cnum in toc:
        if kind != "chapter":
            continue
        tex = (CH_DIR / f"{val}.tex").read_text(encoding="utf-8")
        # strip comments
        tex = re.sub(r"(?<!\\)%[^\n]*", "", tex)
        sec = subsec = fig = tab = 0
        pos = 0
        # scan commands in order
        pat = re.compile(r"\\(chapter|section|subsection|begin\{figure\}|begin\{table\}|label)\*?(?:\[[^\]]*\])?(?:\{([^}]*)\})?")
        for m in pat.finditer(tex):
            cmd = m.group(1)
            arg = m.group(2)
            if cmd == "section" and not tex[m.start():m.end()].startswith(r"\section*"):
                sec += 1
                subsec = 0
            elif cmd == "subsection" and not tex[m.start():m.end()].startswith(r"\subsection*"):
                subsec += 1
            elif cmd == "begin{figure}":
                fig += 1
            elif cmd == "begin{table}":
                tab += 1
            elif cmd == "label" and arg:
                if ":fig-" in arg or arg.startswith("fig:"):
                    labels[arg] = f"{cnum}.{fig}"
                elif ":tab-" in arg or arg.startswith("tab:"):
                    labels[arg] = f"{cnum}.{tab}"
                elif ":sec-" in arg or arg.startswith("sec:"):
                    labels[arg] = f"{cnum}.{sec}" + (f".{subsec}" if subsec else "")
                else:
                    labels[arg] = f"{cnum}.{sec}" if sec else str(cnum)
    return labels


def find_env(s, names, start=0):
    pat = re.compile(r"\\(begin|end)\{(%s)\}" % "|".join(names))
    depth, b, name = 0, None, None
    for m in pat.finditer(s, start):
        if m.group(1) == "begin":
            if depth == 0:
                b, name = m.start(), m.group(2)
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return b, m.end(), name
    return None


def split_row_cells(row):
    cells = []
    cur = []
    depth = 0
    in_math = False
    i = 0
    while i < len(row):
        c = row[i]
        if c == "\\":
            if i + 1 < len(row):
                cur.append(c + row[i + 1])
                i += 2
                continue
        if c == "$" and not (i > 0 and row[i - 1] == "\\"):
            in_math = not in_math
        elif not in_math:
            if c == "{":
                depth += 1
            elif c == "}":
                depth = max(0, depth - 1)
            elif c == "&" and depth == 0:
                cells.append("".join(cur).strip())
                cur = []
                i += 1
                continue
        cur.append(c)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def convert_tabular(body, convert_inline_fn):
    # strip repeated longtable header block between \endfirsthead and \endhead
    body = re.sub(r"\\endfirsthead.*?\\endhead", "", body, flags=re.S)
    # strip preamble lines up to \toprule or first data
    body = re.sub(r"\\(toprule|midrule|bottomrule|endfirsthead|endhead|endfoot|hline)\b", "", body)
    body = re.sub(r"\\addlinespace(\[[^\]]*\])?", "", body)
    # split rows by \\ (outside braces)
    rows_raw = re.split(r"\\\\(?:\s*\[[^\]]*\])?", body)
    rows = []
    ncols = 0
    for r in rows_raw:
        r = r.strip()
        if not r:
            continue
        mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", r, re.S)
        if mc:
            n = int(mc.group(1))
            txt = convert_inline_fn(mc.group(2).strip())
            rows.append(("sep", n, txt))
            ncols = max(ncols, n)
            continue
        cells_raw = split_row_cells(r)
        cells = []
        for c in cells_raw:
            cm = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c, re.S)
            if cm:
                span = int(cm.group(1))
                cells.append(convert_inline_fn(cm.group(2).strip()).replace("\n", " "))
                cells.extend([""] * max(0, span - 1))
            else:
                cells.append(convert_inline_fn(c).replace("\n", " "))
        # escape raw | inside table cell outside math/code? Better: replace | only outside $$..$$ and `..`
        safe_cells = []
        for c in cells:
            c = re.sub(r"\s+", " ", c).strip()
            safe_cells.append(c)
        ncols = max(ncols, len(safe_cells))
        rows.append(("row", safe_cells))
    if not rows:
        return ""
    md_lines = []
    header_emitted = False
    for item in rows:
        if item[0] == "sep":
            _, n, txt = item
            if not header_emitted:
                continue
            pad = [""] * max(0, ncols - 1)
            md_lines.append("| " + " | ".join([txt] + pad) + " |")
        else:
            cells = item[1] + [""] * (ncols - len(item[1]))
            md_lines.append("| " + " | ".join(cells) + " |")
            if not header_emitted:
                md_lines.append("| " + " | ".join([":---"] * ncols) + " |")
                header_emitted = True
    return "\n" + "\n".join(md_lines) + "\n"


def convert_tex(ch, cnum, tex, labels):
    placeholders = {}
    ph_counter = [0]

    def put_ph(val, block=False):
        ph_counter[0] += 1
        key = f"\x00PH{ph_counter[0]}\x00"
        placeholders[key] = val
        return f"\n\n{key}\n\n" if block else key

    # 1. lstlisting -> fenced code (before comment stripping so literal % inside code stays intact)
    def repl_lst(m):
        opt = m.group(1) or ""
        lang = ""
        lm = re.search(r"language\s*=\s*([A-Za-z0-9_+]+)", opt)
        if lm:
            lang = lm.group(1).lower()
            if lang == "yaml":
                lang = "yaml"
        code = m.group(2).strip("\r\n")
        return put_ph(f"```{lang}\n{code}\n```", block=True)

    tex = re.sub(r"\\begin\{lstlisting\}(\[[^\]]*\])?(.*?)\\end\{lstlisting\}", repl_lst, tex, flags=re.S)

    # Strip comments not preceded by backslash
    tex = re.sub(r"(?<!\\)%[^\n]*", "", tex)
    tex = tex.replace(r"\begingroup\sloppy", "").replace(r"\endgroup", "")
    tex = tex.replace(r"\begingroup", "")

    # 2. figure environments -> SVG asset link + caption
    fig_idx = [0]
    out, pos = [], 0
    while (env := find_env(tex, ("figure",), pos)):
        b, e, _ = env
        out.append(tex[pos:b])
        body = tex[b:e]
        fig_idx[0] += 1
        svg_name = f"{ch}-{fig_idx[0]}.svg"
        cap = ""
        cm = re.search(r"\\caption\{", body)
        if cm:
            ce = match_brace(body, cm.end() - 1)
            cap = body[cm.end():ce - 1]
        out.append(put_ph(("FIG", svg_name, f"{cnum}.{fig_idx[0]}", cap), block=True))
        pos = e
    tex = "".join(out) + tex[pos:]

    # 3. tcolorbox hints
    def box_begin(m):
        style, title = BOXES[m.group(1)]
        if m.group(2):
            title += m.group(2)[1:-1]
        return f"\n\nGBHINTBEGIN{style}GBSEP{title}GBEND\n\n"

    tex = re.sub(r"\\begin\{(%s)\}(\[[^\]]*\])?" % "|".join(BOXES), box_begin, tex)
    tex = re.sub(r"\\end\{(%s)\}" % "|".join(BOXES), "\n\nGBHINTCLOSE\n\n", tex)

    # 4. Display math: \[ ... \] and \begin{equation}...\end{equation}
    def repl_dmath(m):
        content = expand_math_macros(m.group(1))
        return put_ph(f"$$\n{content}\n$$", block=True)

    tex = re.sub(r"\\\[(.*?)\\\]", repl_dmath, tex, flags=re.S)
    tex = re.sub(r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}", repl_dmath, tex, flags=re.S)

    # 5. Inline math: $ ... $ (not preceded by \)
    def repl_imath(m):
        content = expand_math_macros(m.group(1))
        return put_ph(f"$${content}$$", block=False)

    tex = re.sub(r"(?<!\\)\$(?!\$)((?:\\.|[^$\\])+?)(?<!\\)\$", repl_imath, tex)

    # Helper for inline LaTeX -> Markdown
    def convert_inline(s):
        # \code{...} and \texttt{...}
        for cmd in ("code", "texttt"):
            while (m := re.search(r"\\%s\{" % cmd, s)):
                e = match_brace(s, m.end() - 1)
                inner = unescape_code(s[m.end():e - 1])
                ph = put_ph(f"`{inner}`", block=False)
                s = s[:m.start()] + ph + s[e:]
        # \href{url}{text}
        while (m := re.search(r"\\href\{", s)):
            e1 = match_brace(s, m.end() - 1)
            url = s[m.end():e1 - 1]
            e2 = match_brace(s, e1)
            txt = convert_inline(s[e1 + 1:e2 - 1])
            s = s[:m.start()] + f"[{txt}]({url})" + s[e2:]
        # \url{url}
        while (m := re.search(r"\\url\{", s)):
            e = match_brace(s, m.end() - 1)
            url = s[m.end():e - 1]
            s = s[:m.start()] + f"<{url}>" + s[e:]
        # \textbf, \textit, \emph
        for cmd, tag in (("textbf", "strong"), ("textit", "em"), ("emph", "em")):
            while (m := re.search(r"\\%s\{" % cmd, s)):
                e = match_brace(s, m.end() - 1)
                inner = convert_inline(s[m.end():e - 1])
                s = s[:m.start()] + f"<{tag}>{inner}</{tag}>" + s[e:]
        # \textcircled{N}
        s = re.sub(r"\\textcircled\{(\d)\}", lambda m: CIRCLED.get(m.group(1), m.group(1)), s)
        # \ref{...}
        s = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), m.group(1)), s)
        s = re.sub(r"\\label\{[^}]*\}", "", s)
        s = s.replace(r"\ok", "✓").replace(r"\bad", "✗").replace(r"\allowbreak", "")
        s = s.replace(r"\,", " ").replace(r"\ ", " ").replace("~", " ")
        s = s.replace("---", "—").replace("--", "–")
        s = s.replace(r"\&", "&").replace(r"\%", "%").replace(r"\#", "#").replace(r"\_", "_").replace(r"\$", "$")
        s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\quad", "　").replace(r"\qquad", "　　")
        s = s.replace("``", "“").replace("''", "”")
        # Strip trailing LaTeX \\ at end of line; mid-line \\ becomes newline
        s = re.sub(r"[ \t]*\\\\(?:\[[^\]]*\])?[ \t]*\n", "\n", s)
        s = re.sub(r"[ \t]*\\\\(?:\[[^\]]*\])?[ \t]*", "\n", s)
        return s

    def convert_inline_with_math(s):
        s = re.sub(r"(?<!\\)\$(?!\$)((?:\\.|[^$\\])+?)(?<!\\)\$", repl_imath, s)
        return convert_inline(s)

    def sanitize_table_pipes(val):
        if not isinstance(val, str):
            return val
        if val.startswith("$$") and val.endswith("$$"):
            inner = val[2:-2]
            inner = inner.replace(r"\|", r"\Vert ")
            # Replace balanced |...| (like |y_i|) with \lvert ... \rvert
            inner = re.sub(r"\|([^|]+)\|", r"\\lvert \1\\rvert", inner)
            inner = inner.replace("|", r"\mid ")
            return f"$${inner}$$"
        return val.replace("|", r"\|")

    def convert_table_cell(s):
        res = convert_inline(s)
        for ph_k in re.findall(r"\x00PH\d+\x00", res):
            val = placeholders.get(ph_k)
            if isinstance(val, str) and "|" in val:
                new_ph = put_ph(sanitize_table_pipes(val), block=False)
                res = res.replace(ph_k, new_ph)
        return res.replace("|", r"\|")

    # 6. Tables: \begin{table}...\end{table}, \begin{tabularx}, \begin{tabular}, \begin{longtable}
    tab_idx = [0]
    out, pos = [], 0
    while (env := find_env(tex, ("table",), pos)):
        b, e, _ = env
        out.append(tex[pos:b])
        body = tex[b:e]
        tab_idx[0] += 1
        cap = ""
        cm = re.search(r"\\caption\{", body)
        if cm:
            ce = match_brace(body, cm.end() - 1)
            cap = convert_inline(body[cm.end():ce - 1])
            body = body[:cm.start()] + body[ce:]
        body = re.sub(r"\\label\{[^}]*\}", "", body)
        body = re.sub(r"^\\begin\{table\}(\[[^\]]*\])?|\\end\{table\}$", "", body)
        body = body.replace("\\centering", "").replace("\\small", "").replace("\\footnotesize", "")
        # extract inner tabular/tabularx
        tenv = find_env(body, ("tabularx", "tabular"))
        if tenv:
            tb, te, tname = tenv
            tbody = body[tb:te]
            if tname == "tabularx":
                m = re.match(r"\\begin\{tabularx\}\{[^}]*\}\{", tbody)
                spec_end = match_brace(tbody, m.end() - 1)
                tbody = tbody[spec_end:].replace(r"\end{tabularx}", "")
            else:
                m = re.match(r"\\begin\{tabular\}\{", tbody)
                spec_end = match_brace(tbody, m.end() - 1)
                tbody = tbody[spec_end:].replace(r"\end{tabular}", "")
            md_tab = convert_tabular(tbody, convert_table_cell)
            hdr = f"\n**表 {cnum}.{tab_idx[0]}　{cap}**\n" if cap else "\n"
            out.append(put_ph(hdr + md_tab, block=True))
        pos = e
    tex = "".join(out) + tex[pos:]

    # Standalone tabular / tabularx / longtable (e.g., inside \begin{center} or glossary)
    out, pos = [], 0
    while (env := find_env(tex, ("tabularx", "tabular", "longtable"), pos)):
        b, e, tname = env
        out.append(tex[pos:b])
        tbody = tex[b:e]
        if tname == "tabularx":
            m = re.match(r"\\begin\{tabularx\}\{[^}]*\}\{", tbody)
            spec_end = match_brace(tbody, m.end() - 1)
            tbody = tbody[spec_end:].replace(r"\end{tabularx}", "")
        elif tname == "longtable":
            m = re.match(r"\\begin\{longtable\}\{", tbody)
            spec_end = match_brace(tbody, m.end() - 1)
            tbody = tbody[spec_end:].replace(r"\end{longtable}", "")
        else:
            m = re.match(r"\\begin\{tabular\}\{", tbody)
            spec_end = match_brace(tbody, m.end() - 1)
            tbody = tbody[spec_end:].replace(r"\end{tabular}", "")
        out.append(put_ph(convert_tabular(tbody, convert_table_cell), block=True))
        pos = e
    tex = "".join(out) + tex[pos:]

    # Convert \begin{quote} ... \end{quote} into clean Markdown blockquotes
    out, pos = [], 0
    while (env := find_env(tex, ("quote",), pos)):
        b, e, _ = env
        out.append(tex[pos:b])
        qbody = tex[b:e]
        qbody = re.sub(r"^\\begin\{quote\}", "", qbody)
        qbody = re.sub(r"\\end\{quote\}$", "", qbody)
        qbody = re.sub(r"\\(small|footnotesize|itshape|raggedright|rmfamily)\b", "", qbody)
        qbody = convert_inline(qbody).strip()
        qlines = []
        for ql in qbody.splitlines():
            qls = ql.strip()
            if qls:
                qlines.append(f"> {qls}")
        out.append("\n\n" + "\n>\n".join(qlines) + "\n\n" if qlines else "\n")
        pos = e
    tex = "".join(out) + tex[pos:]

    tex = tex.replace(r"\begin{center}", "").replace(r"\end{center}", "")
    tex = re.sub(r"(?m)^\s*\{\\small\s*$", "", tex)
    tex = re.sub(r"(?m)^\s*\\small\s*$", "", tex)
    tex = re.sub(r"(?m)^\s*\{\\footnotesize\s*$", "", tex)
    tex = re.sub(r"(?m)^\s*\\footnotesize\s*$", "", tex)

    # 7. Lists (itemize / enumerate), handling nesting cleanly
    def convert_lists(s):
        while (env := find_env(s, ("itemize", "enumerate"))):
            b, e, name = env
            inner = s[b:e]
            inner = re.sub(r"^\\begin\{%s\}(\[[^\]]*\])?" % name, "", inner)
            inner = re.sub(r"\\end\{%s\}$" % name, "", inner)
            # First recursively convert any nested lists inside inner
            inner_conv = convert_lists(inner)
            # Split by top-level \item
            parts = re.split(r"(?<!\S)\\item\b", inner_conv)
            lines = []
            idx = 0
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                idx += 1
                prefix = f"{idx}.  " if name == "enumerate" else "  - "
                sublines = p.splitlines()
                first = sublines[0].strip()
                lines.append(f"{prefix}{first}")
                for sl in sublines[1:]:
                    if sl.strip():
                        lines.append(("    " if sl.lstrip().startswith(("-", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.")) else "    ") + sl.rstrip())
                    else:
                        lines.append("")
            block = "\n" + "\n\n".join(lines) + "\n"
            s = s[:b] + block + s[e:]
        return s

    tex = convert_lists(tex)

    # 8. Headings (use match_brace so nested commands like \code{...} inside headings stay intact)
    for cmd, md_hdr in (("chapter", "#"), ("section", "##"), ("subsection", "###"), ("subsubsection", "####")):
        while (m := re.search(r"\\%s\*?\{" % cmd, tex)):
            e = match_brace(tex, m.end() - 1)
            inner = tex[m.end():e - 1]
            prefix = "\n" if cmd != "chapter" else ""
            tex = tex[:m.start()] + f"{prefix}{md_hdr} {inner}\n" + tex[e:]
    tex = re.sub(r"\\addcontentsline\{[^}]*\}\{[^}]*\}\{[^}]*\}", "", tex)

    # 9. Inline formatting on remaining text
    tex = convert_inline(tex)
    tex = re.sub(r"\{\\raggedright(.*?)\\par\}", r"\1", tex, flags=re.S)
    tex = tex.replace(r"\par", "")
    # Remove stray single braces used for {\small ...}
    tex = re.sub(r"(?m)^\s*[\{\}]\s*$", "", tex)

    # 10. Replace hints
    tex = re.sub(r"GBHINTBEGIN(\w+)GBSEP(.*?)GBEND",
                 lambda m: f'{{% hint style="{m.group(1)}" %}}\n**{m.group(2)}**', tex)
    tex = tex.replace("GBHINTCLOSE", "{% endhint %}")

    # 11. Restore placeholders (iteratively in case placeholders nested inside captions/tables)
    for _ in range(5):
        changed = False
        for k, v in list(placeholders.items()):
            if k in tex:
                if isinstance(v, tuple) and v[0] == "FIG":
                    _, svg_name, fnum, raw_cap = v
                    cap_md = convert_inline_with_math(raw_cap)
                    for _ in range(3):
                        for pk, pv in placeholders.items():
                            if pk in cap_md and not isinstance(pv, tuple):
                                cap_md = cap_md.replace(pk, pv)
                    rep = f"![](assets/{svg_name})\n\n*图 {fnum}　{cap_md}*"
                    tex = tex.replace(k, rep)
                else:
                    tex = tex.replace(k, v)
                changed = True
        if not changed:
            break

    tex = re.sub(r"\n{3,}", "\n\n", tex).strip() + "\n"
    return tex


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    main_tex, toc = parse_toc()
    labels = collect_labels(toc)

    summary = ["# Summary\n", "* [前言与学习路线](README.md)"]
    count = 0
    for kind, val, cnum in toc:
        if kind == "part":
            summary.append(f"\n## {val}\n")
        elif kind == "appendix":
            summary.append("\n## 附录\n")
        else:
            tex = (CH_DIR / f"{val}.tex").read_text(encoding="utf-8")
            cm = re.search(r"\\chapter\*?\{", tex)
            if cm:
                ce = match_brace(tex, cm.end() - 1)
                raw_title = tex[cm.end():ce - 1]
                title = unescape_code(re.sub(r"\\code\{([^}]*)\}", r"`\1`", raw_title))
            else:
                title = val
            summary.append(f"* [{title}]({val}.md)")
            md = convert_tex(val, cnum, tex, labels)
            (OUT / f"{val}.md").write_text(md, encoding="utf-8")
            count += 1

    # README.md for gitbook
    route_m = re.search(r"\\chapter\*\{学习路线\}(.*?)\\mainmatter", main_tex, re.S)
    route_tex = route_m.group(1).replace(r"\addcontentsline{toc}{chapter}{学习路线}", "") if route_m else ""
    route_md = convert_tex("README", "0", route_tex, labels)
    (OUT / "README.md").write_text(
        "# LLM 强化学习与工程实践讲义\n\n"
        "系统覆盖 LLM RL 与 Agentic RL 的数学基石、策略优化算法演进、MoE 训推一致性与大规模分布式 Infra 的开源中文讲义。\n\n"
        "{% hint style=\"info\" %}\n"
        "**在线网页版使用提示与全书实战大项目**\n\n"
        "- **代码块一键复制**：全书每段代码块右上角均配备高对比度「复制代码」按钮，点击即刻复制完整命令或脚本。\n"
        "- **双线循序渐进大项目（零第三方依赖可直接运行）**：第 1–8 章逐步组装算法主线 `algo_rlvr_reasoner`，第 9–15 章逐步组装系统主线 `infra_async_engine`，详见 [第 16 章：全书实战大项目](s7-01-capstone-projects.md)（支持 `--mode algo`、`--mode infra` 与合体 `--mode fullstack`）。\n"
        "{% endhint %}\n\n"
        "## 学习路线\n\n" + route_md,
        encoding="utf-8",
    )
    (OUT / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Synced {count} chapters -> {OUT}")


if __name__ == "__main__":
    main()
