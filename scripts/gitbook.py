#!/usr/bin/env python3
"""把 LaTeX 讲义转换为 GitBook（Markdown + SUMMARY.md）。

用法：python3 scripts/gitbook.py [-j JOBS]
依赖：pandoc、xelatex、pdftocairo。图号/交叉引用取自 `make` 生成的 chapters/*.aux，缺失时退化为标签名。
"""
import argparse
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "gitbook"
ASSETS = OUT / "assets"
BUILD = ROOT / "gitbook-build"

GRAPHIC_ENVS = ("tikzpicture", "pgfplots")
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
MACROS = r"""
\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\ok}{✓}
\newcommand{\bad}{✗}
\newcommand{\allowbreak}{}
\newcommand{\argmax}{\operatorname*{arg\,max}}
\newcommand{\clip}{\operatorname{clip}}
\newcommand{\E}{\mathbb{E}}
\newcommand{\KL}{D_{\mathrm{KL}}}
\newcommand{\TV}{D_{\mathrm{TV}}}
"""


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
    raise ValueError("unbalanced braces")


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


def pop_cmd(body, cmd):
    m = re.search(r"\\%s\*?(\[[^\]]*\])?\{" % cmd, body)
    if not m:
        return body, None
    e = match_brace(body, m.end() - 1)
    return body[:m.start()] + body[e:], body[m.end():e - 1]


def load_labels():
    labels = {}
    for aux in (ROOT / "chapters").glob("*.aux"):
        for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux.read_text(encoding="utf-8", errors="ignore")):
            labels[m.group(1)] = m.group(2)
    return labels


def chapter_defs(tex):
    spans, pos = [], 0
    while (env := find_env(tex, GRAPHIC_ENVS, pos)):
        spans.append(env[:2])
        pos = env[1]
    defs, pos = [], 0
    for m in re.finditer(r"\\(tikzset|newcommand)\{", tex):
        if m.start() < pos or any(b < m.start() < e for b, e in spans):
            continue
        e = match_brace(tex, m.end() - 1)
        if m.group(1) == "newcommand":
            e2 = re.match(r"\s*(\[\d\])?\s*\{", tex[e:])
            if e2:
                e = match_brace(tex, e + e2.end() - 1)
        defs.append(tex[m.start():e])
        pos = e
    return "\n".join(defs)


def convert_image(name, stem):
    src = ROOT / "figures" / name
    if not src.exists():
        src = next((ROOT / "figures").glob(name + ".*"))
    if src.suffix == ".pdf":
        dst = ASSETS / f"{stem}.svg"
        subprocess.run(["pdftocairo", "-svg", str(src), str(dst)], check=True)
    else:
        dst = ASSETS / f"{stem}{src.suffix}"
        shutil.copy(src, dst)
    return dst.name


def preprocess(ch, tex, labels):
    figs = []

    def gfig(code):
        name = f"{ch}-{len(figs) + 1}.svg"
        figs.append((name, code))
        return name

    def image_for(body):
        if find_env(body, ("tikzpicture",)):
            return gfig(body)
        m = re.search(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", body)
        return convert_image(m.group(2), Path(m.group(2)).stem) if m else None

    out, pos = [], 0
    while (env := find_env(tex, ("figure",), pos)):
        b, e, _ = env
        body = re.sub(r"^\\begin\{figure\}(\[[^\]]*\])?|\\end\{figure\}$", "", tex[b:e])
        body, cap = pop_cmd(body, "caption")
        body, lab = pop_cmd(body, "label")
        body = body.replace("\\centering", "")
        img = image_for(body)
        out.append(tex[pos:b])
        if img:
            num = labels.get(lab) if lab else None
            cap = (f"图 {num}　" if num else "") + (cap or "")
            out.append(f"\n\\begin{{figure}}\n\\includegraphics{{assets/{img}}}\n\\caption{{{cap}}}\n\\end{{figure}}\n")
        else:
            out.append(body)
        pos = e
    tex = "".join(out) + tex[pos:]

    out, pos = [], 0
    while (env := find_env(tex, ("tikzpicture",), pos)):
        b, e, _ = env
        out += [tex[pos:b], f"\\includegraphics{{assets/{gfig(tex[b:e])}}}"]
        pos = e
    tex = "".join(out) + tex[pos:]

    def box_begin(m):
        style, title = BOXES[m.group(1)]
        if m.group(2):
            title += m.group(2)[1:-1]
        return f"\n\nGBHINTBEGIN{style}GBSEP{title}GBEND\n\n"
    tex = re.sub(r"\\begin\{(%s)\}(\[[^\]]*\])?" % "|".join(BOXES), box_begin, tex)
    tex = re.sub(r"\\end\{(%s)\}" % "|".join(BOXES), "\n\nGBHINTCLOSE\n\n", tex)

    def tabx(m):
        e = match_brace(tex_ref[0], m.end() - 1)
        spec = tex_ref[0][m.end():e - 1]
        spec = re.sub(r">\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", "", spec)
        spec = re.sub(r"[pmb]\{[^}]*\}", "l", spec).replace("X", "l").replace(" ", "")
        return f"\\begin{{tabular}}{{{spec}}}", e
    out, pos = [], 0
    tex_ref = [tex]
    for m in re.finditer(r"\\begin\{tabularx\}\{[^}]*\}\{", tex):
        rep, e = tabx(m)
        out += [tex[pos:m.start()], rep]
        pos = e
    tex = ("".join(out) + tex[pos:]).replace("\\end{tabularx}", "\\end{tabular}")

    tex = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), m.group(1)), tex)
    return tex, figs


def figure_doc(defs, figs):
    pre = (ROOT / "preamble.tex").read_text(encoding="utf-8")
    pre = re.sub(r"\\documentclass\[[^\]]*\]\{ctexbook\}",
                 r"\\documentclass[varwidth=16cm,border=6pt,multi=gbfig]{standalone}\n"
                 r"\\usepackage[fontset=none]{ctex}", pre, count=1)
    pages = "\n".join(f"\\begin{{gbfig}}\\centering\n{code}\n\\end{{gbfig}}" for _, code in figs)
    return ("\\def\\DISABLETIKZEXT{1}\n" + pre + "\n\\graphicspath{{%s/figures/}}\n" % ROOT.as_posix()
            + "\\newenvironment{gbfig}{}{}\n\\standaloneenv{gbfig}\n\\begin{document}\n"
            + defs + "\n" + pages + "\n\\end{document}\n")


def render_figs(ch, doc, figs):
    if not figs:
        return
    tex = BUILD / f"{ch}.tex"
    pdf = BUILD / f"{ch}.pdf"
    if not (pdf.exists() and tex.exists() and tex.read_text(encoding="utf-8") == doc):
        tex.write_text(doc, encoding="utf-8")
        pdf.unlink(missing_ok=True)
        subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                       cwd=BUILD, stdout=subprocess.DEVNULL, check=False)
        if not pdf.exists():
            raise RuntimeError(f"{ch}: 图形编译失败，见 {BUILD / (ch + '.log')}")
    for i, (name, _) in enumerate(figs, 1):
        subprocess.run(["pdftocairo", "-svg", "-f", str(i), "-l", str(i), str(pdf), str(ASSETS / name)], check=True)


def to_markdown(tex):
    md = subprocess.run(["pandoc", "-f", "latex", "-t", "gfm", "--wrap=none",
                         "--lua-filter", str(ROOT / "scripts" / "gitbook-math.lua")],
                        input=MACROS + tex, capture_output=True, text=True, encoding="utf-8", check=True).stdout
    md = re.sub(r"GBHINTBEGIN(\w+)GBSEP(.*?)GBEND",
                lambda m: f'{{% hint style="{m.group(1)}" %}}\n**{m.group(2)}**', md)
    md = md.replace("GBHINTCLOSE", "{% endhint %}")
    md = re.sub(r"^!\[(.+)\]\((assets/[^)]+)\)$", r"![](\2)\n\n*\1*", md, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=8)
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    ASSETS.mkdir(parents=True)
    BUILD.mkdir(exist_ok=True)
    labels = load_labels()
    main_tex = (ROOT / "main.tex").read_text(encoding="utf-8")

    toc = re.findall(r"\\(part)\{([^}]*)\}|\\include\{chapters/([^}]*)\}|\\(appendix)", main_tex)
    jobs, summary = [], ["# Summary\n", "* [前言与学习路线](README.md)"]
    for _, part, ch, appendix in toc:
        if part:
            summary.append(f"\n## {part}\n")
        elif appendix:
            summary.append("\n## 附录\n")
        else:
            tex = (ROOT / "chapters" / f"{ch}.tex").read_text(encoding="utf-8")
            title = re.search(r"\\chapter\*?\{([^}]*)\}", tex).group(1)
            summary.append(f"* [{title}]({ch}.md)")
            body, figs = preprocess(ch, tex, labels)
            jobs.append((ch, body, figs, figure_doc(chapter_defs(tex), figs)))

    with ThreadPoolExecutor(args.j) as ex:
        list(ex.map(lambda j: render_figs(j[0], j[3], j[2]), jobs))
        mds = list(ex.map(lambda j: to_markdown(j[1]), jobs))
    for (ch, *_), md in zip(jobs, mds):
        (OUT / f"{ch}.md").write_text(md, encoding="utf-8")

    route = re.search(r"\\chapter\*\{学习路线\}(.*?)\\mainmatter", main_tex, re.S).group(1)
    route = route.replace("\\addcontentsline{toc}{chapter}{学习路线}", "")
    (OUT / "README.md").write_text(
        "# LLM 强化学习与工程实践讲义\n\n"
        "系统覆盖 LLM RL 与 Agentic RL 的数学基石、策略优化算法演进、MoE 训推一致性与大规模分布式 Infra 的开源中文讲义。\n\n"
        "## 学习路线\n\n" + to_markdown(route),
        encoding="utf-8",
    )
    (OUT / "SUMMARY.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"done: {len(jobs)} chapters, {sum(len(j[2]) for j in jobs)} figures -> {OUT}")


if __name__ == "__main__":
    main()
