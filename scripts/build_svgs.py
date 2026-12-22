#!/usr/bin/env python3
"""为 gitbook/assets/*.svg 生成全书 51 幅矢量配图（免 XeLaTeX / pdf2svg）。"""
import math
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent.parent / "gitbook" / "assets"

FONT = '"Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "Helvetica Neue", Arial, sans-serif'
MONO = '"Consolas", "Noto Sans Mono CJK SC", monospace'

C_BLUE_BG, C_BLUE_BD = "#eef4ff", "#2563eb"
C_GREEN_BG, C_GREEN_BD = "#ecfdf5", "#16a34a"
C_ORANGE_BG, C_ORANGE_BD = "#fff7ed", "#ea580c"
C_RED_BG, C_RED_BD = "#fef2f2", "#dc2626"
C_PURPLE_BG, C_PURPLE_BD = "#f5f3ff", "#7c3aed"
C_GRAY_BG, C_GRAY_BD = "#f3f4f6", "#4b5563"
C_TEAL_BG, C_TEAL_BD = "#f0fdfa", "#0d9488"
C_YELLOW_BG, C_YELLOW_BD = "#fefce8", "#ca8a04"


class SvgCanvas:
    def __init__(self, w: int, h: int, title: str = ""):
        self.w, self.h = w, h
        self.elems = []
        if title:
            self.elems.append(f"<title>{escape(title)}</title>")
        self.elems.append(f'<rect width="{w}" height="{h}" fill="#ffffff" rx="6"/>')

    def box(self, x, y, w, h, lines, fill=C_GRAY_BG, stroke=C_GRAY_BD, title_bold=True, fs=13, rx=8):
        self.elems.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
        )
        lh = fs + 6
        total_h = len(lines) * lh
        start_y = y + (h - total_h) / 2 + fs
        cx = x + w / 2
        for i, line in enumerate(lines):
            fw = "700" if (i == 0 and title_bold) else "400"
            self.elems.append(
                f'<text x="{cx}" y="{start_y + i*lh:.1f}" text-anchor="middle" '
                f'font-family={FONT!r} font-size="{fs}" font-weight="{fw}" fill="#111827">{escape(line)}</text>'
            )

    def left_box(self, x, y, w, h, lines, fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12.5, rx=8):
        self.elems.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
        )
        lh = fs + 6
        total_h = len(lines) * lh
        start_y = y + max(20, (h - total_h) / 2 + fs)
        for i, line in enumerate(lines):
            fw = "700" if i == 0 else "400"
            self.elems.append(
                f'<text x="{x + 14}" y="{start_y + i*lh:.1f}" text-anchor="start" '
                f'font-family={FONT!r} font-size="{fs}" font-weight="{fw}" fill="#1f2937">{escape(line)}</text>'
            )

    def text(self, x, y, s, anchor="middle", fs=13, bold=False, color="#111827", rotate=0):
        fw = "700" if bold else "400"
        tr = f' transform="rotate({rotate} {x} {y})"' if rotate else ""
        self.elems.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family={FONT!r} '
            f'font-size="{fs}" font-weight="{fw}" fill="{color}"{tr}>{escape(s)}</text>'
        )

    def arrow(self, x1, y1, x2, y2, color="#374151", dashed=False, w=1.8):
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.elems.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{w}"{dash} marker-end="url(#arr)"/>'
        )

    def poly_arrow(self, pts, color="#374151", dashed=False, w=1.8):
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.elems.append(
            f'<polyline points="{p}" fill="none" stroke="{color}" '
            f'stroke-width="{w}"{dash} marker-end="url(#arr)"/>'
        )

    def line(self, x1, y1, x2, y2, color="#d1d5db", dashed=False, w=1.2):
        dash = ' stroke-dasharray="4 4"' if dashed else ""
        self.elems.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"{dash}/>'
        )

    def curve(self, pts, color="#2563eb", w=2.5, dashed=False, fill=None):
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        fl = fill if fill else "none"
        self.elems.append(
            f'<polyline points="{p}" fill="{fl}" stroke="{color}" stroke-width="{w}"{dash}/>'
        )

    def save(self, name: str):
        defs = (
            '<defs>'
            '<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#374151"/>'
            '</marker>'
            '</defs>'
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n{defs}\n'
            + "\n".join(self.elems)
            + "\n</svg>\n"
        )
        (OUT_DIR / name).write_text(svg, encoding="utf-8")


def _gauss(x, mu, sig):
    return math.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * math.sqrt(2 * math.pi))


def _bimodal(x):
    return 0.55 * _gauss(x, -1.8, 0.55) + 0.45 * _gauss(x, 1.8, 0.55)


def build_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_svg in OUT_DIR.glob("*.svg"):
        old_svg.unlink()

    # 0.1 s0-00-intro-rl-intuition-1.svg : Tech Evolution Timeline (1992-2026)
    c = SvgCanvas(860, 290, "LLM RL Tech Timeline 1992-2026")
    c.text(430, 26, "全书技术演进时间轴（1992-2026）：区分三十年前经典基石与近两年新前沿", fs=14, bold=True)
    c.arrow(30, 56, 830, 56, color="#6b7280", w=2.2)
    c.text(100, 46, "1992-2017 (旧基石)", fs=11, bold=True, color="#4b5563")
    c.text(320, 46, "2021-2023 (对齐年代)", fs=11, bold=True, color=C_BLUE_BD)
    c.text(550, 46, "2024-2025上 (推理爆发)", fs=11, bold=True, color=C_ORANGE_BD)
    c.text(755, 46, "2025下-2026 (新前沿)", fs=11, bold=True, color=C_GREEN_BD)
    eras = [
        (18, "1992-2017 经典 RL", ["REINFORCE / GAE", "PPO Clip / KL 正则", "(数学底盘长期未变)"], C_GRAY_BG, C_GRAY_BD),
        (186, "2021-2023 对齐年代", ["SFT Prompt Mask", "InstructGPT RLHF", "DPO / vLLM PagedAttn"], C_BLUE_BG, C_BLUE_BD),
        (354, "2024-2025 上半场", ["GRPO / SGLang Radix", "R1 RLVR / DAPO", "Dr.GRPO / ProRL / AReaL"], C_ORANGE_BG, C_ORANGE_BD),
        (522, "2025 下半场-V3.2", ["MoE R3 / IcePop", "GSPO / CISPO / SAPO", "OPD 在线策略蒸馏"], C_PURPLE_BG, C_PURPLE_BD),
        (690, "2026 Agentic 前沿", ["Multi-Turn TITO", "slime APRIL / Wide-EP", "Batch-Invariant 确定核"], C_GREEN_BG, C_GREEN_BD),
    ]
    for i, (x, t, ls, bg, bd) in enumerate(eras):
        c.left_box(x, 78, 152, 180, [t, ""] + ls, fill=bg, stroke=bd, fs=11)
        if i < 4:
            c.arrow(x + 152, 168, eras[i + 1][0], 168)
    c.save("s0-00-intro-rl-intuition-1.svg")

    # 0.2 s0-00-intro-rl-intuition-2.svg : Five-Stage Evolution
    c = SvgCanvas(860, 280, "LLM Training Five Stages")
    c.text(430, 26, "大语言模型训练五阶段全景图：从 Pretraining -> SFT -> RLHF -> RLVR -> Agentic RL", fs=14, bold=True)
    stages5 = [
        (18, "1. 预训练", ["读几万亿字杂书", "唯一任务: 猜下一个词", "-> 懂知识但不会对话"], C_GRAY_BG, C_GRAY_BD),
        (186, "2. SFT 监督微调", ["人工写标准问答集", "逐字临摹标准答案", "-> 学会按格式作答"], C_BLUE_BG, C_BLUE_BD),
        (354, "3. RLHF 偏好对齐", ["挑出 '回答 A 胜 B'", "先训裁判 RM 再带练", "-> 语气安全礼貌得体"], C_PURPLE_BG, C_PURPLE_BD),
        (522, "4. RLVR 刷题开窍", ["取消 RM, 用单测脚本", "千万次独立试错打分", "-> 自发学会验算回溯"], C_ORANGE_BG, C_ORANGE_BD),
        (690, "5. Agentic RL", ["发真电脑进沙盒/Bash", "看报错改代码再重跑", "-> 学会真实世界排错"], C_GREEN_BG, C_GREEN_BD),
    ]
    for i, (x, t, ls, bg, bd) in enumerate(stages5):
        c.left_box(x, 54, 152, 195, [t, ""] + ls, fill=bg, stroke=bd, fs=11)
        if i < 4:
            c.arrow(x + 152, 152, stages5[i + 1][0], 152)
    c.save("s0-00-intro-rl-intuition-2.svg")

    # 0.3 s0-00-intro-rl-intuition-3.svg : RLHF Two-Stage Pipeline
    c = SvgCanvas(820, 300, "RLHF Two-Stage Pipeline")
    c.text(410, 26, "经典 RLHF 两段式全景：人类只选好坏对 -> 训练奖励模型 RM -> 驱动在线 PPO", fs=13.5, bold=True)
    c.box(25, 52, 220, 96, ["SFT 模型", "针对同一个题目生成", "两条不同回答 y_w, y_l"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(300, 52, 220, 96, ["人类标注员排序", "挑出好回答 y_w > y_l", "(只选偏好，不写答案)"], fill=C_PURPLE_BG, stroke=C_PURPLE_BD, fs=11.5)
    c.box(575, 52, 220, 96, ["训练 Reward Model", "学会模仿人类口味:", "r_phi(x,y_w) > r_phi(x,y_l)"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(165, 186, 490, 92, ["RL 在线强化循环 (PPO / GRPO)", "模型生成新草稿 y -> 裁判 r_phi 自动打分 + 安全绳 KL 拉住不胡说 (pi_ref)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(245, 100, 300, 100)
    c.arrow(520, 100, 575, 100)
    c.poly_arrow([(685, 148), (685, 232), (655, 232)], color=C_ORANGE_BD)
    c.poly_arrow([(135, 148), (135, 232), (165, 232)], color=C_BLUE_BD, dashed=True)
    c.save("s0-00-intro-rl-intuition-3.svg")

    # 0.4 s0-00-intro-rl-intuition-4.svg : Rollout Black-Box Detail
    c = SvgCanvas(820, 220, "Rollout Black-Box Trajectory")
    c.text(410, 26, "RL 中的 Rollout (轨迹采样) 全貌：不止吐文字，还要封存黑匣子状态供反传", fs=13.5, bold=True)
    c.box(25, 62, 165, 118, ["1 条题目 x", "(\"17*24=?\")"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12)
    c.box(235, 62, 235, 118, ["推理引擎并行采样 (G=4)", "vLLM / SGLang (temp=1.0)", "逐词按概率掷骰子探索"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    c.left_box(515, 52, 280, 138, [
        "黑匣子打包存入 Rollout Buffer：",
        "1. 完整 Token IDs (y_1..y_T)",
        "2. 生成时旧概率 old_logp",
        "3. 角色掩码 loss_mask",
        "4. 裁判返回的终局奖励 R_i"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(190, 121, 235, 121)
    c.arrow(470, 121, 515, 121)
    c.save("s0-00-intro-rl-intuition-4.svg")

    # 0.5 s0-00-intro-rl-intuition-5.svg : Agentic Multi-Turn Loop & loss_mask
    c = SvgCanvas(860, 220, "Agentic Multi-Turn Loop and Mask")
    c.text(430, 26, "Agentic RL 多轮交互轨迹与 loss_mask 隔离：仅模型自己说出的词 mask=1，沙盒输出禁训!", fs=13, bold=True)
    ag_nodes = [
        (18, "用户提问 x", ["修除零 Bug", "(mask=0)"], C_GRAY_BG, C_GRAY_BD, 130),
        (170, "第 1 轮行动", ["跑一下单测", "bash(\"pytest\")", "(mask=1 要学!)"], C_BLUE_BG, C_BLUE_BD, 155),
        (348, "沙盒环境返回", ["ZeroDivisionError", "(外部吐的字!", "mask=0 禁训!)"], C_ORANGE_BG, C_ORANGE_BD, 162),
        (533, "第 2 轮修改", ["看懂报错加判零", "重跑全部通过", "(mask=1 要学!)"], C_BLUE_BG, C_BLUE_BD, 155),
        (710, "终局裁判", ["3/3 Passed!", "Reward=1.0"], C_GREEN_BG, C_GREEN_BD, 132),
    ]
    for i, (x, t, ls, bg, bd, w) in enumerate(ag_nodes):
        c.left_box(x, 56, w, 130, [t] + ls, fill=bg, stroke=bd, fs=11)
        if i < len(ag_nodes) - 1:
            c.arrow(x + w, 121, ag_nodes[i + 1][0], 121)
    c.save("s0-00-intro-rl-intuition-5.svg")

    # 0.6 s0-00-intro-rl-intuition-6.svg : Group Baseline Intuition (Critic-Free)
    c = SvgCanvas(820, 230, "GRPO Group Relative Baseline")
    c.text(410, 24, "GRPO 组内相对评估免去 Critic 模型：同组 4 条回答先算均分基线，再算谁比平均好多少", fs=13, bold=True)
    grp = [
        (30, "回答 1: 算错 (R=0)", "A1 = -0.50 (狠狠扣分!)", C_RED_BG, C_RED_BD),
        (225, "回答 2: 算对 (R=1)", "A2 = +0.50 (大力加分!)", C_GREEN_BG, C_GREEN_BD),
        (420, "回答 3: 算错 (R=0)", "A3 = -0.50 (狠狠扣分!)", C_RED_BG, C_RED_BD),
        (615, "回答 4: 算对 (R=1)", "A4 = +0.50 (大力加分!)", C_GREEN_BG, C_GREEN_BD),
    ]
    for x, t1, t2, bg, bd in grp:
        c.box(x, 48, 175, 68, [t1, t2], fill=bg, stroke=bd, fs=11.5)
    c.box(160, 150, 500, 56, ["组平均基线 mean(R) = (0+1+0+1)/4 = 0.50", "无需额外训练同尺寸 Critic 裁判模型，直接省掉一半以上显存!"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.save("s0-00-intro-rl-intuition-6.svg")

    # 0.7 s0-00-intro-rl-intuition-7.svg : End-to-End 6-Step RL Loop
    c = SvgCanvas(840, 310, "LLM RL End-to-End Loop")
    c.text(420, 26, "LLM RL 端到端闭环架构全景：上半圈为推理与沙盒调度 (Infra)，下半圈为优势与分布式更新", fs=13.5, bold=True)
    c.box(25, 48, 225, 86, ["1. 题库出题", "Prompt Pool", "抽一批题 x G 份"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(305, 48, 230, 86, ["2. Rollout 推理采样", "vLLM / SGLang 吐答案", "(最耗时: 占 70%~90%!)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(590, 48, 225, 86, ["3. Verifier / 沙盒判卷", "数学比对 / pytest 跑单测", "输出分数 R_i"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(590, 192, 225, 86, ["4. 算优势与纠偏", "算 A_i、IS 比率", "(算法主战场!)"], fill=C_YELLOW_BG, stroke=C_YELLOW_BD, fs=11.5)
    c.box(305, 192, 230, 86, ["5. Trainer 反向更新", "Megatron / FSDP 重算", "梯度裁剪 + AdamW 更新"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(25, 192, 225, 86, ["6. 权重同步热更新", "把新参数 theta_new 刷回", "vLLM / SGLang 引擎"], fill=C_PURPLE_BG, stroke=C_PURPLE_BD, fs=11.5)
    c.arrow(250, 91, 305, 91)
    c.arrow(535, 91, 590, 91)
    c.arrow(702, 134, 702, 192)
    c.arrow(590, 235, 535, 235)
    c.arrow(305, 235, 250, 235)
    c.arrow(137, 192, 137, 134, color=C_PURPLE_BD, dashed=True)
    c.save("s0-00-intro-rl-intuition-7.svg")

    # 1. s0-01-math-pg-1.svg : Forward KL vs Reverse KL
    c = SvgCanvas(820, 340, "Forward KL vs Reverse KL")
    for idx, (ox, title, curve_fn, col, note) in enumerate([
        (55, "Forward KL: D_KL(p || q)  [Mode-Covering]", lambda x: _gauss(x, 0, 1.95), C_BLUE_BD, "q(x) 覆盖双峰但波谷处产生幻觉质量"),
        (445, "Reverse KL: D_KL(q || p)  [Mode-Seeking]", lambda x: _gauss(x, -1.8, 0.58), C_GREEN_BD, "q(x) 锁定主峰，抑制双峰间低概率胡说"),
    ]):
        pw, ph = 320, 190
        c.text(ox + pw / 2, 28, title, fs=14, bold=True)
        # axes
        c.line(ox, 245, ox + pw, 245, "#374151", w=1.4)
        c.line(ox, 55, ox, 245, "#374151", w=1.4)
        xs = [-4 + 8 * i / 100 for i in range(101)]
        p_pts = [(ox + (x + 4) / 8 * pw, 245 - _bimodal(x) / 0.48 * ph) for x in xs]
        q_pts = [(ox + (x + 4) / 8 * pw, 245 - curve_fn(x) / 0.48 * ph) for x in xs]
        c.curve(p_pts, "#374151", w=2.2, dashed=True)
        c.curve(q_pts, col, w=2.8)
        c.line(ox + 20, 74, ox + 52, 74, "#374151", dashed=True, w=2)
        c.text(ox + 58, 78, "真实 p(x)", anchor="start", fs=11)
        c.line(ox + 150, 74, ox + 182, 74, col, w=2.6)
        c.text(ox + 188, 78, "拟合 q_theta(x)", anchor="start", fs=11, color=col)
        c.box(ox + 5, 265, pw - 10, 46, [note], fill=C_GRAY_BG, stroke=col, title_bold=False, fs=12)
    c.save("s0-01-math-pg-1.svg")

    # 2. s0-01-math-pg-2.svg : Rejection Sampling vs Importance Sampling
    c = SvgCanvas(820, 310, "Rejection Sampling vs Importance Sampling")
    c.text(410, 28, "Monte Carlo 分布纠偏两条路径：拒绝采样 (RS) vs 重要性采样 (IS)", fs=14, bold=True)
    # Top row: RS
    c.box(30, 58, 175, 68, ["目标 vs 行为分布", "采样自 pi_old(y|x)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12)
    c.box(255, 58, 195, 68, ["Rejection Sampling / RFT", "仅保留 Reward=1 优胜轨"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=12)
    c.box(500, 58, 285, 68, ["高方差/低样本效率：", "丢弃全部负例，难题接受率趋近 0"], fill=C_RED_BG, stroke=C_RED_BD, fs=12)
    c.arrow(205, 92, 255, 92)
    c.arrow(450, 92, 500, 92)
    # Bottom row: IS
    c.box(30, 178, 175, 76, ["全量样本保留", "正负例均留存进入批次"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12)
    c.box(255, 178, 195, 76, ["Importance Sampling", "乘以比率 rho = pi_new/pi_old"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    c.box(500, 178, 285, 76, ["序列级连乘方差爆炸 ->", "RL 采用逐 Token PPO Clip / GSPO 平滑"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.arrow(205, 216, 255, 216)
    c.arrow(450, 216, 500, 216)
    c.save("s0-01-math-pg-2.svg")

    # 2.5 s0-01-math-pg-3.svg : Policy Gradient Dial Steering
    c = SvgCanvas(820, 230, "Policy Gradient Knob Steering")
    c.text(410, 24, "策略梯度大白话：根据优势正负，把好轨迹权重概率往高推、坏轨迹概率往低拉", fs=13.5, bold=True)
    c.box(30, 56, 225, 128, ["正优势好答案 (A > 0)", "+grad log pi(y|x) * A", "=> 调高路径概率 (+0.45)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(295, 56, 230, 128, ["减去无偏基线 b(s)", "R - b(s) 严格不偏不倚", "=> 大幅削减更新方差!"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(565, 56, 225, 128, ["负优势坏答案 (A < 0)", "+grad log pi(y|x) * A < 0", "=> 压低犯错路径概率 (-0.45)"], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.arrow(295, 120, 255, 120)
    c.arrow(525, 120, 565, 120)
    c.save("s0-01-math-pg-3.svg")

    # 3. s0-01-math-pg-4.svg : Pure Critic vs Actor-Critic vs Critic-Free
    c = SvgCanvas(820, 300, "Pure Critic vs Actor-Critic vs Critic-Free")
    c.box(25, 42, 235, 215, [
        "1. 纯 Critic (Q-Learning)", "",
        "动作选取：argmax_a Q(s, a)",
        "离散词表 |V| > 150,000",
        "高维长程自回归下 Q 极大化不可解",
        "结论：LLM 生产中不可行 [X]"
    ], fill=C_RED_BG, stroke=C_RED_BD, fs=12)
    c.box(292, 42, 235, 215, [
        "2. Actor-Critic (PPO)", "",
        "Actor pi_theta 直接自回归采样",
        "Critic V_phi 输出 GAE 低方差基线",
        "代价：+16*Psi Critic 显存开销",
        "及早期冷启动偏置 [通用基石]"
    ], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    c.box(560, 42, 235, 215, [
        "3. Critic-Free (GRPO)", "",
        "移除 Critic，省去约 50% 显存",
        "同组 G 次采样组内均值做基线",
        "A_i = (R_i - mean) / std",
        "成为 RLVR 长推理主流 [V]"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.arrow(260, 150, 292, 150)
    c.arrow(527, 150, 560, 150)
    c.save("s0-01-math-pg-4.svg")

    # 4. s0-02-reward-exploration-1.svg : Five RL Scenario Reward Taxonomy
    c = SvgCanvas(820, 330, "Reward Design Taxonomy")
    c.box(24, 128, 170, 74, ["LLM & Agentic", "Reward 体系设计"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=13)
    items = [
        (260, 20, "1. 数学/代码 RLVR：确定性规则匹配、单测沙盒 + 门控格式惩罚", C_BLUE_BG, C_BLUE_BD),
        (260, 82, "2. 开放写作/对话：Scalar RM + Rubric 清单自评判 + KL 防黑客", C_GREEN_BG, C_GREEN_BD),
        (260, 144, "3. 过程监督 PRM：步骤级正确率打分（谨防按步拆刷分）", C_ORANGE_BG, C_ORANGE_BD),
        (260, 206, "4. 长思考约束：Length Penalty / DAPO 软过长塑形 + 语言一致性", C_PURPLE_BG, C_PURPLE_BD),
        (260, 268, "5. Agentic 多轮环境：终局态检验 + PBRS 势能过程奖 + 非法工具罚", C_TEAL_BG, C_TEAL_BD),
    ]
    for x, y, txt, bg, bd in items:
        c.left_box(x, y, 535, 48, [txt], fill=bg, stroke=bd, fs=12)
        c.arrow(194, 165, x, y + 24)
    c.save("s0-02-reward-exploration-1.svg")

    # 4.5 s0-02-reward-exploration-2.svg : PBRS Potential Stairs Intuition
    c = SvgCanvas(820, 220, "PBRS Potential Shaping Staircase")
    c.text(410, 24, "PBRS 势能阶梯地形图：每上一级给糖果，但沿途望远镜累加恒归零，绝不诱骗原地绕圈!", fs=13, bold=True)
    c.box(25, 58, 175, 110, ["初始沙盒 Phi=0.0", "单测全挂 (0/10)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(235, 58, 195, 110, ["中间阶梯 Phi=+0.4", "跑通编译并过 4 测", "即时 F = +0.4 糖果"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(465, 58, 165, 110, ["绕弯刷分回退?", "下降 -0.4 自动收回", "净赚 = 0.0 (防刷!)"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(665, 58, 130, 110, ["山顶 Phi=+1.0", "真通关 R_final=1.0"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(200, 113, 235, 113); c.arrow(430, 113, 465, 113); c.arrow(630, 113, 665, 113)
    c.save("s0-02-reward-exploration-2.svg")

    # 5. s0-02-reward-exploration-3.svg : Single-Turn RLVR vs Multi-Turn Agentic PBRS
    c = SvgCanvas(840, 230, "Single-Turn RLVR vs Agentic PBRS")
    c.text(420, 24, "单轮 RLVR (终局 0/1 奖) vs 多轮 Agentic RL (PBRS 势能过程引导 + 严格 loss_mask 隔离)", fs=13, bold=True)
    c.text(120, 78, "1. 单轮 RLVR:", anchor="end", fs=12, bold=True)
    c.box(140, 52, 150, 48, ["Prompt (mask=0)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(320, 52, 310, 48, ["整条思维链 CoT (mask=1)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(660, 52, 155, 48, ["仅 EOS 得 R in {0,1}"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(290, 76, 320, 76); c.arrow(630, 76, 660, 76)

    c.text(120, 158, "2. Agentic 多轮:", anchor="end", fs=12, bold=True)
    c.box(140, 130, 145, 54, ["Turn 1 (mask=1)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(310, 130, 155, 54, ["Obs 1 (mask=0)", "PBRS F1 = +0.25"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(490, 130, 145, 54, ["Turn 2 (mask=1)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(660, 130, 155, 54, ["终局单测 (mask=0)", "F2 + R_final"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(285, 157, 310, 157); c.arrow(465, 157, 490, 157); c.arrow(635, 157, 660, 157)
    c.save("s0-02-reward-exploration-3.svg")

    # 6. s0-02-reward-exploration-4.svg : Training vs Test-time Exploration pass@k
    c = SvgCanvas(780, 340, "Training vs Test-Time Exploration")
    c.text(390, 28, "训练期强化（锐化）vs 测试期扩展（Pass@k 采样预算）", fs=14, bold=True)
    ox, oy, pw, ph = 85, 275, 620, 215
    c.line(ox, oy, ox + pw, oy, "#374151", w=1.5)
    c.line(ox, oy - ph, ox, oy, "#374151", w=1.5)
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    xs_pos = [ox + i / (len(ks) - 1) * pw for i in range(len(ks))]
    for x, k in zip(xs_pos, ks):
        c.line(x, oy, x, oy + 5, "#374151", w=1)
        c.text(x, oy + 20, str(k), fs=11)
    c.text(ox + pw / 2, oy + 44, "测试期采样预算 k (pass@k)", fs=12, bold=True)
    c.text(35, oy - ph / 2, "Pass@k 准确率 (%)", fs=12, bold=True, rotate=-90)
    base_y = [18, 28, 39, 51, 63, 73, 81, 86, 89]
    sharpen_y = [55, 63, 69, 73, 76, 78, 79.5, 80.5, 81.2]
    prorl_y = [66, 74, 80, 85, 89, 92, 94, 95.5, 96.5]
    for vals, col, dash in [(base_y, "#4b5563", True), (sharpen_y, C_RED_BD, False), (prorl_y, C_BLUE_BD, False)]:
        pts = [(x, oy - v / 100 * ph) for x, v in zip(xs_pos, vals)]
        c.curve(pts, col, w=2.6, dashed=dash)
    c.box(435, 195, 260, 72, [
        "虚灰：Base (大 k 覆盖广但 k=1 低)",
        "红线：过度锐化 RLVR (k=1 高, 大 k 受限)",
        "蓝线：高熵探索 + ProRL (全尺度胜出)"
    ], fill=C_GRAY_BG, stroke="#9ca3af", title_bold=False, fs=11)
    c.save("s0-02-reward-exploration-4.svg")

    # 7. s1-01-dpo-opd-1.svg : DPO Z(x) Partition Cancellation Magic
    c = SvgCanvas(820, 215, "DPO Partition Function Z(x) Cancellation")
    c.text(410, 26, "DPO 核心魔术图解：同一题 x 下 y_w 与 y_l 成对作差，精确抵消算不出来的配分函数 Z(x)", fs=13, bold=True)
    c.box(25, 56, 225, 118, ["1. RLHF 优化目标", "max E[r(x,y)] - beta*KL", "闭式最优 pi* ~ pi_ref*exp(r/beta)/Z(x)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(295, 56, 225, 118, ["2. 反解隐式奖励", "r = beta*log(pi*/pi_ref) + beta*log Z(x)", "(Z(x) 需遍历全词表序列，算不出!)"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(565, 56, 230, 118, ["3. 成对作差消去 Z(x)", "r(x,y_w) - r(x,y_l)", "=> Z(x) 正负归零! 只剩两策略对数比"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(250, 115, 295, 115); c.arrow(520, 115, 565, 115)
    c.save("s1-01-dpo-opd-1.svg")

    # 8. s1-01-dpo-opd-2.svg : DPO Hacking & Fixes
    c = SvgCanvas(820, 320, "DPO Implicit Reward & Hacking")
    c.box(25, 115, 215, 90, ["DPO 隐式奖励定义", "r = beta log(pi_theta/pi_ref)", "驱动 Bradley-Terry 排序"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    hacking = [
        (295, 25, "1. 似然同步坍塌 (Likelihood Displacement)：y_w 与 y_l 概率双双暴跌", "-> 对策：NLL 正则项 + SimPO / IPO", C_RED_BG, C_RED_BD),
        (295, 122, "2. 长度偏置刷分 (Length Hacking)：盲目拉长废话迎合 BT 偏好", "-> 对策：SimPO 长度归一化 + SimKO / 长度惩罚", C_ORANGE_BG, C_ORANGE_BD),
        (295, 219, "3. 离线分布漂移 OOD：无法修正自身新犯的错误", "-> 对策：Iterative Online DPO + 在线蒸馏 OPD", C_PURPLE_BG, C_PURPLE_BD),
    ]
    for x, y, t1, t2, bg, bd in hacking:
        c.left_box(x, y, 495, 72, [t1, t2], fill=bg, stroke=bd, fs=12)
        c.arrow(240, 160, x, y + 36)
    c.save("s1-01-dpo-opd-2.svg")

    # 9. s1-01-dpo-opd-3.svg : SFT vs RL vs OPD
    c = SvgCanvas(820, 300, "SFT vs RL vs OPD")
    c.box(25, 35, 240, 225, [
        "1. 离线 SFT", "",
        "采样源：外部静态数据 (Off-Policy)",
        "反馈粒度：Token 级 CE",
        "瓶颈：Exposure Bias",
        "一旦跑偏立刻步步错 [被动背诵]"
    ], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12)
    c.box(290, 35, 240, 225, [
        "2. 传统 RL (GRPO / PPO)", "",
        "采样源：学生自己 (On-Policy)",
        "反馈粒度：极度稀疏的终局标量",
        "1000 Token 仅换 1 个 0/1 分数",
        "信噪比极低、样本开销极大"
    ], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=12)
    c.box(555, 35, 240, 225, [
        "3. 在线蒸馏 OPD (黄金交叉)", "",
        "采样源：学生自己 (On-Policy)",
        "反馈粒度：强教师逐 Token 密集指导",
        "精确给出每步 KL 错位方向",
        "零稀疏奖励悬崖 + 最高效率 [V]"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.save("s1-01-dpo-opd-3.svg")

    # 10. s1-01-dpo-opd-4.svg : OPD Forward & Backward Tensor Flow
    c = SvgCanvas(820, 240, "OPD Token-Level Tensor Flow")
    c.text(410, 24, "OPD 前向重打分与反向梯度流：教师只需一次免梯度 Prefill 即可产出逐 Token 密集优势", fs=13, bold=True)
    c.box(25, 82, 190, 96, ["1. 学生自采草稿", "Rollout 吐出 y_{1:T}", "(mask=1, Obs 为 0)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(275, 44, 215, 76, ["2a. 教师并行重打分", "teacher(x,y) [no_grad]", "拿出每步 log pi_T(y_t)"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(275, 142, 215, 76, ["2b. 学生带梯度重算", "student(x,y)", "拿出每步 log pi_theta(y_t)"], fill=C_TEAL_BG, stroke=C_TEAL_BD, fs=11.5)
    c.box(545, 82, 250, 96, ["3. 逐词逆 KL 策略梯度", "adv_t = (logp_T - logp_S).detach()", "仅沿有效 mask=1 词反向传播!"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(215, 118, 275, 82); c.arrow(215, 142, 275, 180)
    c.arrow(490, 82, 545, 118); c.arrow(490, 180, 545, 142)
    c.save("s1-01-dpo-opd-4.svg")

    # 11. s2-01-ppo-grpo-1.svg : PPO GAE vs GRPO Credit Assignment
    c = SvgCanvas(820, 220, "PPO GAE vs GRPO Credit Assignment")
    c.text(410, 24, "信用分配粒度对比：PPO (GAE) 逐 Token 差异化打分 vs GRPO 全句统一广播组优势", fs=13.5, bold=True)
    c.text(105, 80, "PPO (GAE):", anchor="end", fs=12, bold=True)
    for x, t1, t2, bg, bd in [
        (120, "设", "A1 = +0.10", C_GRAY_BG, C_GRAY_BD),
        (260, "x=3 (绕路)", "A2 = -0.20", C_BLUE_BG, C_BLUE_BD),
        (400, "Wait (转折!)", "A3 = +0.65", C_GREEN_BG, C_GREEN_BD),
        (540, "408", "A4 = +0.30", C_BLUE_BG, C_BLUE_BD),
    ]:
        c.box(x, 52, 128, 52, [t1, t2], fill=bg, stroke=bd, fs=11)
    c.text(682, 82, "Critic 精准奖赏 Wait!", anchor="start", fs=11, bold=True, color=C_GREEN_BD)

    c.text(105, 160, "GRPO:", anchor="end", fs=12, bold=True)
    for x, t1 in [(120, "设"), (260, "x=3 (绕路)"), (400, "Wait (转折)"), (540, "408")]:
        c.box(x, 132, 128, 52, [t1, "A = +0.80"], fill=C_TEAL_BG, stroke=C_TEAL_BD, fs=11)
    c.text(682, 162, "整句共享 (+靠批消噪)", anchor="start", fs=11, bold=True, color=C_TEAL_BD)
    c.save("s2-01-ppo-grpo-1.svg")

    # 12. s2-01-ppo-grpo-2.svg : PPO 4-quadrant min clipping
    c = SvgCanvas(820, 330, "PPO Clip 4-Quadrant Behavior")
    c.text(410, 26, "PPO 为什么取 min：四象限非对称放行与抑制机制 (epsilon = 0.2)", fs=14, bold=True)
    for ox, title, pos_adv in [(65, "正优势动作 A > 0 (好答案)", True), (445, "负优势动作 A < 0 (坏答案)", False)]:
        pw, ph = 310, 190
        c.text(ox + pw / 2, 54, title, fs=13, bold=True)
        c.line(ox, 165, ox + pw, 165, "#6b7280", w=1.2)
        c.line(ox, 70, ox, 260, "#374151", w=1.4)
        def px(r): return ox + (r - 0.4) / 1.2 * pw
        def py(v): return 165 - v * 58
        pts = []
        for i in range(121):
            r = 0.4 + 1.2 * i / 120
            val = min(r, 1.2) if pos_adv else min(-r, -max(0.8, min(1.2, r)))
            pts.append((px(r), py(val)))
        c.line(px(0.8), 75, px(0.8), 255, "#9ca3af", dashed=True, w=1.2)
        c.line(px(1.2), 75, px(1.2), 255, "#9ca3af", dashed=True, w=1.2)
        c.text(px(0.8), 270, "0.8", fs=11)
        c.text(px(1.2), 270, "1.2", fs=11)
        c.text(px(1.0), 270, "r=1.0", fs=11)
        c.curve(pts, C_BLUE_BD if pos_adv else C_RED_BD, w=2.8)
        msg = "r>1.2 上界锁死(梯度=0)；r<0.8 不锁死方便回捞" if pos_adv else "r<0.8 下界锁死(防猛踩)；r>1.2 不锁死继续罚"
        c.text(ox + pw / 2, 298, msg, fs=11.5, bold=True, color="#1f2937")
    c.save("s2-01-ppo-grpo-2.svg")

    # 12.5 s2-01-ppo-grpo-3.svg : KL Anchor vs Freedom
    c = SvgCanvas(820, 225, "KL Elastic Cord Trade-off")
    c.text(410, 24, "KL 惩罚的双刃剑：既能拉住模型不乱吐乱码，拉太紧却又锁死长推理进化空间", fs=13.5, bold=True)
    c.box(25, 56, 235, 128, ["早期对话 RLHF (beta=0.05)", "pi_ref 安全绳牢牢系紧", "防止钻 Reward Model 漏洞", "副作用：长链突破被拖回"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(295, 56, 230, 128, ["k3 低方差估计器", "k3 = r - log r - 1 >= 0", "恒非负且贴近真实散度", "(替代高方差 k1 负值抖动)"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(560, 56, 235, 128, ["DAPO / GSPO 去 KL (beta=0)", "撤掉 pi_ref 橡皮筋", "既省 2*Psi 参考显存", "又放开长思维链反思跃迁!"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(260, 120, 295, 120); c.arrow(525, 120, 560, 120)
    c.save("s2-01-ppo-grpo-3.svg")

    # 13. s2-01-ppo-grpo-4.svg : PPO vs GRPO Architecture
    c = SvgCanvas(820, 310, "PPO vs GRPO")
    c.left_box(25, 30, 370, 245, [
        "PPO (四角色重资产协同)", "",
        "• Actor (16*Psi) + Reference (2*Psi)",
        "• Reward Model (2*Psi) + Critic (16*Psi)",
        "• 总静态显存倍率：约 36*Psi ~ 38*Psi",
        "• 逐 Token GAE：低方差但 Critic 训练昂贵",
        "• 长 CoT 稀疏奖励下 Critic 价值估算易崩溃"
    ], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=12)
    c.left_box(425, 30, 370, 245, [
        "GRPO (Critic-Free 组内相对评估)", "",
        "• 彻底移除 Critic (-16*Psi) & 规则代替 RM (-2*Psi)",
        "• 同组采样 G=8~64 条完整回答计算组相对优势",
        "• 静态显存锐降至 18*Psi (去 KL 后仅 16*Psi)",
        "• 天然契合可验证数学/代码/沙盒任务",
        "• 算力重点从 Critic 反向释放给更大并发 Rollout"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.save("s2-01-ppo-grpo-4.svg")

    # 14. s2-02-grpo-variants-1.svg : 8 Post-GRPO Variants Map
    c = SvgCanvas(820, 320, "Post-GRPO Evolution Map")
    c.box(25, 120, 165, 80, ["GRPO 基线", "(暴露四大结构缺陷)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=13)
    axes = [
        (255, 18, "1. 消除长度与难度偏置：Dr.GRPO (去std/去单条长度)、DAPO (Token Mean)", C_BLUE_BG, C_BLUE_BD),
        (255, 96, "2. 放开探索与保高熵梯度：DAPO (Clip-Higher)、CISPO (权重裁剪不断梯度)", C_ORANGE_BG, C_ORANGE_BD),
        (255, 174, "3. 粒度匹配与平滑信任域：GSPO (序列级比率)、SAPO (软门控)、DPPO/AReaL", C_GREEN_BG, C_GREEN_BD),
        (255, 252, "4. 多样性与 pass@k 优化：MaxRL (高阶似然)、SimKO (平滑非对称重分配)", C_PURPLE_BG, C_PURPLE_BD),
    ]
    for x, y, txt, bg, bd in axes:
        c.left_box(x, y, 540, 56, [txt], fill=bg, stroke=bd, fs=12)
        c.arrow(190, 160, x, y + 28)
    c.save("s2-02-grpo-variants-1.svg")

    # 15. s2-02-grpo-variants-2.svg : GRPO vs CISPO vs SAPO Gradient Weight Curves
    c = SvgCanvas(780, 340, "GRPO vs CISPO vs SAPO Gradient Multipliers")
    c.text(390, 26, "GRPO 硬悬崖归零 vs CISPO 封顶不断梯 vs SAPO 软门控平滑衰减 (A > 0 有效梯度乘数)", fs=13.5, bold=True)
    ox, oy, pw, ph = 85, 280, 630, 215
    c.line(ox, oy, ox + pw, oy, "#374151", w=1.5)
    c.line(ox, oy - ph, ox, oy, "#374151", w=1.5)
    def gpx(r): return ox + (r - 0.55) / 1.30 * pw
    def gpy(w): return oy - w / 1.48 * ph
    for rv in [0.8, 1.0, 1.2, 1.28, 1.5, 1.8]:
        c.line(gpx(rv), oy - ph, gpx(rv), oy, "#e5e7eb", dashed=True, w=1)
        c.text(gpx(rv), oy + 18, f"{rv:g}", fs=11)
    for wv in [0.5, 1.0, 1.28]:
        c.line(ox, gpy(wv), ox + pw, gpy(wv), "#e5e7eb", dashed=True, w=1)
        c.text(ox - 10, gpy(wv) + 4, f"{wv:g}", anchor="end", fs=11)
    c.text(ox + pw / 2, oy + 42, "概率比率 r_t = pi_theta / pi_old", fs=12, bold=True)
    c.text(30, oy - ph / 2, "有效梯度乘数 w(r_t)", fs=12, bold=True, rotate=-90)

    grpo_pts = [(gpx(r), gpy(w)) for r, w in [(0.55,0),(0.799,0),(0.8,0.8),(1.2,1.2),(1.201,0),(1.85,0)]]
    cispo_pts = [(gpx(r), gpy(w)) for r, w in [(0.55,0.8),(0.8,0.8),(1.28,1.28),(1.85,1.28)]]
    sapo_pts = []
    for i in range(131):
        r = 0.55 + 1.30 * i / 130
        sig = 1.0 / (1.0 + math.exp(-4.0 * (r - 1.0)))
        sapo_pts.append((gpx(r), gpy(r * 4.0 * sig * (1.0 - sig))))
    c.curve(grpo_pts, C_RED_BD, w=2.5, dashed=True)
    c.curve(cispo_pts, C_BLUE_BD, w=2.8)
    c.curve(sapo_pts, C_GREEN_BD, w=2.8)
    c.left_box(430, 56, 275, 78, [
        "图例：越界梯度命运对照",
        "红虚线: GRPO [0.8,1.2] 硬截断归零",
        "蓝实线: CISPO Stop-Grad 封顶 1.28",
        "绿实线: SAPO 软门控平滑衰减"
    ], fill="#ffffff", stroke="#cbd5e1", fs=11)
    c.save("s2-02-grpo-variants-2.svg")

    # 15.5 s2-02-grpo-variants-3.svg : DPPO & MaxRL/SimKO Intuition
    c = SvgCanvas(820, 235, "DPPO Binary-KL vs PPO Ratio Blindspot")
    c.text(410, 24, "DPPO 揭穿 PPO 比率盲区：稀词翻 100 倍其实零威胁，高概率大跌 19% 反倒溜过 Clip!", fs=13, bold=True)
    c.box(25, 54, 370, 145, [
        "反例 1：冷门词 1e-5 -> 1e-3 (倍率 r=100.0x!)",
        "PPO [0.8, 1.2] 惊慌失措直接一刀拦死!",
        "而 DPPO Binary-KL = 0.00094 (< 阈值 0.015)",
        "=> 真实分布只差千分之一，理应放行探索!"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(425, 54, 370, 145, [
        "反例 2：核心主词 0.99 -> 0.80 (倍率 r=0.808x)",
        "恰好落在 PPO [0.8, 1.2] 内悄然溜过!",
        "而 DPPO Binary-KL = 0.181 (> 阈值 0.015)",
        "=> 分布塌陷 19%，DPPO 精准拦截防崩盘!"
    ], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.save("s2-02-grpo-variants-3.svg")

    # 16. s2-02-grpo-variants-4.svg : Trust Region Evolution
    c = SvgCanvas(820, 290, "Trust Region Evolution")
    stages = [
        (20, "TRPO (2015)", ["二阶 Hessian + 共轭梯度", "严密 KL<=delta 保证", "算力O(N^2)大模型不可用"], C_GRAY_BG, C_GRAY_BD),
        (220, "PPO-Clip (2017)", ["一阶近似 Clip r_t", "工程极简、免二阶导", "痛点：比率不能控真实 KL"], C_BLUE_BG, C_BLUE_BD),
        (420, "DPPO (2025)", ["直控高效散度 TV/Bin-KL", "精准防低概率分布爆冲", "摆脱间接比率陷阱"], C_GREEN_BG, C_GREEN_BD),
        (620, "AReaL (2025)", ["Decoupled PPO 锚点解耦", "pi_prox 与 pi_behav 分离", "全异步 Staleness 稳定化"], C_ORANGE_BG, C_ORANGE_BD),
    ]
    for i, (x, title, lines, bg, bd) in enumerate(stages):
        c.box(x, 55, 178, 175, [title, ""] + lines, fill=bg, stroke=bd, fs=11.5)
        if i < len(stages) - 1:
            c.arrow(x + 178, 142, stages[i + 1][0], 142)
    c.save("s2-02-grpo-variants-4.svg")

    # 12. s3-01-moe-mismatch-1.svg : MoE Mismatch & 5 Mitigations
    c = SvgCanvas(840, 330, "MoE Train-Inference Mismatch")
    c.box(25, 24, 290, 60, ["同一隐藏状态 h_{t,l} 微小数值扰动", "(FP8/BF16、变长 Batch、内核差异)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12)
    c.box(25, 120, 138, 66, ["推理侧 Router", "Top-8: {E1, E3...}"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(177, 120, 138, 66, ["训练侧 Router", "Top-8: {E1, E17...}"], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.box(25, 224, 290, 74, ["60+ 层残差流级联分叉!", "pi_train / pi_infer 异常飙升或骤降", "引发极端梯度的雪崩坍塌"], fill=C_RED_BG, stroke=C_RED_BD, fs=12)
    c.arrow(100, 84, 94, 120)
    c.arrow(240, 84, 246, 120)
    c.arrow(94, 186, 120, 224)
    c.arrow(246, 186, 220, 224)

    defs = [
        (375, 26, "1. R3 / Keep Routing：推理记路由掩码，训练前向强行回放相同专家", C_BLUE_BG, C_BLUE_BD),
        (375, 102, "2. IcePop / TIS / MIS：双向区间 [alpha, beta] 直接归零异常飘移梯度", C_GREEN_BG, C_GREEN_BD),
        (375, 178, "3. GSPO + Keep Sampling Mask：序列几何平滑 + 对齐 Top-p 支撑集", C_PURPLE_BG, C_PURPLE_BD),
        (375, 254, "4. 系统侧锁死：FP32 Router Gate + Batch-Invariant 确定性核", C_TEAL_BG, C_TEAL_BD),
    ]
    for x, y, txt, bg, bd in defs:
        c.left_box(x, y, 440, 56, [txt], fill=bg, stroke=bd, fs=12)
        c.arrow(315, 155, x, y + 28, dashed=True, color=bd)
    c.save("s3-01-moe-mismatch-1.svg")

    # 12.5 s3-01-moe-mismatch-2.svg : R3 vs IcePop vs Sampling Mask Defense
    c = SvgCanvas(820, 225, "R3 IcePop SamplingMask Defense")
    c.text(410, 24, "训推不一致三大立体防线：R3 锁专家回放 + IcePop 双边静音 + Keep Sampling Mask 对齐词表", fs=13, bold=True)
    c.box(25, 56, 235, 130, ["1. R3 (Keep Routing)", "推理记下路由编号掩码", "训练直接回放同批专家", "60 层 L2 漂移降 1609 倍!"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(295, 56, 230, 130, ["2. IcePop / TIS / MIS", "监控比率 rho = train/infer", "越出安全带 [alpha, beta]", "直接整项梯度清零防爆!"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(560, 56, 235, 130, ["3. Keep Sampling Mask", "训练端复用推理 Top-p/k 池", "禁止未采样冷门词分走概率", "保证完整支撑集等价"], fill=C_PURPLE_BG, stroke=C_PURPLE_BD, fs=11.5)
    c.arrow(260, 121, 295, 121); c.arrow(525, 121, 560, 121)
    c.save("s3-01-moe-mismatch-2.svg")

    # 13. s3-01-moe-mismatch-3.svg : DeepSeek R1 -> V3.2 -> V4
    c = SvgCanvas(840, 320, "DeepSeek RL Evolution")
    cols = [
        (20, "DeepSeek-R1 (2025.01)", [
            "671B MoE + 纯 RLVR 起步",
            "标准 GRPO + k_3 KL + 规则奖",
            "冷启动 SFT -> 推理 RL -> 蒸馏",
            "痛点：长周期 MoE 稳态不足"
        ], C_BLUE_BG, C_BLUE_BD),
        (295, "DeepSeek-V3.2 (2025.12)", [
            "DSA 稀疏 + RL >10% 预训算力",
            "1) Unbiased KL Estimate",
            "2) Off-Policy Seq Masking",
            "3) Keep Routing & Sampling Mask",
            "1800+ 合成 Agent 环境蒸馏"
        ], C_ORANGE_BG, C_ORANGE_BD),
        (570, "DeepSeek-V4 (2026)", [
            "Flash 284B / Pro 1.6T, 1M 上下文",
            "Rubric-Guided Self-Judging RL",
            "统一对话/推理 (low/high/max)",
            "Multi-Teacher OPD 多师汇聚"
        ], C_GREEN_BG, C_GREEN_BD),
    ]
    for i, (x, t, ls, bg, bd) in enumerate(cols):
        c.left_box(x, 38, 245, 240, [t, ""] + ls, fill=bg, stroke=bd, fs=12)
        if i < 2:
            c.arrow(x + 245, 158, cols[i + 1][0], 158)
    c.save("s3-01-moe-mismatch-3.svg")

    # 14. s3-02-reasoning-scaling-1.svg : 4-Stage Reasoning Funnel
    c = SvgCanvas(840, 280, "Four-Stage Reasoning Emergence")
    funs = [
        (20, "1. Pretraining", ["海量知识与代码符号", "注入潜在组合先验", "大 k 下具备潜在命中"], C_GRAY_BG, C_GRAY_BD),
        (230, "2. Mid-Training", ["密集 CoT / 数学退火", "铺设长链注意力骨干", "拔高底座能力天花板"], C_BLUE_BG, C_BLUE_BD),
        (440, "3. Cold-Start SFT", ["注入 <think> 与工具流", "统一结构与语言一致性", "跨过 RL 稀疏死亡谷"], C_ORANGE_BG, C_ORANGE_BD),
        (650, "4. RLVR / Agentic", ["真环境千万次试错反馈", "激发自我回溯/验算搜索", "拓展复杂组合边界"], C_GREEN_BG, C_GREEN_BD),
    ]
    for i, (x, t, ls, bg, bd) in enumerate(funs):
        c.box(x, 52, 175, 175, [t, ""] + ls, fill=bg, stroke=bd, fs=11.5)
        if i < 3:
            c.arrow(x + 175, 140, funs[i + 1][0], 140)
    c.save("s3-02-reasoning-scaling-1.svg")

    # 14.5 s3-02-reasoning-scaling-2.svg : Compositional Expansion
    c = SvgCanvas(820, 230, "Compositional Reasoning Expansion")
    c.text(410, 24, "RL 究竟如何打通能力新边界？单步原子从 0.10 提至 0.75，五步串联命中率暴涨 23,730 倍!", fs=13, bold=True)
    c.box(25, 58, 360, 130, [
        "Base 基座：单步技能会但生疏 (p = 0.10)",
        "5 步串联一次全对概率：",
        "p^5 = 0.001000% (10万次仅中 1 次!)",
        "=> 哪怕采样 pass@256 也只有 0.256%!"
    ], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.box(435, 58, 360, 130, [
        "ProRL 训透后：单步巩固 (p = 0.75)",
        "5 步串联一次全对概率：",
        "p^5 = 23.730% (能力跃升 23,730x!)",
        "=> 测试期仅需 pass@16 即冲上 98.69%!"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(385, 123, 435, 123)
    c.save("s3-02-reasoning-scaling-2.svg")

    # 15. s3-02-reasoning-scaling-3.svg : ProRL Reset Curve
    c = SvgCanvas(780, 340, "ProRL Reference Reset Scaling")
    c.text(390, 26, "传统固定锚点 RL 早衰饱和 vs ProRL 周期性重置 Reference Policy 持续突破", fs=14, bold=True)
    ox, oy, pw, ph = 80, 275, 640, 215
    c.line(ox, oy, ox + pw, oy, "#374151", w=1.5)
    c.line(ox, oy - ph, ox, oy, "#374151", w=1.5)
    c.text(ox + pw / 2, oy + 40, "RL 训练步数 (Steps: 0 -> 3000)", fs=12, bold=True)
    c.text(30, oy - ph / 2, "能力上限 (%)", fs=12, bold=True, rotate=-90)
    # Vanilla curve
    van_pts = []
    for i in range(61):
        s = i * 50
        v = 25 + 34 * (1 - math.exp(-s / 380))
        van_pts.append((ox + s / 3000 * pw, oy - (v - 20) / 65 * ph))
    c.curve(van_pts, C_RED_BD, w=2.4, dashed=True)
    # ProRL curve
    prorl_raw = [(0,25),(250,43),(500,53),(800,57),(801,57.5),(1100,64),(1500,67.5),(1501,68),(1850,73),(2200,75.5),(2201,75.8),(2600,79),(3000,81.5)]
    prorl_pts = [(ox + s / 3000 * pw, oy - (v - 20) / 65 * ph) for s, v in prorl_raw]
    c.curve(prorl_pts, C_BLUE_BD, w=2.8)
    for step, lbl in [(800, "Reset #1"), (1500, "Reset #2"), (2200, "Reset #3")]:
        rx = ox + step / 3000 * pw
        c.line(rx, oy - ph, rx, oy, C_ORANGE_BD, dashed=True, w=1.6)
        c.text(rx + 4, oy - ph + 16, lbl, anchor="start", fs=11, bold=True, color=C_ORANGE_BD)
    c.box(445, 195, 260, 58, ["蓝实线：ProRL 滑动参考+优化器重置", "红虚线：固定 pi_ref 橡皮筋拉力锁死"], fill=C_GRAY_BG, stroke="#9ca3af", title_bold=False, fs=11)
    c.save("s3-02-reasoning-scaling-3.svg")

    # 16. s4-01-memory-precision-1.svg : Stacked VRAM Bar Chart
    c = SvgCanvas(820, 350, "GRPO vs PPO VRAM Breakdown")
    c.text(410, 26, "PPO 与四类 GRPO 配置静态模型显存倍率对比 (x Psi Bytes, 含权重与优化器状态)", fs=13.5, bold=True)
    ox, oy, pw, ph = 80, 290, 680, 225
    c.line(ox, oy, ox + pw, oy, "#374151", w=1.5)
    c.line(ox, oy - ph, ox, oy, "#374151", w=1.5)
    for g in [10, 20, 30]:
        gy = oy - g / 38 * ph
        c.line(ox, gy, ox + pw, gy, "#e5e7eb", dashed=True, w=1)
        c.text(ox - 10, gy + 4, f"{g}x", anchor="end", fs=11)
    bars = [
        ("PPO 全量", [(2, "#2563eb"), (14, "#93c5fd"), (16, "#a855f7"), (4, "#f97316"), (2, "#22c55e")]),
        ("GRPO 朴素", [(2, "#2563eb"), (14, "#93c5fd"), (0, "#a855f7"), (2, "#f97316"), (2, "#22c55e")]),
        ("GRPO 共享", [(2, "#2563eb"), (14, "#93c5fd"), (0, "#a855f7"), (2, "#f97316"), (0, "#22c55e")]),
        ("GRPO 去KL", [(2, "#2563eb"), (14, "#93c5fd"), (0, "#a855f7"), (0, "#f97316"), (0, "#22c55e")]),
        ("全 CPU Offload", [(2, "#2563eb"), (0, "#93c5fd"), (0, "#a855f7"), (0, "#f97316"), (0, "#22c55e")]),
    ]
    bw = 70
    for idx, (lbl, segs) in enumerate(bars):
        bx = ox + 45 + idx * 128
        cur_y = oy
        tot = 0
        for val, col in segs:
            if val <= 0:
                continue
            sh = val / 38 * ph
            c.elems.append(f'<rect x="{bx}" y="{cur_y - sh:.1f}" width="{bw}" height="{sh:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')
            cur_y -= sh
            tot += val
        c.text(bx + bw / 2, cur_y - 6, f"{tot}x", fs=12, bold=True)
        c.text(bx + bw / 2, oy + 20, lbl, fs=11.5, bold=True)
    c.left_box(495, 58, 255, 118, [
        "图例：静态显存组成",
        "深蓝: Actor BF16 权重 (2x)",
        "浅蓝: Grad+Master+Adam (14x)",
        "紫: Critic(16x)  橙: Ref/RM  绿: 独立Rollout"
    ], fill="#ffffff", stroke="#cbd5e1", fs=11)
    c.save("s4-01-memory-precision-1.svg")

    # 17. s4-01-memory-precision-2.svg : Colocated Sleep/Wake & CPU Offload Timeline
    c = SvgCanvas(820, 265, "Colocated Sleep-Wake & CPU Offload")
    c.text(410, 26, "Colocated 共享指针与 CPU Offload 协同压榨单卡 80GB HBM 的分时显存调度流水", fs=13.5, bold=True)
    c.box(25, 52, 225, 118, ["阶段 1：Rollout 采样期", "SGLang/vLLM 权重", "+ 并发 62 GB 长尾 KV 池", "(Actor 状态全睡在 CPU DRAM)"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(295, 52, 230, 118, ["切相：Sleep / Wake", "CUDA IPC 指针零拷贝共享", "释放 KV 池 sleep(2)", "DMA 异步换入活跃层"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(570, 52, 225, 118, ["阶段 2：Actor 训练期", "仅常驻 BF16 权重 (18 GB)", "+ 长序列激活与 Chunked Loss", "(14*Psi 优化器流式更新)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(250, 111, 295, 111); c.arrow(525, 111, 570, 111)
    c.box(45, 192, 730, 50, ["对比：关闭共享与 Offload 时 72B/8GPU 静态基线达 180 GB/卡 (爆 80GB)；全 Offload 降至 18 GB/卡 (省 90%!)"], fill=C_RED_BG, stroke=C_RED_BD, title_bold=False, fs=11.5)
    c.save("s4-01-memory-precision-2.svg")

    # 18. s4-01-memory-precision-3.svg : INT8 vs FP8 Bit Layouts
    c = SvgCanvas(820, 290, "INT8 vs FP8 Format")
    rows = [
        (36, "INT8（均匀定点）", [("S(1)", 45, C_RED_BG), ("整数幅值 7-bit [-127, 127]", 285, C_GRAY_BG)], "线性网格对通道离群值敏感；W8A8 常依赖离线校准"),
        (118, "FP8 E4M3（前向/推理主流）", [("S", 45, C_RED_BG), ("Exp (4-bit)", 170, C_BLUE_BG), ("Mant (3-bit)", 115, C_GREEN_BG)], "动态范围大，完美支持 RL 权重热更后的纯在线分块缩放"),
        (200, "FP8 E5M2（反向梯度专用）", [("S", 45, C_RED_BG), ("Exp (5-bit)", 205, C_BLUE_BG), ("M(2)", 80, C_GREEN_BG)], "指数同 FP16（最大 +/-57344），防训练梯度下溢/爆炸"),
    ]
    for y, title, segs, note in rows:
        c.text(30, y, title, anchor="start", fs=13, bold=True)
        cx = 30
        for lbl, w, bg in segs:
            c.elems.append(f'<rect x="{cx}" y="{y+10}" width="{w}" height="38" fill="{bg}" stroke="#4b5563" stroke-width="1.3"/>')
            c.text(cx + w / 2, y + 34, lbl, fs=11.5, bold=True)
            cx += w
        c.left_box(380, y + 6, 415, 46, [note], fill="#f8fafc", stroke="#cbd5e1", fs=11.5)
    c.save("s4-01-memory-precision-3.svg")

    # 18. s4-02-serving-kv-comm-1.svg : PD Disaggregation & KV Transfer
    c = SvgCanvas(820, 260, "PD Disaggregation KV Transfer")
    c.box(25, 50, 210, 95, ["Prefill 节点池", "高算力 Compute-Bound", "TP/DP + Chunked Prefill"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    c.box(295, 50, 230, 95, ["KV Cache 分布式传输", "GPUDirect RDMA / NIXL", "MLA 压缩 + 逐层流水重叠"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=12)
    c.box(585, 50, 210, 95, ["Decode 节点池", "高带宽大并发 KV 驻留", "Attention DP + Wide-EP"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.arrow(235, 98, 295, 98)
    c.arrow(525, 98, 585, 98)
    c.box(95, 175, 630, 56, ["注：结合 HiCache/Mooncake 多级 DRAM/NVMe 缓存及粘性路由，可消除 90%+ 多轮 Agent 重算"], fill=C_YELLOW_BG, stroke=C_YELLOW_BD, title_bold=False, fs=12)
    c.save("s4-02-serving-kv-comm-1.svg")

    # 19. s4-02-serving-kv-comm-2.svg : PagedAttention vs RadixAttention
    c = SvgCanvas(820, 290, "vLLM Paged vs SGLang Radix")
    c.text(200, 28, "vLLM (PagedAttention 块哈希页表)", fs=13.5, bold=True)
    c.box(100, 48, 200, 48, ["Prompt X (共享物理块 0..7)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(30, 145, 155, 60, ["Req 1 页表", "Blocks [0..7, 12]"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(215, 145, 155, 60, ["Req 2 页表", "Blocks [0..7, 19]"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.arrow(155, 96, 108, 145)
    c.arrow(245, 96, 292, 145)
    c.text(200, 240, "固定大小 Block Hash APC，适合标准批共享", fs=11.5, color="#4b5563")

    c.line(410, 20, 410, 270, "#e5e7eb", dashed=True, w=1.5)
    c.text(620, 28, "SGLang (RadixAttention 动态前缀树)", fs=13.5, bold=True)
    c.box(500, 48, 240, 46, ["树根：System + Prompt X"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(440, 132, 165, 50, ["Turn 1 + Tool A", "(子树枝共享 KV)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11)
    c.box(635, 132, 165, 50, ["Turn 1 + Tool B", "(子树枝共享 KV)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11)
    c.box(440, 215, 165, 48, ["Turn 2 续枝 / LRU 逐出"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11)
    c.arrow(560, 94, 522, 132)
    c.arrow(680, 94, 718, 132)
    c.arrow(522, 182, 522, 215)
    c.save("s4-02-serving-kv-comm-2.svg")

    # 20. s5-01-dist-backprop-moe-lc-1.svg : 5D Parallel Backprop
    c = SvgCanvas(840, 320, "5D Parallel Backprop in RL")
    top = [
        (20, "1. Sequence Packing", ["变长无填充拼接", "传入 loss_mask m_t"], C_GRAY_BG, C_GRAY_BD),
        (225, "2. 5D 前向重算", ["TP+CP+EP+PP", "激活检查点省显存"], C_BLUE_BG, C_BLUE_BD),
        (430, "3. Chunked FP32 CE", ["分块投影算 logp", "防 BTxV 爆显存"], C_ORANGE_BG, C_ORANGE_BD),
        (635, "4. 5D 梯度归约", ["CP 传 dK,dV / EP 反向", "末步 ReduceScatter"], C_GREEN_BG, C_GREEN_BD),
    ]
    for i, (x, t, ls, bg, bd) in enumerate(top):
        c.box(x, 24, 180, 82, [t] + ls, fill=bg, stroke=bd, fs=11.5)
        if i < 3:
            c.arrow(x + 180, 65, top[i + 1][0], 65)
    c.left_box(20, 135, 795, 155, [
        "各分布式维度反向职责与全局同步要点：",
        "• TP + SP：AllGather 恢复激活与反向线性层激活梯度 ReduceScatter / AllReduce",
        "• CP (Ring / Ulysses)：异步环传 dK, dV 切片或两次 All-to-All 转置 Head 梯度",
        "• EP (MoE)：反向 Combine (对应前向 Dispatch) -> 专家反向 -> 反向 Dispatch",
        "• DP / FSDP + 梯度累加：前 k-1 微步保持 no_sync 本地累加，末步统一触发全局有效 Token 归一化平均"
    ], fill=C_PURPLE_BG, stroke=C_PURPLE_BD, fs=12)
    c.save("s5-01-dist-backprop-moe-lc-1.svg")

    # 20.5 s5-01-dist-backprop-moe-lc-2.svg : Multi-All-Reduce AdamW Trap
    c = SvgCanvas(820, 225, "Multi-All-Reduce Loss AdamW Failure")
    c.text(410, 24, "多 All-Reduce 几次 Loss 如何踩平 clip_grad_norm_ 并让 AdamW 在 epsilon 陷阱里失效", fs=13, bold=True)
    c.box(25, 54, 240, 134, ["1. 正常仅 1 次梯度 AVG", "||g1||=0.30, ||g2||=0.90", "稳居 clip=1.0 之下", "保留 3:1 精确步幅信号"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(290, 54, 240, 134, ["2. 误加 SUM (W=64x)", "||g1||=19.2, ||g2||=57.6", "双双撞死 clip=1.0 裁剪墙", "曲率踩平 1:1 + 易 NaN!"], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.box(555, 54, 240, 134, ["3. 误加可微 AVG (1/64x)", "微小梯度 1e-6 -> 1.56e-8", "跌进 Adam eps=1e-8 墙", "步长塌至 61%, WD 压向 0"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.save("s5-01-dist-backprop-moe-lc-2.svg")

    # 20.7 s5-01-dist-backprop-moe-lc-3.svg : EP=8 Straggler Barrier
    c = SvgCanvas(820, 230, "MoE EP=8 Load Imbalance Straggler")
    c.text(410, 24, "MoE 专家并行 (EP=8) 在 Zipf 热点偏态路由下的同步木桶等待对比", fs=13.5, bold=True)
    c.text(30, 62, "1. 均匀路由 (均载 512 toks)：同步浪费仅 3.4%", anchor="start", fs=12, bold=True)
    c.elems.append('<rect x="30" y="74" width="210" height="32" fill="#bbf7d0" stroke="#16a34a" stroke-width="1.4"/>')
    c.text(135, 95, "Rank0..7 ~ 480-530 toks", fs=11.5)
    c.text(30, 140, "2. Zipf 偏态热点路由 (Rank0=1905 vs Rank7=119 tokens)：全局损失 73.1% GPU 算力!", anchor="start", fs=12, bold=True, color=C_RED_BD)
    c.elems.append('<rect x="30" y="152" width="760" height="30" fill="#fecaca" stroke="#dc2626" stroke-width="1.4"/>')
    c.text(410, 172, "热点 Rank 0 独自狂算 1,905 tokens (3.72x 负载)", fs=11.5, bold=True)
    c.elems.append('<rect x="30" y="188" width="60" height="28" fill="#bfdbfe" stroke="#2563eb" stroke-width="1.4"/>')
    c.elems.append('<rect x="90" y="188" width="700" height="28" fill="#fef2f2" stroke="#dc2626" stroke-dasharray="4 3" stroke-width="1.2"/>')
    c.text(435, 207, "其余 Rank 7 张卡算完就原地熄火干等 All-to-All Combine 同步门! (空转 73.1%)", fs=11.5, color=C_RED_BD)
    c.save("s5-01-dist-backprop-moe-lc-3.svg")

    # 21. s5-01-dist-backprop-moe-lc-4.svg : FSDP + CP Overlap Timeline
    c = SvgCanvas(820, 270, "FSDP + CP Compute-Communication Overlap")
    c.text(410, 26, "Long-Context 下 FSDP 分层预取/归约与 Ring CP 多流并发计算通信重叠", fs=13.5, bold=True)
    for ry, lbl in [(82, "Compute 流"), (148, "FSDP 通信流"), (214, "CP 通信流")]:
        c.text(115, ry + 5, lbl, anchor="end", fs=12, bold=True)
    blocks = [
        (135, 60, 150, 44, ["Layer L Fwd"], C_BLUE_BG, C_BLUE_BD),
        (298, 60, 150, 44, ["Layer L+1 Fwd"], C_BLUE_BG, C_BLUE_BD),
        (478, 60, 150, 44, ["Layer L+1 Bwd"], C_BLUE_BG, C_BLUE_BD),
        (642, 60, 150, 44, ["Layer L Bwd"], C_BLUE_BG, C_BLUE_BD),
        (135, 126, 145, 44, ["AG(Layer L+1)"], C_ORANGE_BG, C_ORANGE_BD),
        (298, 126, 145, 44, ["AG(Layer L+2)"], C_ORANGE_BG, C_ORANGE_BD),
        (478, 126, 145, 44, ["AG(L) + RS(L+1)"], C_ORANGE_BG, C_ORANGE_BD),
        (642, 126, 145, 44, ["RS(Layer L)"], C_ORANGE_BG, C_ORANGE_BD),
        (135, 192, 140, 44, ["Ring P2P K,V"], C_GREEN_BG, C_GREEN_BD),
        (298, 192, 140, 44, ["Ring P2P K,V"], C_GREEN_BG, C_GREEN_BD),
        (478, 192, 140, 44, ["P2P dK, dV"], C_GREEN_BG, C_GREEN_BD),
        (642, 192, 140, 44, ["P2P dK, dV"], C_GREEN_BG, C_GREEN_BD),
    ]
    for x, y, w, h, ls, bg, bd in blocks:
        c.box(x, y, w, h, ls, fill=bg, stroke=bd, fs=11.5, title_bold=False)
    c.save("s5-01-dist-backprop-moe-lc-4.svg")

    # 21.5 s5-02-determinism-invariance-1.svg : FP Non-Associativity & atomicAdd
    c = SvgCanvas(820, 225, "FP Non-Associativity & atomicAdd Jitter")
    c.text(410, 24, "有限精度浮点加括号敏感性与 atomicAdd 硬件抢门乱序导致同输入也飘移", fs=13, bold=True)
    c.box(25, 56, 235, 130, ["加法树 A (不拆块顺序)", "(1000 + 0.4) + 0.4", "零头 0.4 均被四舍五入吞掉", "=> 终点输出 = 1000"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(290, 56, 235, 130, ["加法树 B (Split 拆块凑零)", "1000 + (0.4 + 0.4)", "两个零头先抱团进位 +0.8", "=> 终点输出 = 1001"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(555, 56, 240, 130, ["误用 atomicAdd (无序)", "Warp 到达显存控制器次序", "硬件随机洗牌，固定 B=1 跑", "20次竟吐 11 种不同数字!"], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.save("s5-02-determinism-invariance-1.svg")

    # 22. s5-02-determinism-invariance-2.svg : Batch Invariance
    c = SvgCanvas(820, 290, "Batch Invariance Mechanism")
    c.text(200, 26, "非批不变核 (随并发 B 改变加法树)", fs=13.5, bold=True, color=C_RED_BD)
    c.box(25, 48, 165, 58, ["推理步 B=13", "Split-KV 切 4 块"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(210, 48, 165, 58, ["重算步 B=64", "Split-KV 切 1 块"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(25, 150, 350, 100, [
        "(s1+s2)+(s3+s4) != ((s1+s2)+s3)+s4",
        "微小尾数漂移 (~1e-4) 触发",
        "Argmax 跳词 & MoE 路由翻转!",
        "注：atomicAdd 因硬件乱序只会更糟!"
    ], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.arrow(107, 106, 150, 150)
    c.arrow(292, 106, 250, 150)

    c.line(410, 20, 410, 265, "#e5e7eb", dashed=True, w=1.5)
    c.text(615, 26, "Batch-Invariant 批不变内核", fs=13.5, bold=True, color=C_GREEN_BD)
    c.box(445, 48, 340, 74, [
        "无论并发 B=1, 13 还是 64：",
        "强行锁定固定 Split-K / Split-KV 块尺寸与 RMSNorm 树"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(445, 158, 340, 92, [
        "所有步按严格一致浮点累加顺序求值",
        "=> 比特级 100% 确定性 (Bitwise Exact)",
        "=> pi_train == pi_infer 彻底消除噪声"
    ], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.arrow(615, 122, 615, 158)
    c.save("s5-02-determinism-invariance-2.svg")

    # 23. s5-03-async-longtail-1.svg : Sync vs APRIL vs Full Async Timelines
    c = SvgCanvas(840, 310, "Sync vs APRIL vs Full Async Timelines")
    c.text(125, 62, "1. 同步共卡 (Sync)", anchor="end", fs=12, bold=True)
    c.box(140, 38, 220, 42, ["Rollout 短/中批次"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(365, 38, 175, 42, ["长尾空转 wait!"], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.box(545, 38, 145, 42, ["Actor Bwd"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(695, 38, 120, 42, ["下轮 Rollout"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)

    c.text(125, 134, "2. 主动截断 (APRIL)", anchor="end", fs=12, bold=True)
    c.box(140, 110, 200, 42, ["过采样 + /abort 长尾"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(345, 110, 145, 42, ["Train Step k"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(495, 110, 175, 42, ["续跑前缀 + 新 k+1"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(675, 110, 140, 42, ["Train k+1"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)

    c.text(125, 212, "3. 全异步 Rollout 池", anchor="end", fs=12, bold=True)
    c.box(140, 188, 220, 42, ["流式生成不中断"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(365, 188, 220, 42, ["无气泡热更后继续采样"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(590, 188, 225, 42, ["Partial Rollout 跨版本接力"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)

    c.text(125, 266, "3. 全异步 Train 池", anchor="end", fs=12, bold=True)
    c.box(140, 242, 100, 42, ["预热"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(245, 242, 185, 42, ["Train Step k (满载)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(435, 242, 185, 42, ["Train Step k+1 (满载)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(625, 242, 190, 42, ["Train Step k+2 (满载)"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.save("s5-03-async-longtail-1.svg")

    # 24. s5-03-async-longtail-2.svg : Partial Rollout KV Cache Schools
    c = SvgCanvas(820, 280, "Partial Rollout KV Cache Handling")
    c.text(410, 24, "流派一：AReaL / slime APRIL —— 丢弃旧 KV Cache 并以新权重快速 Re-prefill", fs=13, bold=True, color=C_BLUE_BD)
    c.box(30, 42, 225, 74, ["旧策略 theta_old 生成前缀", "保存 token y_{1:t} 与 logp_behav"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(295, 42, 230, 74, ["更新 theta_new 触发中断", "明确清空销毁旧权重 KV Cache!"], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.box(565, 42, 225, 74, ["用 theta_new 对 [x, y_{1:t}]", "极速并行 Re-prefill 后继续解"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.arrow(255, 79, 295, 79)
    c.arrow(525, 79, 565, 79)

    c.line(30, 142, 790, 142, "#e5e7eb", dashed=True, w=1.5)
    c.text(410, 166, "流派二：PipelineRL —— 原地保留旧策略 KV Cache 直接热更继续解码", fs=13, bold=True, color=C_ORANGE_BD)
    c.box(30, 184, 225, 74, ["旧策略 theta_old 生成前缀", "KV 向量驻留在活跃槽位"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(295, 184, 230, 74, ["In-Flight 在途热更新权重", "不驱逐! 直接保留复用旧 KV"], fill=C_YELLOW_BG, stroke=C_YELLOW_BD, fs=11.5)
    c.box(565, 184, 225, 74, ["免除 Re-prefill 实现 2x 加速", "代价：容忍轻微 KV 表征陈旧度"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.arrow(255, 221, 295, 221)
    c.arrow(525, 221, 565, 221)
    c.save("s5-03-async-longtail-2.svg")

    # 24.5 s5-03-async-longtail-3.svg : Token-Weighted Staleness & Backpressure
    c = SvgCanvas(820, 230, "Token-Weighted Staleness and Bounded Backpressure")
    c.text(410, 24, "跨版本 Partial Rollout Token 加权陈旧度与有界队列背压限流对比 (v_train=14)", fs=13, bold=True)
    c.elems.append('<rect x="30" y="46" width="290" height="36" fill="#fed7aa" stroke="#ea580c" stroke-width="1.4"/>')
    c.text(175, 69, "前 500 toks (gen=10, 滞后 4)", fs=11.5)
    c.elems.append('<rect x="320" y="46" width="290" height="36" fill="#bbf7d0" stroke="#16a34a" stroke-width="1.4"/>')
    c.text(465, 69, "后 500 toks (gen=12, 滞后 2)", fs=11.5)
    c.text(715, 69, "=> 加权均滞后 = 3.0 步", fs=12, bold=True, color=C_BLUE_BD)
    c.box(30, 112, 365, 92, [
        "无界异步 FIFO 排队 (危险失控):",
        "生产快 1.35x -> 队列雪崩积压",
        "实测平均 28.52 步 / 最大 65 步! (崩溃)"
    ], fill=C_RED_BG, stroke=C_RED_BD, fs=11.5)
    c.box(425, 112, 365, 92, [
        "有界背压 (Cap=4) + 过期直接作废:",
        "死守 [1.5, 4.0] 甜点: 均 3.06 / 最大 4",
        "超 8 步危险线 0/200 次 (稳态收敛!)"
    ], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.save("s5-03-async-longtail-3.svg")

    # 25. s6-01-slime-areal-arch-1.svg : AReaL vs slime Bottleneck Diagnosis
    c = SvgCanvas(820, 290, "AReaL vs slime Bottlenecks")
    c.text(205, 28, "AReaL：聚焦“同步栅栏与时间维长尾”", fs=13.5, bold=True, color=C_BLUE_BD)
    c.left_box(25, 48, 360, 82, ["诊断根源：", "全球 Sync Barrier 强迫 95% 卡等待 5% 长尾；", "共卡切换令两端算力轮番熄火闲置。"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    c.left_box(25, 166, 360, 96, ["核心破局（算法-系统共设计）：", "1. 全异步零阻塞生产者-消费者双池", "2. Interruptible Partial Rollout 接力", "3. Decoupled PPO 稳定吃进高陈旧样本"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=12)
    c.arrow(205, 130, 205, 166)

    c.text(615, 28, "slime：聚焦“引擎前缀复用、MoE 与工业闭环”", fs=13.5, bold=True, color=C_GREEN_BD)
    c.left_box(435, 48, 360, 82, ["诊断根源：", "多轮 Agent/树搜前缀重复预填充冗余；", "千亿 Megatron MoE 权重向 SGLang 回传慢。"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.left_box(435, 166, 360, 96, ["核心破局（底层引擎极致垂直耦合）：", "1. sgl-router Radix 粘性复用 + DeepEP", "2. APRIL 主动过采样中止控近 On-Policy", "3. CUDA IPC 分桶快传 + TITO 多轮原生"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=12)
    c.arrow(615, 130, 615, 166)
    c.save("s6-01-slime-areal-arch-1.svg")

    # 26. s6-01-slime-areal-arch-2.svg : slime End-to-End Flow
    c = SvgCanvas(840, 300, "slime End-to-End Architecture")
    c.box(25, 34, 225, 86, ["1. Rollout Manager", "拉取 Prompt 组 (x * G)", "管理 APRIL 过采样调度"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=11.5)
    c.box(305, 34, 230, 86, ["2. sgl-router + SGLang", "Radix 前缀树粘性复用", "TITO + /abort_request + logp"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(590, 34, 225, 86, ["3. Verifier / Sandbox", "沙盒编译/数学规则打分", "产出 R_i 与 0/1 loss_mask"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)
    c.box(590, 178, 225, 86, ["4. Data Buffer", "动态采样过滤全对/全错", "计算 GRPO/Reinforce++ 优势"], fill=C_YELLOW_BG, stroke=C_YELLOW_BD, fs=11.5)
    c.box(305, 178, 230, 86, ["5. Megatron-LM Actor", "Karmarkar-Karp 均衡打包", "5D 并行 + 分块 FP32 Loss"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(25, 178, 225, 86, ["6. Bucket Weight Sync", "Flattened 张量连续打桶", "CUDA IPC / NCCL 秒级刷新"], fill=C_PURPLE_BG, stroke=C_PURPLE_BD, fs=11.5)
    c.arrow(250, 77, 305, 77)
    c.arrow(535, 77, 590, 77)
    c.arrow(702, 120, 702, 178)
    c.arrow(590, 221, 535, 221)
    c.arrow(305, 221, 250, 221)
    c.arrow(137, 178, 137, 120, color=C_PURPLE_BD, dashed=True)
    c.save("s6-01-slime-areal-arch-2.svg")

    # 27. s6-02-framework-selection-1.svg : Framework Selection Tree
    c = SvgCanvas(840, 340, "LLM RL Framework Selection Tree")
    c.box(250, 18, 340, 52, ["约束评估：是否仅 <= 1~8 卡 / LoRA 快速验证？"], fill=C_YELLOW_BG, stroke=C_YELLOW_BD, fs=12.5)
    c.box(30, 118, 255, 64, ["选 Unsloth (极致省显存 LoRA)", "或 TRL (敏捷改写新 Loss 原型)"], fill=C_GRAY_BG, stroke=C_GRAY_BD, fs=12)
    c.box(435, 118, 370, 56, ["多机集群：追求全能均衡 vs 极限压榨？"], fill=C_YELLOW_BG, stroke=C_YELLOW_BD, fs=12.5)
    c.box(270, 235, 220, 72, ["选 VeRL", "HybridEngine 同步/单步异步", "通用全能科研 & 工业基线"], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11.5)
    c.box(520, 235, 145, 72, ["选 slime", "千亿 MoE & 多轮", "TITO Agentic 首选"], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11.5)
    c.box(685, 235, 140, 72, ["选 AReaL", "64K 极端长尾 CoT", "全异步流式吞吐"], fill=C_ORANGE_BG, stroke=C_ORANGE_BD, fs=11.5)

    c.poly_arrow([(250, 44), (157, 44), (157, 118)])
    c.text(175, 36, "是 (单机/原型)", fs=11, bold=True)
    c.poly_arrow([(590, 44), (620, 44), (620, 118)])
    c.text(665, 36, "否 (大规模集群)", fs=11, bold=True)

    c.poly_arrow([(435, 146), (380, 146), (380, 235)])
    c.text(390, 138, "通用基线", fs=11, bold=True)
    c.poly_arrow([(620, 174), (620, 204), (592, 204), (592, 235)])
    c.text(560, 200, "MoE / Agent", fs=11, bold=True)
    c.poly_arrow([(620, 174), (620, 204), (755, 204), (755, 235)])
    c.text(725, 200, "极长尾异步", fs=11, bold=True)
    c.save("s6-02-framework-selection-1.svg")

    # 28. s7-01-capstone-projects-1.svg : Dual-Track Progressive Capstone & FullStack Bus
    c = SvgCanvas(860, 390, "Dual-Track Capstone and TinyRL-FullStack")
    c.text(430, 24, "全书双线实战大项目全景：算法 (Ch1-8) + Infra (Ch9-15) 双独立工程 + 中路全栈合体总线", fs=13.5, bold=True)
    c.text(145, 52, "项目一：algo_rlvr_reasoner (第 1-8 章)", fs=12.5, bold=True, color=C_GREEN_BD)
    c.text(430, 52, "TinyRL-FullStack 联调总线", fs=12.5, bold=True, color=C_PURPLE_BD)
    c.text(715, 52, "项目二：infra_async_engine (第 9-15 章)", fs=12.5, bold=True, color=C_BLUE_BD)

    algo_steps = [
        (68, "step1: 策略底座与 SFT", "4步 LM / -100掩码 / Rollout / k1-k3"),
        (146, "step2: 奖励、DPO 与 OPD", "RLVR 格式门控 / Cal-DPO / 教师蒸馏"),
        (224, "step3: 策略优化谱系", "PPO -> GRPO -> DAPO/CISPO + ProRL"),
        (302, "step4: MoE 护盾", "Top-2/8 路由分叉 / TIS / IcePop / R3"),
    ]
    for y, t1, t2 in algo_steps:
        c.box(22, y, 246, 60, [t1, t2], fill=C_GREEN_BG, stroke=C_GREEN_BD, fs=11)
    for y in (128, 206, 284):
        c.arrow(145, y, 145, y + 18, color=C_GREEN_BD)

    infra_steps = [
        (68, "stage1: 显存与低精度", "72B规划 / FP32主账本 / FP8 / 分块CE"),
        (146, "stage2: Paged & Radix KV", "16-tok 分页 / 树前缀复用 / LRU淘汰"),
        (224, "stage3: 并行与批不变核", "8-Rank LPT / 固定二叉树零漂移"),
        (302, "stage4: TITO 与有界异步", "防BPE撕裂 / Staleness门控 / APRIL"),
    ]
    for y, t1, t2 in infra_steps:
        c.box(592, y, 246, 60, [t1, t2], fill=C_BLUE_BG, stroke=C_BLUE_BD, fs=11)
    for y in (128, 206, 284):
        c.arrow(715, y, 715, y + 18, color=C_BLUE_BD)

    bus_nodes = [
        (96, "采样与缓存协议", "Token IDs + old_logp", "Radix 前缀命中与锁页"),
        (188, "TITO 与有界队列", "Sandbox loss_mask=0", "过滤过期样本 (tau <= 3)"),
        (280, "确定更新与版本同步", "CISPO + IcePop + FixedTree", "权重热更 version += 1"),
    ]
    for y, b1, b2, b3 in bus_nodes:
        c.box(322, y, 216, 70, [b1, b2, b3], fill=C_PURPLE_BG, stroke=C_PURPLE_BD, fs=11)
    c.arrow(430, 166, 430, 188, color=C_PURPLE_BD)
    c.arrow(430, 258, 430, 280, color=C_PURPLE_BD)
    c.arrow(268, 98, 322, 122, color=C_PURPLE_BD, dashed=True)
    c.arrow(592, 176, 538, 138, color=C_PURPLE_BD, dashed=True)
    c.arrow(592, 332, 538, 232, color=C_PURPLE_BD, dashed=True)
    c.arrow(322, 312, 268, 260, color=C_PURPLE_BD, dashed=True)
    c.arrow(592, 254, 538, 315, color=C_PURPLE_BD, dashed=True)
    c.save("s7-01-capstone-projects-1.svg")

    print(f"Generated 51 SVGs into {OUT_DIR}")


if __name__ == "__main__":
    build_all()
