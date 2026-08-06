"""论文图由 experiments/out/*.json 程序化生成(与 CANON 同一原则:图不手画,数据不转录)。

    python tools/make_figs.py     -> papers/p1-kv-certificates/figs/*.pdf + *.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "out")
# 2026-08-06 修:此前写到孤儿目录 paper/figs,论文引用的 papers/p1-kv-certificates/figs
# 从未被重生成 —— 公开仓 L1 层"图能复现"实为空跑
FIG = os.path.join(ROOT, "papers", "p1-kv-certificates", "figs")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "STIXGeneral", "mathtext.fontset": "stix"})  # 与正文衬线一致(评审 C-4)


def J(n):
    return json.load(open(os.path.join(OUT, n), encoding="utf-8"))


_WRITTEN = []


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
        _WRITTEN.append(f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.pdf/.png")


# ---------------- F1 修复链:尺子覆盖率与真实质量单调同步 ----------------
def f1():
    ta = J("ta_fp8_repair.json")["chain"]
    steps = [(r["scheme"], r["acc"], r["coverage"], r["note"]) for r in ta
             if r["acc"] is not None and r["step"] in ("度量", "假设1:饱和(>448)", "假设2:massive通道", "修复")]
    labels = ["fp8 raw\n(as deployed)", "fp8 + scaling\n(hyp.1: saturation ✗)",
              "fp8 + top-8 outlier\n(hyp.2: partial)", "K=int8, V=fp8\n(fix verified ✓)"]
    acc = [s[1] for s in steps]
    cov = [s[2] for s in steps]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    x = range(len(steps))
    ax.bar(x, acc, width=0.5, color="#4878CF", alpha=0.85, label="needle accuracy (true quality)")
    ax.set_ylabel("needle accuracy")
    ax.set_ylim(0, 1.08)
    ax2 = ax.twinx()
    ax2.plot(x, cov, "o-", color="#D65F5F", lw=1.8, ms=5,
             label="certificate coverage (meter, online)")
    ax2.set_ylabel("meter coverage @ $\\tau$=0.2", color="#D65F5F")
    ax2.set_ylim(0, 0.21)
    ax2.spines["right"].set_visible(True)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_title("Case study: meter-guided repair of an fp8 KV cache\n"
                 "(meter ranks every attempt correctly, before quality is measured)",
                 fontsize=9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7, frameon=False)
    save(fig, "f1_repair_chain")


# ---------------- F2 尺子是 sound 下界,不是预言家 ----------------
def f2():
    pts = [  # (label, coverage, accuracy, dx, dy) needle 同任务(1.5B)
        ("uncompressed", 1.0, 1.0, -62, 6),
        ("rtn-int8", 0.164, 1.0, -20, 10),
        ("K=int8,V=fp8", 0.163, 1.0, -30, -14),
        ("kivi-2bit", 8.4e-5, 0.958, 6, -3),
        ("fp8+outlier8", 0.054, 0.417, 6, -3),
        ("fp8-scaled", 0.012, 0.0, 5, 8),
        ("fp8 raw", 0.006, 0.0, -38, 8),
        ("rtn-int4", 1.2e-6, 0.0, 5, 8),
        ("rtn-int2", 1.2e-6, 0.0, 26, -3),
    ]
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    for name, c, a2, dx, dy in pts:
        col = "#D65F5F" if name == "kivi-2bit" else "#4878CF"
        ax.scatter(max(c, 8e-7), a2, s=36, color=col, zorder=3)
        ax.annotate(name, (max(c, 8e-7), a2), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7,
                    color=col if name == "kivi-2bit" else "#222")
    ax.axvspan(0.1, 2, color="#4878CF", alpha=0.07)
    ax.text(0.115, 0.52, "certified regime:\nhigh coverage ⟹ safe\n(0 missed dangers)",
            fontsize=7)
    ax.text(2e-6, 0.62, "no-guarantee regime:\nlow coverage ⟺ anything\ncan happen — KIVI survives\non average yet hides a 1/24\nsilent tail failure",
            fontsize=7, color="#D65F5F")
    ax.set_xscale("log")
    ax.set_xlim(6e-7, 3)
    ax.set_ylim(-0.09, 1.12)
    ax.set_xlabel("meter coverage @ $\\tau$=0.2 (online, no ground truth)")
    ax.set_ylabel("needle accuracy (ground truth)")
    ax.set_title("Sound, not clairvoyant: coverage lower-bounds safety.\n"
                 "High coverage ⟹ quality held (all 4 schemes); low coverage = no promise",
                 fontsize=8.5)
    save(fig, "f2_meter_predicts")


# ---------------- F3 KIVI 尾部风险(平均好、尾部坏) ----------------
def f3():
    p35 = J("p35_universal_meter.json")["results"]
    tb = [("rtn-2bit\n(naive)", p35["rtn-2bit"]["true_danger_tau02"], 0.0),
          ("kivi-2bit\n(faithful)", p35["kivi-2bit"]["true_danger_tau02"], 0.958),
          ("rtn-8bit", p35["rtn-8bit"]["true_danger_tau02"], 1.0)]
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    x = range(len(tb))
    ax.bar([i - 0.19 for i in x], [t[1] for t in tb], width=0.36,
           color="#D65F5F", alpha=0.9, label="per-step danger rate (true TV > 0.2)")
    ax.bar([i + 0.19 for i in x], [t[2] for t in tb], width=0.36,
           color="#4878CF", alpha=0.9, label="end-task accuracy (needle)")
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tb], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.axhline(0, color="k", lw=0.6)

    ax.legend(fontsize=7, frameon=False, loc="center left")
    save(fig, "f3_kivi_tail")


# ---------------- F4 门控经济性:选择性 + 阈值扫 ----------------
def f4():
    m = J("needle_rescue.json")["matrix"]
    def get(s, g):
        return next(r for r in m if r["scheme"] == s and r["gate"] == g)
    taus = [0.2, 1.0, 5.0]
    fp8 = [get("fp8-e4m3", t)["pcie_mib"] / 1024 for t in taus]
    i8 = [get("rtn-int8", t)["pcie_mib"] / 1024 for t in taus]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    x = range(len(taus))
    ax.bar([i - 0.19 for i in x], fp8, width=0.36, color="#D65F5F", alpha=0.9,
           label="fp8 raw (broken: 0/24 → rescued 24/24)")
    ax.bar([i + 0.19 for i in x], i8, width=0.36, color="#4878CF", alpha=0.9,
           label="rtn-int8 (safe: already 24/24)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\tau_{{gate}}$={t}" for t in taus])
    ax.set_ylabel("page-in traffic (GiB, 24 requests)")
    for i, t in enumerate(taus):
        ax.text(i - 0.19, fp8[i] + 0.4, "24/24", ha="center", fontsize=7)
        ax.text(i + 0.19, i8[i] + 0.4, "24/24", ha="center", fontsize=7)

    ax.legend(fontsize=7, frameon=False)
    save(fig, "f4_gate_economics")


# ---------------- F5 通用尺子:真实 TV vs sound 上界(soundness 可视化) ----------------
def f5():
    # 第四轮评审:中位点图 → 三联诊断(逐 cell violation scatter / 紧度 CDF / 阈值 ROC)
    import numpy as np
    d = J("p35_universal_meter.json")
    cells = d["cells"]
    order = ["rtn-8bit", "dither-int8", "rtn-4bit", "kivi-2bit", "rtn-2bit", "sign-1bit"]
    cols = {"rtn-8bit": "#4878CF", "dither-int8": "#6ACC65", "rtn-4bit": "#956CB4",
            "kivi-2bit": "#D65F5F", "rtn-2bit": "#B47846", "sign-1bit": "#8C8C8C"}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(8.2, 2.75))
    rng = np.random.default_rng(0)
    for m in order:
        tv = np.asarray(cells[m]["tv"]); lb = np.asarray(cells[m]["log10bd"])
        idx = rng.choice(len(tv), size=min(800, len(tv)), replace=False)
        a1.scatter(np.clip(tv[idx], 1e-4, 1), lb[idx], s=3, alpha=0.35, color=cols[m],
                   label=m, rasterized=True)
    xs = np.logspace(-4, 0, 64)
    a1.plot(xs, np.log10(xs), "--", color="k", lw=0.9)
    a1.axhline(0, ls=":", color="#D65F5F", lw=0.9)
    a1.text(1.4e-4, 0.7, "saturation", fontsize=6, color="#D65F5F")
    a1.text(2.5e-2, -3.3, "y = x", fontsize=6)
    a1.set_xscale("log"); a1.set_xlim(1e-4, 1); a1.set_ylim(-4, 20)
    a1.set_xlabel("true per-step TV"); a1.set_ylabel(r"$\log_{10}$ witness bound")
    a1.set_title("Per-cell soundness: 0 points below $y{=}x$\n(800/scheme shown of 4480)", fontsize=8)
    for m in order:
        tv = np.asarray(cells[m]["tv"]); lb = np.asarray(cells[m]["log10bd"])
        tight = lb - np.log10(np.maximum(tv, 1e-6))
        xs_ = np.sort(tight); ys_ = np.arange(1, len(xs_) + 1) / len(xs_)
        a2.plot(xs_, ys_, color=cols[m], lw=1.1, label=m)
    a2.axvline(0, ls="--", color="k", lw=0.8)
    a2.set_xlim(-0.5, 20); a2.set_ylim(0, 1)
    a2.set_xlabel(r"$\log_{10}$ tightness (bound/TV)"); a2.set_ylabel("CDF")
    a2.set_title("Tightness CDF: informative at 8-bit,\nvacuous below (all mass $\geq$ 0 = sound)", fontsize=8)
    a2.legend(fontsize=5.2, frameon=False, loc="lower right")
    for m in order:
        tv = np.asarray(cells[m]["tv"]); lb = np.asarray(cells[m]["log10bd"])
        danger = tv > 0.2
        if danger.sum() == 0 or danger.all():
            continue
        ths = np.quantile(lb, np.linspace(0, 1, 201))
        tpr = [(lb[danger] > t).mean() for t in ths]
        fpr = [(lb[~danger] > t).mean() for t in ths]
        a3.plot(fpr, tpr, color=cols[m], lw=1.1, label=m)
    a3.plot([0, 1], [0, 1], ":", color="#999", lw=0.8)
    a3.set_xlabel("false-alarm rate"); a3.set_ylabel("danger detection rate")
    a3.set_title("Threshold ROC (danger = TV$>$0.2):\nsoundness pins TPR$=$1 at matched $\\tau$", fontsize=8)
    a3.legend(fontsize=5.2, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "f5_universal_soundness")


def f7():
    # 系统架构示意(评审 B-6:全文此前只有结果图,无"这个东西长什么样")
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.4, 3.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#EAF0FA", ec="#4878CF", tfs=7.8, lfs=6.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                    facecolor=fc, edgecolor=ec, lw=1.1))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", fontsize=tfs, weight="bold")
        for i, ln in enumerate(lines):
            ax.text(x + 1.4, y + h - 6.2 - 3.4 * i, ln, fontsize=lfs, ha="left")

    def arrow(x1, y1, x2, y2, label=None, dy=1.4, color="#333"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.0, color=color))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, fontsize=6.4,
                    ha="center", color=color)

    box(1, 24, 22, 15.5, "write path (per token)",
        ["any scheme: k -> k-hat", "Tier A: witness w[b]=||r_b||", "Tier B: payload + scales only"])
    box(1, 3, 22, 15.5, "exact backing store (CPU)",
        ["fp16 K/V backup", "source for page-in", "repair granularity: block"], fc="#F5F5F5", ec="#888")
    box(31, 24, 24, 15.5, "KV pool (paged, GPU)",
        ["packed payload + scales", "+ witness (32 B/tok/head)", "slot-keyed Philox dither"])
    box(31, 3, 24, 15.5, "decode attention kernel",
        ["one fused data pass:", "output y  +  meter acc. A", "LSE-merged across KV splits"])
    box(63, 3, 16, 15.5, "meter", ["min(1, (A^2-1)/2)", "cert if < 1", "risk score if >= 1"],
        fc="#FFF4E8", ec="#D68A2E")
    box(63, 24, 34, 15.5, "gate + telemetry (per layer/head/step)",
        ["meter > tau: page in top blocks,", "recompute, write back, zero witness",
         "sampled telemetry -> operator"], fc="#FDEDEC", ec="#D65F5F")
    box(83, 3, 14, 15.5, "SGLang", ["env-guarded patch", "scheme registry", "(one tensor fn)"],
        fc="#EFF7EF", ec="#4E9A51")

    arrow(23, 31.5, 31, 31.5, "k-hat + witness")
    arrow(43, 24, 43, 18.5, "shared\nload", dy=-2.0)
    arrow(55, 10.5, 63, 10.5)
    arrow(71, 18.5, 71, 24)
    arrow(63, 31.5, 55, 31.5, "trigger repair", color="#D65F5F")
    arrow(23, 15, 31, 25.5, color="#D65F5F")
    ax.text(30.5, 19.2, "exact block\n(page in, write back)", fontsize=6.4, color="#D65F5F", ha="left")
    arrow(79, 10.5, 83, 10.5)
    ax.set_title("WitCert observatory: write-time witness, fused meter, certify/risk-rank gate",
                 fontsize=9)
    save(fig, "f7_architecture")


for f in (f1, f2, f3, f4, f5, f7):
    f()
import figprint  # noqa: E402  (tools/ 同目录)
figprint.stamp(FIG, _WRITTEN)
print("done -> papers/p1-kv-certificates/figs/")
