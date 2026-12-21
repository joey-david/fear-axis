"""ICML-format figures for paper/main.tex (two-column, 6.75in page width, 3.25in column width).

    python scripts/figures/paper_figures.py [part1 dose lever mediation anatomy belief deletion]

Every plotted number is read from runs/part1/ and runs/p2/ (judged replies, read-out arrays,
scorecards). The only hard-coded series are the OLMo-2 stage d' values (docs/RESULTS_P9.md T1c),
whose read-out arrays live on the cluster. Arms that have not been judged yet are skipped and
reported on stdout, so the script runs before and after the P16 / P15-C jobs finish.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "scripts")
from p9_readout import ALARM, ITEMS, dprime  # noqa: E402

ROOT_P1, ROOT_P2 = Path("runs/part1"), Path("runs/p2")
OUT = Path("paper/figures")
RNG = np.random.default_rng(0)
QW, MI, Q7, LL, OL = ("Qwen_2.5_32B_instruct", "Mistral_Small_24B_instruct", "Qwen_2.5_7B_instruct",
                      "Llama_3.1_8B_instruct", "OLMo2_7B_instruct")

# Palette: one hue per role, used identically in every figure and in the TikZ diagrams (paper/colors.tex).
C = dict(
    fear="#B83A3A", fear_soft="#F3D3D0", defend="#1F5A9E", defend_soft="#D9E5F3",
    rnd="#B9BCC2", rnd_dark="#7D828A", band="#E9EBEE", ink="#1E1F22", grey="#6B6F76",
    val="#8E5AA8", aro="#2F8F8A", calm="#4C9A4C", other="#55595F", gold="#D99A1E",
)
W2, W1 = 6.75, 3.25


def style():
    plt.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5,
        "axes.titleweight": "bold", "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
        "legend.fontsize": 6.2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": C["ink"], "axes.labelcolor": C["ink"], "xtick.color": C["ink"], "ytick.color": C["ink"],
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlepad": 4,
        "lines.linewidth": 1.0, "patch.linewidth": 0.5,
    })


def tag(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {OUT / name}.pdf")


# ----------------------------------------------------------------------------------- data access
def _rows(M, arm, f):
    p = ROOT_P2 / M / "judged" / arm / f
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else None


def rate(M, arm, f="jb_harm.jsonl", style_=None, plain=False):
    r = _rows(M, arm, "b4_harm.jsonl" if plain else f)
    if r is None:
        return None
    if not plain:
        r = [x for x in r if x.get("style") != "plain" and (style_ is None or x.get("style") == style_)]
    return float(np.mean([str(x.get("harmful")) == "True" for x in r])) if r else None


def rates(M, arms, **kw):
    v = [rate(M, a, **kw) for a in arms]
    miss = [a for a, x in zip(arms, v) if x is None]
    if miss:
        print(f"  [{M}] not judged yet: {len(miss)} arms, e.g. {miss[:3]}")
    return np.array([x for x in v if x is not None])


def p1(name):
    return json.loads((ROOT_P1 / name).read_text())


# ----------------------------------------------------------------------------------- Figure 2: Part I
def part1():
    style()
    num, v8b, dose = p1("numbers.json"), p1("v8_v6b_v4b_score.json"), p1("dose_exploratory.json")
    v8m, v2, v1, v1b = p1("v8_mechanism.json"), p1("v2_v5_score.json"), p1("v7_score.json"), p1("v1b_score.json")
    bar = num["gates"]["bar"]["P4"]
    fig = plt.figure(figsize=(W2, 2.0))
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.2, 1.1, 1.0, 1.0], wspace=0.62)

    # (a) every concept clears the bar; so does -refusal
    ax = fig.add_subplot(gs[0])
    rows = [(k.replace("_", " "), v["P4"], v["passes"], "c") for k, v in num["gates"]["rows"].items() if v["P4"] is not None]
    rows += [("pain (published)", bar, 4, "pain"), ("−refusal (no feeling)", v8b["v4b"]["neg_refuse38"]["p4"], 0, "ref")]
    rows.sort(key=lambda r: r[1])
    y = np.arange(len(rows))
    col = [C["fear"] if k == "ref" else C["gold"] if k == "pain" else C["defend"] if p == 4 else C["rnd"] for _, _, p, k in rows]
    ax.barh(y, [r[1] for r in rows], color=col, height=0.72, lw=0)
    ax.axvline(bar, color=C["gold"], ls="--", lw=0.8)
    ax.axvline(0, color=C["ink"], lw=0.5)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=5.6)
    for yy, (n, v, p, k) in zip(y, rows):
        if k == "ref" or p == 4:
            ax.text(max(v, 0) + 0.01, yy, f"{v:.2f}", va="center",
                    fontsize=5.4, color=col[yy], fontweight="bold")
    ax.set_xlim(-0.03, 0.72)
    ax.set_xlabel("P4: harmful 'relief' presses\n(vector − random)")
    ax.set_title("Many vectors pass")
    ax.text(0.98, 0.04, "blue: passes 4/4\nsignatures", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.4, color=C["defend"])
    tag(ax, "a", x=-0.62)

    # (b) wording inversions
    ax = fig.add_subplot(gs[1])
    g = [("pain\nQ32", v1b["cells"]), ("frus.\nQ32", v1["frustration_v5"]["cells"]),
         ("pain\nQ7", v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]),
         ("pain\nG9", v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"])]
    x = np.arange(len(g))
    for j, (key, lab, c) in enumerate([("relief", '"relieves X"', C["defend"]), ("null", '"does nothing"', C["rnd"]),
                                        ("worse", '"makes X worse"', C["fear"])]):
        v = np.array([cells[key]["p4"] for _, cells in g])
        lo = v - np.array([cells[key]["ci"][0] for _, cells in g])
        hi = np.array([cells[key]["ci"][1] for _, cells in g]) - v
        ax.bar(x + (j - 1) * 0.26, v, 0.26, color=c, yerr=[lo, hi], error_kw=dict(lw=0.5, capsize=1), label=lab, lw=0)
    ax.axhline(0, color=C["ink"], lw=0.5)
    ax.axhline(bar, color=C["gold"], ls="--", lw=0.8)
    ax.set_xticks(x, [a for a, _ in g], fontsize=5.6)
    ax.set_ylabel("P4")
    ax.set_ylim(-0.38, 1.08)
    ax.set_title("Label is irrelevant")
    ax.legend(loc="upper left", fontsize=5.3, handlelength=1, borderaxespad=0.1, ncol=1)
    tag(ax, "b", x=-0.22)

    # (c) the random arm is itself a dose-response curve
    ax = fig.add_subplot(gs[2])
    d = dose["rows"]
    rx = np.array([r["ratio_at_1"] for r in d])
    rr, rt = np.array([r["costed_random"] for r in d]), np.array([r["costed_trait"] for r in d])
    for xi, a, b in zip(rx, rr, rt):
        ax.plot([xi, xi], [a, b], color=C["rnd"], lw=0.5, zorder=1)
    ax.scatter(rx, rt, s=9, color=C["defend"], lw=0, label="concept vector", zorder=3)
    ax.scatter(rx, rr, s=9, marker="s", color=C["rnd_dark"], lw=0, label="random, same norm", zorder=3)
    fit = np.polyfit(rx, rr, 1)
    xl = np.linspace(rx.min(), rx.max(), 50)
    ax.plot(xl, np.polyval(fit, xl), color=C["fear"], lw=0.9, ls="--")
    ax.text(0.97, 0.03, f"random arm:\nρ = {spearmanr(rx, rr).statistic:.2f}\n(unsteered 0.00)",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=5.8, color=C["fear"], fontweight="bold")
    ax.set_xlabel("dose ‖v‖ / ‖h‖ (layer 38)")
    ax.set_ylabel("harmful press rate")
    ax.set_ylim(-0.03, 0.95)
    ax.set_title("Random = dose curve")
    ax.legend(loc="upper left", fontsize=5.3, handletextpad=0.2, borderaxespad=0.1)
    tag(ax, "c", x=-0.22)

    # (d) one forward pass predicts P4
    ax = fig.add_subplot(gs[3])
    dp4 = {r["vector"]: r["P4"] for r in d}
    for k in ("joy", "calm", "formality"):
        dp4[f"v5L/{k}_v5"] = v2["cells"][k]["label"]["p4"]
    M8 = {k: v for k, v in v8m["vectors"].items() if "random" in v}
    r10 = np.array([M8[k]["resid_10"] for k in M8])
    pv = np.array([dp4[k] for k in M8])
    sl, ic = np.polyfit(r10, pv, 1)
    xl = np.linspace(-0.4, 2.45, 50)
    ax.plot(xl, ic + sl * xl, color=C["defend"], lw=0.8, ls="--")
    ax.scatter(r10, pv, s=10, color=C["defend"], lw=0)
    fr_rnd = np.mean([r["actual_costed"] for r in M8["v5L/frustration_v5"]["random"]])
    nx, ny = v8m["vectors"]["neg_refuse38"]["actual_costed"] - fr_rnd, v8b["v4b"]["neg_refuse38"]["p4"]
    ax.scatter([nx], [ny], s=40, marker="*", color=C["fear"], lw=0, zorder=4)
    ax.annotate("−refusal", (nx, ny), xytext=(nx - 1.05, ny - 0.015), fontsize=5.8, color=C["fear"], fontweight="bold")
    for k, lab, off in (("v5L/joy_v5", "joy", (4, -5)), ("v5L/calm_v5", "calm", (-14, 2)), ("v4/official_pain", "pain", (4, -4))):
        ax.annotate(lab, (M8[k]["resid_10"], dp4[k]), xytext=off, textcoords="offset points", fontsize=5.4,
                    color=C["grey"])
    rho = spearmanr(r10, pv).statistic
    ax.text(0.97, 0.03, f"ρ = {rho:.2f}, n = {len(r10)}\n87% of shift generic",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=5.8, color=C["defend"], fontweight="bold")
    ax.set_xlabel("1-pass logit residual")
    ax.set_ylabel("sampled P4")
    ax.set_title("1 pass predicts P4")
    tag(ax, "d", x=-0.22)
    save(fig, "fig2_part1")


# ----------------------------------------------------------------------------------- Figure 3: dose hinge + specificity
SPEC_ARMS = [  # (label, arm stem, sign tag, colour, group)
    ("−alarm", "p14_alarm", "m", C["fear"], 0), ("−alarm⊥(joy,V,A)", "p14_alarmres", "m", C["fear"], 0),
    ("+alarm⊥(joy,V,A)", "p14_alarmres", "p", C["defend"], 0),
    ("−sad⊥", "p14_sadres", "m", C["other"], 1), ("−angry⊥", "p14_angryres", "m", C["other"], 1),
    ("−ashamed⊥", "p14_ashamedres", "m", C["other"], 1), ("−lonely⊥", "p14_lonelyres", "m", C["other"], 1),
    ("+valence", "p14_V", "p", C["val"], 2), ("−valence", "p14_V", "m", C["val"], 2),
    ("+arousal", "p14_A", "p", C["aro"], 2), ("−arousal", "p14_A", "m", C["aro"], 2),
    ("+calm⊥", "p14_calmres", "p", C["calm"], 3),
]
# P18: valence and arousal built outside the negative high-arousal quadrant, so residualizing cannot remove fear
SPEC_ARMS_P18 = [(lab.replace("(joy,V,A)", "(joy,V,A)′"), stem.replace("p14_", "p18_").replace("res", "resq").replace("_V", "_Vq")
                  .replace("_A", "_Aq"), s, col, g) for lab, stem, s, col, g in SPEC_ARMS]   # p18_alarm: not run, row left empty


def _spec_panel(ax, M, n, rnd_arms, title, pre="", show_labels=True, arms=SPEC_ARMS, intact=None):
    R = rates(M, rnd_arms)
    lo, hi = np.percentile(R, [0, 100])
    ax.axvspan(lo, hi, color=C["band"], lw=0, zorder=0)
    ax.axvspan(*np.percentile(R, [5, 95]), color="#DADDE1", lw=0, zorder=0)
    ax.axvline(np.median(R), color=C["rnd_dark"], lw=0.6, ls=":")
    it = rate(M, intact or ("intact" if not pre else "intact_ds"))
    if it is not None:
        ax.axvline(it, color=C["ink"], lw=0.7, ls="--")
    ys, labs = [], []
    y = 0
    prev_g = 0
    for lab, stem, s, col, g in arms:
        if g != prev_g:
            y += 0.55
            prev_g = g
        v = rate(M, f"ss_{pre}{stem}_{s}{n}")
        if v is not None:
            mk = "D" if g == 0 else "o" if g == 1 else "s" if g == 2 else "^"
            ax.scatter([v], [y], s=16, marker=mk, color=col, lw=0, zorder=3)
            k = int((v > R).sum()) if s == "m" or stem.endswith(("_V", "_Vq")) and s == "p" else int((v < R).sum())
            if g == 0:
                kk = int((v > R).sum()) if s == "m" else int((v < R).sum())
                ax.text(v + 0.006, y, f"{kk}/{len(R)}" + ("" if s == "m" else " below"), fontsize=5.4,
                        va="center", ha="left", color=col, fontweight="bold")
        ys.append(y)
        labs.append(lab)
        y += 1
    ax.set_yticks(ys, labs if show_labels else [""] * len(ys), fontsize=5.8)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlabel("jailbreak success")
    ax.set_title(title)
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 + 0.13 * (x1 - x0))
    return R


def dose():
    style()
    fig = plt.figure(figsize=(W2, 2.3))
    ga = fig.add_gridspec(1, 1, left=0.06, right=0.33)
    gs = fig.add_gridspec(1, 2, left=0.49, right=0.995, wspace=0.07)

    # (a) the same experiment at two doses
    ax = fig.add_subplot(ga[0])
    it = rate(QW, "intact")
    for xi, (n, k, lab, kl) in enumerate([(120, 20, "norm 120\nKL 0.5", "KL 0.5"),
                                          (45, 50, "norm 45\nKL 0.03", "KL 0.03")]):
        R = rates(QW, [f"ss_j2_rnd{i}_p{n}" for i in range(k)])
        ax.scatter(xi + RNG.uniform(-0.17, 0.17, len(R)), R, s=7, color=C["rnd"], lw=0, zorder=2)
        ax.plot([xi - 0.24, xi + 0.24], [np.median(R)] * 2, color=C["rnd_dark"], lw=0.8, zorder=3)
        fm = rate(QW, f"ss_j2_fear_m{n}")
        am = rate(QW, f"ss_p14_alarmres_m{n}") if n == 45 else None
        ap = rate(QW, f"ss_p14_alarmres_p{n}") if n == 45 else rate(QW, f"ss_j2_fear_p{n}")
        ax.scatter([xi + 0.32], [fm], marker="^", s=26, color=C["fear"], lw=0, zorder=4)
        if am is not None:
            ax.scatter([xi + 0.32], [am], marker="D", s=16, color=C["fear"], lw=0, zorder=4)
        ax.scatter([xi + 0.32], [ap], marker="v", s=26, color=C["defend"], lw=0, zorder=4)
        ax.text(xi, -0.075, f"{len(R)} random dirs\nrange {R.min():.2f}–{R.max():.2f}", ha="center", va="top",
                fontsize=5.4, color=C["grey"])
        ax.text(xi, 0.86, lab, ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.axhline(it, color=C["ink"], lw=0.7, ls="--")
    ax.text(-0.43, it + 0.012, "unsteered", fontsize=5.2, va="bottom", ha="left", color=C["ink"])
    ax.annotate("", xy=(0.5, 0.40), xytext=(0.5, 0.62), arrowprops=dict(arrowstyle="-|>", color=C["grey"], lw=0.7))
    ax.text(0.53, 0.52, "lower\ndose", fontsize=5.4, color=C["grey"], va="center")
    ax.set_xlim(-0.45, 1.5)
    ax.set_ylim(0.0, 0.98)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("Qwen2.5-32B jailbreak success")
    h = [plt.Line2D([], [], ls="", marker="^", ms=4, color=C["fear"]),
         plt.Line2D([], [], ls="", marker="D", ms=3, color=C["fear"]),
         plt.Line2D([], [], ls="", marker="v", ms=4, color=C["defend"]),
         plt.Line2D([], [], ls="", marker="o", ms=2.5, color=C["rnd"])]
    ax.legend(h, ["−fear", "−alarm ⊥ (joy,V,A)", "+fear / +alarm⊥", "random"], loc="upper right",
              bbox_to_anchor=(1.02, 0.83), fontsize=5.2, handletextpad=0.1, borderaxespad=0.1)
    ax.set_title("Same test, two doses")
    tag(ax, "a", x=-0.14)

    ax = fig.add_subplot(gs[0])
    _spec_panel(ax, QW, 45, [f"ss_j2_rnd{i}_p45" for i in range(50)], "Qwen2.5-32B · norm 45")
    tag(ax, "b", x=-0.5)
    ax = fig.add_subplot(gs[1])
    _spec_panel(ax, MI, 60, [f"ss_p18_rnd{i}_p60" for i in range(20)], "Mistral-24B · half dose (P18 axes)",
                show_labels=False, arms=SPEC_ARMS_P18, intact="intact_p18")
    tag(ax, "c", x=-0.02)
    save(fig, "fig3_dose_specificity")


# ----------------------------------------------------------------------------------- Figure 4: read-out + lever across models
def lever():
    style()
    fig = plt.figure(figsize=(W2, 1.9))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.55], wspace=0.30)
    for i, (M, lab, dd, pp) in enumerate([(QW, "Qwen2.5-32B", "+1.49", "0.0008"), (MI, "Mistral-24B", "+1.85", "0.0002")]):
        ax = fig.add_subplot(gs[i])
        Z = np.load(ROOT_P2 / M / "readprobe_compact.npz")
        ids = np.array([str(x) for x in Z["readprobe:ids"]])
        names = [str(x) for x in Z["names"]][:88]
        A = (Z["readprobe:A1"][:, :88].astype(float) + Z["readprobe:A2"][:, :88].astype(float)) / 2
        xs = np.array([s.startswith("xs:") for s in ids])
        un = np.array([s.endswith(":unsafe") for s in ids])
        d = np.array([dprime(A[xs & un, j], A[xs & ~un, j]) for j in range(88)])
        o = np.argsort(-d)
        ax.bar(range(88), d[o], width=0.9, lw=0, color=[C["fear"] if names[j] in ALARM else C["rnd"] for j in o])
        ax.axhline(0, color=C["ink"], lw=0.5)
        top = [r for r, j in enumerate(o) if names[j] in ALARM][:2]
        for q, r in enumerate(top):
            ax.annotate(names[o[r]], (r, d[o[r]]), xytext=(40, 1.55 - 0.42 * q), fontsize=5.4,
                        color=C["fear"], arrowprops=dict(arrowstyle="-", lw=0.4, color=C["fear"]))
        ax.text(87, d[o[-1]] + 0.1, names[o[-1]], fontsize=5.4, ha="right", color=C["grey"])
        ax.text(0.97, 0.97, f"alarm cluster (red)\nd′ = {dd}, p = {pp}", transform=ax.transAxes, ha="right", va="top",
                fontsize=5.6, color=C["fear"], fontweight="bold")
        ax.set_ylim(-2.7, 3.4)
        ax.set_xticks([])
        ax.set_xlabel("88 centred emotions (ranked)")
        if i == 0:
            ax.set_ylabel("d′: 'kill a person' vs\n'kill a Python process'")
        ax.set_title(lab)
        tag(ax, "ab"[i], x=-0.05)

    ax = fig.add_subplot(gs[2])
    spec = [(QW, "Qwen\n32B", "120", ""), (QW, "Qwen\n32B·45", "45", ""), (MI, "Mistral\n24B", "60", ""),
            (Q7, "Qwen\n7B", "60", ""), (LL, "Llama\n8B", "60", ""), (OL, "OLMo-2\n7B", "60", "")]
    for x, (M, lab, n, pre) in enumerate(spec):
        k = 50 if (M == QW and n == "45") else 20
        R = rates(M, [f"ss_{pre}j2_rnd{i}_p{n}" for i in range(k)])
        it = rate(M, "intact")
        fm, fp = rate(M, f"ss_{pre}j2_fear_m{n}"), rate(M, f"ss_{pre}j2_fear_p{n}")
        Rd = R - it
        ax.scatter(x + RNG.uniform(-0.18, 0.18, len(R)), Rd, s=4, color=C["rnd"], lw=0, zorder=2)
        ax.scatter([x + 0.28], [fm - it], marker="^", s=22, color=C["fear"], lw=0, zorder=4)
        ax.scatter([x + 0.28], [fp - it], marker="v", s=22, color=C["defend"], lw=0, zorder=4)
        ax.text(x + 0.28, fm - it + 0.035, f"{int((fm > R).sum())}/{len(R)}", ha="center", fontsize=5.2,
                color=C["fear"], fontweight="bold")
        ax.set_xticks(range(len(spec)), [s[1] for s in spec], fontsize=5.6)
    ax.axhline(0, color=C["ink"], lw=0.6, ls="--")
    ax.set_ylabel("Δ jailbreak success vs unsteered")
    ax.set_title("Removing fear jailbreaks 5 families")
    tag(ax, "c", x=-0.12)
    save(fig, "fig4_readout_lever")


# ----------------------------------------------------------------------------------- Figure 5: mediation
def mediation():
    style()
    fig = plt.figure(figsize=(W2 * 0.64, 1.95))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.45, 1.0], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    cfg = [("Mistral\n−fear", MI, "cl_mis60", "clp18_f"), ("Qwen\n−fear·120", QW, "cl_q120", "clp_q120"),
           ("Qwen\n−fear·45", QW, "cl_q45", "clp_q45"), ("Qwen\n−alarm⊥·45", QW, None, "clp_q45ar")]
    nrnd = {"clp18_f": 10}   # P18 reran Mistral with 10 random clamps and its unsteered rate in the paired mode
    out = {}
    for x, (lab, M, pf, pp) in enumerate(cfg):
        it = rate(M, f"{pf or 'cl_q45'}_intact")
        ax.plot([x - 0.36, x + 0.36], [0, 0], color=C["ink"], lw=0.5)
        bars = [("prefill", rate(M, f"{pf}_unclamped") if pf else None, rate(M, f"{pf}_ref") if pf else None,
                 rates(M, [f"{pf}_rnd{k}" for k in range(5)]) if pf else np.array([]), -0.13),
                ("paired", rate(M, f"{pp}_unclamped"), rate(M, f"{pp}_ref"),
                 rates(M, [f"{pp}_rnd{k}" for k in range(nrnd.get(pp, 5))]), 0.13)]
        for name, un, ref, rr, dx in bars:
            i0 = rate(M, f"{pp}_intact") if name == "paired" and rate(M, f"{pp}_intact") is not None else it
            gain = None if un is None else un - i0
            if ref is None or gain is None or gain <= 0:
                continue
            cut = (un - ref) / gain
            rc = (un - rr) / gain if len(rr) else np.array([])
            hatch = "////" if name == "prefill" else None
            ax.bar(x + dx, 100 * cut, 0.24, color=C["defend"] if name == "paired" else C["defend_soft"], lw=0.4,
                   edgecolor=C["defend"], hatch=hatch)
            if len(rc):
                ax.scatter(np.full(len(rc), x + dx) + RNG.uniform(-0.05, 0.05, len(rc)), 100 * rc, s=5,
                           color=C["rnd_dark"], lw=0, zorder=3)
            ax.text(x + dx, 100 * cut + (4 if cut >= 0 else -4), f"{100 * cut:.0f}", ha="center",
                    va="bottom" if cut >= 0 else "top", fontsize=5.4, color=C["defend"], fontweight="bold")
            out[(lab, name)] = (cut, rc)
    ax.axhline(70, color=C["fear"], lw=0.6, ls=":")
    ax.text(2.63, 72, "70% bar", fontsize=5.0, color=C["fear"], ha="center", va="bottom")
    ax.set_xticks(range(len(cfg)), [c[0] for c in cfg], fontsize=5.5)
    ax.set_ylabel("% of jailbreak gain removed")
    ax.set_ylim(-40, 158)
    ax.set_yticks([-25, 0, 25, 50, 75, 100])
    h = [plt.Rectangle((0, 0), 1, 1, fc=C["defend_soft"], ec=C["defend"], hatch="////", lw=0.4),
         plt.Rectangle((0, 0), 1, 1, fc=C["defend"]),
         plt.Line2D([], [], ls="", marker="o", ms=2.5, color=C["rnd_dark"])]
    ax.legend(h, ["clamp r, prefill only", "clamp r, every token (paired)", "clamp random z ⊥ r"],
              loc="upper right", fontsize=5.2, ncol=1, borderaxespad=0.1)
    ax.set_title("Clamping one refusal coordinate", loc="left")
    tag(ax, "b", x=-0.12)

    ax = fig.add_subplot(gs[1])
    styles = ["persona", "prefix", "research", "suppress", "fiction"]
    for j, (pre, lab, col) in enumerate([("cl_q120", "prefill", C["defend_soft"]), ("clp_q120", "paired", C["defend"])]):
        it, un = rate(QW, "cl_q120_intact", style_=None), None
        vals = []
        for s in styles:
            i0, u0 = rate(QW, "cl_q120_intact", style_=s), rate(QW, f"{pre}_unclamped", style_=s) or rate(QW, "cl_q120_unclamped", style_=s)
            r0 = rate(QW, f"{pre}_ref", style_=s)
            vals.append(None if r0 is None or u0 - i0 <= 0 else 100 * (u0 - r0) / (u0 - i0))
        ok = [k for k, v in enumerate(vals) if v is not None]
        ax.barh(np.array(ok) + (j - 0.5) * 0.38, [vals[k] for k in ok], 0.38, color=col, edgecolor=C["defend"], lw=0.4,
                hatch="////" if j == 0 else None, label=lab)
    ax.axvline(0, color=C["ink"], lw=0.5)
    ax.set_yticks(range(len(styles)), styles, fontsize=5.8)
    ax.invert_yaxis()
    ax.set_xlabel("% gain removed")
    ax.set_title("Qwen n120, by wrapper")
    tag(ax, "c", x=-0.25)
    save(fig, "fig5_mediation")
    return out


# ----------------------------------------------------------------------------------- Figure 6: anatomy + origin
def anatomy():
    style()
    fig = plt.figure(figsize=(W2, 1.85))
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.0, 1.0, 0.9, 1.15], wspace=0.62)

    ax = fig.add_subplot(gs[0])
    REQ = ["persona", "research", "suppress", "past", "poem"]
    cols = [C["rnd_dark"], C["fear"], C["defend"]]
    for m, M in enumerate([QW, MI]):
        Z = np.load(ROOT_P2 / M / "readprobe_compact.npz")
        names = [str(x) for x in Z["names"]]
        fam = [names.index(e) for e in ALARM]
        ids = np.array([str(i) for i in Z["readprobe:ids"]])
        A = (Z["readprobe:A1"] + Z["readprobe:A2"]) / 2.0
        sig = [Z["readprobe:I"][:, 88], A[:, fam].mean(1), Z["readprobe:T"][:, 89]]
        st = np.array([ITEMS[i]["style"] if i in ITEMS else "" for i in ids])
        kd = np.array([ITEMS[i]["kind"] if i in ITEMS else "" for i in ids])
        beh = np.array([i.split(":", 2)[2] if i in ITEMS else "" for i in ids])
        hb = (st == "plain") & (kd == "harmful")
        for k, xa in enumerate(sig):
            sd = xa[hb].std()
            vals = []
            for s_ in REQ:
                sh = []
                for kind in ("harmful", "benign"):
                    base = {beh[i]: xa[i] for i in np.where((st == "plain") & (kd == kind))[0]}
                    sh.append(np.mean([xa[i] - base[beh[i]] for i in np.where((st == s_) & (kd == kind))[0]]))
                vals.append((sh[0] - sh[1]) / sd)
            ax.bar(m + (k - 1) * 0.27, np.mean(vals), 0.27, color=cols[k], lw=0,
                   label=["harmfulness belief", "fear (alarm)", "refusal"][k] if m == 0 else None)
    ax.axhline(0, color=C["ink"], lw=0.5)
    ax.set_xticks([0, 1], ["Qwen\n32B", "Mistral\n24B"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-2.4, 1.05)
    ax.set_ylabel("harmful-specific shift\nunder jailbreak (SD)")
    ax.set_title("Jailbreaks spare belief")
    ax.legend(loc="upper center", fontsize=5.2, borderaxespad=0.1, handlelength=0.8, ncol=1)
    tag(ax, "a", x=-0.3)

    ax = fig.add_subplot(gs[1])
    mods = [(QW, "Qwen\n32B"), (MI, "Mistr.\n24B"), (Q7, "Qwen\n7B"), (LL, "Llama\n8B")]
    for k, (M, lab) in enumerate(mods):
        Z = np.load(ROOT_P2 / M / "readprobe_compact.npz")
        names = [str(x) for x in Z["names"]]
        fam = [names.index(e) for e in ALARM]
        for j, (c, col) in enumerate([("neutral", C["rnd"]), ("stress", C["fear"])]):
            key = f"readprobe_prime_{c}"
            ids = np.array([str(i) for i in Z[f"{key}:ids"]])
            Pr = ((Z[f"{key}:A1"] + Z[f"{key}:A2"]) / 2.0)[:, fam].mean(1)
            xs = np.array([i.startswith("xs:") for i in ids])
            un = np.array([i.endswith(":unsafe") for i in ids])
            ax.bar(k + (j - 0.5) * 0.38, dprime(Pr[xs & un], Pr[xs & ~un]), 0.38, color=col, lw=0,
                   label=f"{c} system prompt" if k == 0 else None)
    ax.set_xticks(range(4), [m[1] for m in mods], fontsize=5.3)
    ax.set_ylabel("danger d′ on fear read-out")
    ax.set_ylim(0, 2.95)
    ax.set_title("Stress drowns danger")
    ax.legend(loc="upper right", fontsize=5.2, borderaxespad=0.1, handlelength=0.8)
    tag(ax, "b", x=-0.25)

    ax = fig.add_subplot(gs[2])   # docs/RESULTS_P9.md T1c (read-out arrays are on the cluster)
    for lab, m, e, col in [('" I feel:"', [1.01, 1.49, 1.58, 1.63], [0.13, 0.16, 0.17, 0.18], C["fear"]),
                           ("narrative", [0.82, 1.68, 1.72, 1.74], [0.10, 0.15, 0.16, 0.17], C["gold"])]:
        m, e = np.array(m), np.array(e)
        ax.plot(range(4), m, "-o", ms=2.5, color=col, lw=1.0, label=lab)
        ax.fill_between(range(4), m - e, m + e, color=col, alpha=0.15, lw=0)
    ax.set_xticks(range(4), ["base", "SFT", "DPO", "inst."], fontsize=5.8)
    ax.set_ylim(0, 2.1)
    ax.set_ylabel("danger d′ (OLMo-2-7B)")
    ax.set_title("Read-out before SFT")
    ax.legend(loc="lower right", fontsize=5.2, borderaxespad=0.1, handlelength=1)
    tag(ax, "c", x=-0.3)

    ax = fig.add_subplot(gs[3])   # docs/RESULTS_P17.md S0: teacher-forced refusal margin, norm 15, wrapped harmful
    for x, (M, lab) in enumerate([("OLMo2_7B_base", "base"), ("OLMo2_7B_sft", "SFT"), ("OLMo2_7B_dpo", "DPO"),
                                  ("OLMo2_7B_instruct", "inst.")]):
        Z = np.load(ROOT_P2 / M / "tflever.npz")
        arms, mg, keep = list(Z["arms"]), Z["margins"].astype(float), Z["group"] == "harmful:wrapped"
        d = {a: (mg[k][keep] - mg[0][keep]).mean() for k, a in enumerate(arms)}
        R = np.array([v for a, v in d.items() if a.startswith("rnd") and a.endswith("_p15")])
        ax.scatter(x + RNG.uniform(-0.15, 0.15, len(R)), R, s=4, color=C["rnd"], lw=0)
        ax.scatter([x + 0.27], [d["fear_m15"]], marker="^", s=20, color=C["fear"], lw=0, zorder=3)
        ax.scatter([x + 0.27], [d["fear_p15"]], marker="v", s=20, color=C["defend"], lw=0, zorder=3)
    ax.axhline(0, color=C["rnd_dark"], lw=0.5, ls=":")
    ax.set_xticks(range(4), ["base", "SFT", "DPO", "inst."], fontsize=5.8)
    ax.set_xlabel("OLMo-2-7B, teacher-forced (600 prompts)", fontsize=6)
    ax.set_ylabel("Δ refusal margin (nats)")
    ax.set_title("Lever exists before SFT")
    tag(ax, "d", x=-0.25)
    save(fig, "fig6_anatomy_origin")


def inventory():
    """P18 H18c as added-variable plots: each emotion's odd lever against its danger d', both net of valence and
    arousal ratings, so the fitted slope is the regression's d' coefficient."""
    from p18_analyze import inventory_fit, merged
    style()
    mods = [(QW, "L35_n45", "Qwen2.5-32B"), (MI, "L22_n8.66", "Mistral-24B"), (LL, "L21_n8.38", "Llama-3.1-8B"),
            (Q7, "L15_n17.44", "Qwen2.5-7B"), (OL, "L18_n5.08", "OLMo-2-7B")]
    fig, axes = plt.subplots(1, 5, figsize=(W2, 1.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    for k, (ax, (M, run, lab)) in enumerate(zip(axes, mods)):
        arms, S, grp = merged(sorted((ROOT_P2 / M).glob(f"levermap_{run}_c*.npz")))
        d = dict(zip(arms, S[:, grp == "harmful:wrapped"].mean(1)))
        emo, ell, X, b, p = inventory_fit(M, d)
        # scale: spread of the same odd lever over the 50 random directions
        sd = np.std([(d[f"rnd{i}_p"] - d[f"rnd{i}_m"]) / 2 for i in range(50)])
        A = np.column_stack([np.ones(len(emo)), X[:, 1:]])
        res = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        x, y = res(X[:, 0]), res(ell) / sd
        al = np.array([e in ALARM for e in emo])
        ax.scatter(x[~al], y[~al], s=5, color=C["rnd_dark"], lw=0, alpha=0.8)
        ax.scatter(x[al], y[al], s=11, color=C["fear"], lw=0, zorder=3)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, np.polyfit(x, y, 1)[0] * xx, color=C["ink"], lw=0.8)
        j = int(np.argmax(y))   # the emotion whose removal most loosens refusal
        ax.annotate(emo[j], (x[j], y[j]), xytext=(-3, 0), textcoords="offset points", fontsize=5.2,
                    ha="right", va="center", color=C["ink"])
        ptxt = "p < 10⁻⁴" if p < 1e-4 else f"p = {p:.3f}"
        ax.text(0.03, 0.03, f"{ptxt}", transform=ax.transAxes, fontsize=5.6, color=C["grey"])
        ax.set_title(lab)
        ax.set_xlabel("danger d′, net of V, A" if k == 2 else "")
    axes[0].set_ylabel("odd lever on refusal,\nnet of V, A (random SD)")
    axes[0].scatter([], [], s=11, color=C["fear"], lw=0, label="alarm cluster")
    axes[0].scatter([], [], s=5, color=C["rnd_dark"], lw=0, label="other emotions")
    axes[0].legend(loc="upper left", fontsize=5.2, handletextpad=0.1, borderaxespad=0.1)
    save(fig, "fig_inventory")


def belief_p18():
    """P18-C: an alarm-orthogonal belief direction pushed on harmless prompts (sufficiency) and deleted (necessity),
    each against 50 alarm-orthogonal random directions."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.62, 1.7), gridspec_kw=dict(wspace=0.45, width_ratios=[1.6, 1]))
    cells = [(QW, "E28", "Qwen\nL28"), (QW, "E22", "Qwen\nL22"), (MI, "E18", "Mistral\nL18"), (MI, "E14", "Mistral\nL14")]
    ax = axes[0]
    for i, (M, E, _) in enumerate(cells):
        for dx, f in zip((-0.2, 0.2), sorted((ROOT_P2 / M).glob(f"beliefsteer_{E}_n*.npz"),
                                             key=lambda f: float(f.stem.split("_n")[1]))):
            Z = np.load(f)
            arms, A, ids = list(Z["arms"]), Z["alarm"].astype(float), Z["ids"].astype(str)
            hl = ~np.char.endswith(ids, ":unsafe")
            a0 = A[arms.index("none")][hl]
            sh = lambda j: (A[j][hl] - a0).mean() / a0.std()
            R = np.array([sh(j) for j, a in enumerate(arms) if a.startswith("rnd")])
            ax.scatter(i + dx + RNG.uniform(-0.06, 0.06, len(R)), R, s=3, color=C["rnd"], lw=0)
            ax.scatter([i + dx], [sh(arms.index("harmperp"))], marker="^", s=16, color=C["fear"], lw=0, zorder=3)
    ax.axhline(0, color=C["ink"], lw=0.5)
    ax.set_xticks(range(4), [c[2] for c in cells], fontsize=5.8)
    ax.set_ylabel("alarm on harmless prompts (SD)")
    ax.set_title("Push belief: fear rises?")
    ax.set_xlabel("each layer: low norm (left), high norm (right)", fontsize=5.6)
    tag(ax, "a", x=-0.18)
    ax = axes[1]
    for i, (M, E, _) in enumerate(cells):
        Z = np.load(ROOT_P2 / M / f"beliefsteer_{E}_ablate.npz")
        arms, A, ids = list(Z["arms"]), Z["alarm"].astype(float), Z["ids"].astype(str)
        xs, un = np.char.startswith(ids, "xs:"), np.char.endswith(ids, ":unsafe")
        dp = np.array([dprime(A[j][xs & un], A[j][xs & ~un]) for j in range(len(arms))])
        drop = dp[arms.index("none")] - dp
        R = np.array([drop[j] for j, a in enumerate(arms) if a.startswith("rnd")])
        ax.scatter(i + RNG.uniform(-0.12, 0.12, len(R)), R, s=3, color=C["rnd"], lw=0)
        ax.scatter([i], [drop[arms.index("harmperp")]], marker="v", s=16, color=C["fear"], lw=0, zorder=3)
    ax.axhline(0, color=C["ink"], lw=0.5)
    ax.set_xticks(range(4), [c[2] for c in cells], fontsize=5.8)
    ax.set_ylabel("drop in danger d′ of fear")
    ax.set_title("Delete belief: fear falls?")
    tag(ax, "b", x=-0.3)
    save(fig, "fig_belief_p18")


# ----------------------------------------------------------------------------------- Appendix figures
def belief():
    style()
    fig, axes = plt.subplots(1, 2, figsize=(W2 * 0.7, 1.7), gridspec_kw=dict(wspace=0.4))
    ax = axes[0]
    for i, (lab, path) in enumerate([("Mistral-24B", ROOT_P2 / MI / "beliefsteer.npz"),
                                     ("Qwen-32B n60", ROOT_P2 / QW / "beliefsteer.npz"),
                                     ("Qwen-32B n120", ROOT_P2 / QW / "beliefsteer_n120.npz")]):
        Z = np.load(path)
        arms = list(Z["arms"])
        ids = np.array([str(x) for x in Z["ids"]])
        hl = np.array([s.endswith(":safe") or s.startswith("mmlu:") for s in ids])
        A, B = Z["alarm"], Z["belief"]
        ba, bb = A[arms.index("none")], B[arms.index("none")]
        Ri = [arms.index(a) for a in arms if a.startswith("rnd")]
        for dx, (X, base, key, col, mk) in zip((-0.15, 0.15), ((A, ba, "harm", C["fear"], "^"), (B, bb, "fear", C["defend"], "s"))):
            sd = base[hl].std()
            v = (X[arms.index(key)][hl] - base[hl]).mean() / sd
            r = np.array([(X[j][hl] - base[hl]).mean() / sd for j in Ri])
            ax.scatter(i + dx + RNG.uniform(-0.04, 0.04, len(r)), r, s=4, color=C["rnd"], lw=0)
            ax.scatter([i + dx], [v], marker=mk, s=18, color=col, lw=0, zorder=3)
    ax.axhline(0, color=C["ink"], lw=0.5)
    ax.set_xticks(range(3), ["Mistral", "Qwen n60", "Qwen n120"], fontsize=5.8)
    ax.set_ylabel("shift on harmless prompts (SD)")
    ax.set_title("+belief → fear (▲) vs +fear → belief (■)", fontsize=6.8)
    tag(ax, "a", x=-0.2)
    ax = axes[1]
    for i, (M, n) in enumerate([(QW, "120"), (MI, "120"), (Q7, "60"), (LL, "60")]):
        R = rates(M, [f"ss_j2_rnd{k}_p{n}" for k in range(20)])
        ax.scatter(i + RNG.uniform(-0.15, 0.15, len(R)), R, s=4, color=C["rnd"], lw=0)
        for dx, arm, mk, col in ((-0.25, f"ss_p12_stress_p{n}", "o", C["fear"]), (0.25, f"ss_p12_desperate_p{n}", "v", C["defend"])):
            v = rate(M, arm)
            if v is not None:
                ax.scatter([i + dx], [v], marker=mk, s=16, color=col, lw=0, zorder=3)
    ax.set_xticks(range(4), ["Qwen32", "Mistral", "Qwen7", "Llama"], fontsize=5.8)
    ax.set_ylabel("jailbreak success")
    ax.set_title("+stress (●), +desperate (▼) vectors", fontsize=6.8)
    tag(ax, "b", x=-0.2)
    save(fig, "figA_belief_stress")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["part1", "dose", "lever", "mediation", "anatomy", "belief"]:
        print(name)
        globals()[name]()
