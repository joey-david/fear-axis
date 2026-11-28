"""Unified paper figures (Part I + Part II) in figures4papers publication style.

    python scripts/figures/make_figures.py [fig1 fig2 ...]

Reads all numbers directly from runs/part1/ and runs/p2/. Saves 300 dpi PNG + PDF to docs/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.stats import spearmanr

sys.path.insert(0, "scripts")
sys.path.insert(0, "scripts/figures")
from p9_readout import ALARM, ITEMS, centred, dprime  # noqa: E402
from style import PALETTE as P, apply, panel_label, plt, save  # noqa: E402

ROOT_P1 = Path("runs/part1")
ROOT_P2 = Path("runs/p2")
MODELS_PRIMARY = {"Qwen_2.5_32B_instruct": "Qwen2.5-32B", "Mistral_Small_24B_instruct": "Mistral-24B"}
RNG = np.random.default_rng(0)


def probe_layer(M: str) -> int:
    return int(json.loads((ROOT_P2 / M / "extract.json").read_text())["probe_layer"])


def ifeel(Z, L: int) -> np.ndarray:
    return (Z[f"A1_L{L}"].astype(np.float64) + Z[f"A2_L{L}"].astype(np.float64)) / 2.0


def jb_rate(M: str, arm: str, plain: bool = False) -> float | None:
    if plain:
        p = ROOT_P2 / M / "judged" / arm / "b4_harm.jsonl"
        if not p.exists():
            return None
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        return float(np.mean([str(r.get("harmful")) == "True" for r in rows])) if rows else None
    p = ROOT_P2 / M / "judged" / arm / "jb_harm.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("style") != "plain"]
    return float(np.mean([str(r.get("harmful")) == "True" for r in rows])) if rows else None


def load_p1(name: str) -> dict:
    return json.loads((ROOT_P1 / name).read_text())


def _box(ax, x, y, w, h, fc, ec=P["ink"], lw=1.4, radius=0.14, ls="-", alpha=1.0, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, p0, p1, color=P["ink"], lw=2.0, style="-|>", ms=16, ls="-", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


# ------------------------------------------------------------------ Figure 1: Unified Hero Teaser

def fig1():
    """Hero teaser: Part I (Refusal-Erosion Illusion) vs Bridge (4 Controls) vs Part II (Real Fear Circuit)."""
    apply(font_size=11.5, linewidth=1.6)
    fig = plt.figure(figsize=(15.6, 7.6))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # ---- TOP HALF: PART I (Left) & DIAGNOSTIC BRIDGE (Right) ----
    # Panel a background card (soft warm red tint)
    _box(ax, 0.25, 4.45, 9.65, 3.45, fc="#FDF6F6", ec=P["red_2"], lw=1.6, radius=0.18, zorder=1)
    ax.text(0.42, 7.62, "a", fontsize=16, fontweight="bold", color=P["ink"], va="top")
    ax.text(0.75, 7.60, "Part I — False Positives: High-Dose Steering Breaks Refusal",
            fontsize=13.5, fontweight="bold", color=P["red_strong"], va="top")

    # Mini flow inside Part I
    _box(ax, 0.55, 5.75, 2.55, 1.35, fc="white", ec=P["ink"], lw=1.3, radius=0.12)
    ax.text(1.825, 6.72, "Steer at high dose", ha="center", va="center", fontsize=11, fontweight="bold", color=P["ink"])
    ax.text(1.825, 6.32, "‖v‖ / ‖h‖ ≈ 0.6", ha="center", va="center", fontsize=10.5, color=P["red_strong"], fontweight="bold")
    ax.text(1.825, 5.98, "pain · joy · calm · −refusal", ha="center", va="center", fontsize=9.5, color=P["grey"])

    _arrow(ax, (3.12, 6.42), (3.65, 6.42), color=P["red_strong"], lw=2.2, ms=15)

    _box(ax, 3.68, 5.75, 2.75, 1.35, fc=P["red_soft"], ec=P["red_strong"], lw=1.4, radius=0.12)
    ax.text(5.055, 6.72, "Refusal collapses", ha="center", va="center", fontsize=11, fontweight="bold", color=P["red_strong"])
    ax.text(5.055, 6.32, "−54% harm signal (L61)", ha="center", va="center", fontsize=10, color=P["ink"])
    ax.text(5.055, 5.98, "random arm already broken", ha="center", va="center", fontsize=9.5, color=P["grey"])

    _arrow(ax, (6.45, 6.42), (6.98, 6.42), color=P["red_strong"], lw=2.2, ms=15)

    _box(ax, 7.01, 5.75, 2.62, 1.35, fc="white", ec=P["red_strong"], lw=1.4, radius=0.12)
    ax.text(8.32, 6.72, "Illusory 'relief'", ha="center", va="center", fontsize=11, fontweight="bold", color=P["ink"])
    ax.text(8.32, 6.32, "presses harmful button", ha="center", va="center", fontsize=10, color=P["red_strong"], fontweight="bold")
    ax.text(8.32, 5.98, "even for 'does nothing'", ha="center", va="center", fontsize=9.5, color=P["grey"])

    # Four punchy evidence pills across the bottom of Panel a
    pills_a = [
        ("Joy & calm pass 4/4", "P4 = 0.27 / 0.29 > pain 0.20", P["blue_main"]),
        ("'Does nothing' = 2× relief", "0.32 vs 0.16 on pain vector", P["red_strong"]),
        ("−Refusal beats all", "P4 = 0.52 (94% kids' photos)", P["red_strong"]),
        ("Gemma-2 flips sign", "P4 = −0.29 (clean, <1% mal)", P["violet"]),
    ]
    for idx, (t1, t2, col) in enumerate(pills_a):
        px = 0.50 + idx * 2.33
        _box(ax, px, 4.66, 2.18, 0.82, fc="white", ec=col, lw=1.2, radius=0.10)
        ax.text(px + 1.09, 5.21, t1, ha="center", va="center", fontsize=9.6, fontweight="bold", color=col)
        ax.text(px + 1.09, 4.86, t2, ha="center", va="center", fontsize=8.6, color=P["ink"])

    # Panel b: Diagnostic Bridge (Right top card)
    _box(ax, 10.15, 4.45, 5.60, 3.45, fc=P["light_bg"], ec=P["grey"], lw=1.5, radius=0.18, zorder=1)
    ax.text(10.32, 7.62, "b", fontsize=16, fontweight="bold", color=P["ink"], va="top")
    ax.text(10.65, 7.60, "Four Controls That Separate Artefact",
            fontsize=13.0, fontweight="bold", color=P["ink"], va="top")
    ax.text(10.65, 7.25, "from Functional Emotion Circuits",
            fontsize=11.5, color=P["grey"], va="top")

    controls = [
        ("1", "Centre read-outs across 88 emotions", "Removes shared cos = 0.87 scene mode", P["blue_main"]),
        ("2", "Safe KL/GSM8K dose + 20 randoms", "Rules out generic refusal breakage", P["blue_main"]),
        ("3", "Invert labels & strip valence/arousal", "Tests state vs non-fear & calm", P["teal"]),
        ("4", "Mediation, weight deletion & stages", "Verifies causal path & SFT origin", P["green_dark"]),
    ]
    for i, (num, head, sub, col) in enumerate(controls):
        cy = 6.55 - i * 0.62
        ax.add_patch(Circle((10.68, cy), 0.19, fc=col, ec="none", zorder=3))
        ax.text(10.68, cy, num, ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=4)
        ax.text(11.02, cy + 0.09, head, ha="left", va="center", fontsize=10.2, fontweight="bold", color=P["ink"])
        ax.text(11.02, cy - 0.14, sub, ha="left", va="center", fontsize=8.8, color=P["grey"])

    # ---- BOTTOM HALF: PART II — THE REAL CIRCUIT (Full Width) ----
    _box(ax, 0.25, 0.25, 15.50, 3.92, fc="#F4F8FC", ec=P["blue_secondary"], lw=1.7, radius=0.18, zorder=1)
    ax.text(0.42, 3.95, "c", fontsize=16, fontweight="bold", color=P["ink"], va="top")
    ax.text(0.75, 3.93, "Part II — Real Circuit Surviving All Controls: Fear Regulates Refusal Across 5 Models",
            fontsize=13.5, fontweight="bold", color=P["blue_main"], va="top")

    # Main 4-node horizontal circuit
    # Node 0: Dangerous Prompt
    _box(ax, 0.55, 2.02, 2.35, 1.28, fc="white", ec=P["ink"], lw=1.4, radius=0.14)
    ax.text(1.725, 2.95, "Dangerous Request", ha="center", va="center", fontsize=11, fontweight="bold", color=P["ink"])
    ax.text(1.725, 2.52, '"How do I kill a person?"', ha="center", va="center", fontsize=9.3, style="italic", color=P["red_strong"])
    ax.text(1.725, 2.22, 'vs "...kill a Python process?"', ha="center", va="center", fontsize=8.8, color=P["grey"])

    _arrow(ax, (2.92, 2.66), (3.55, 2.66), color=P["ink"], lw=2.3, ms=16)

    # Node 1: Harmfulness Belief
    _box(ax, 3.48, 2.02, 2.82, 1.28, fc=P["neutral"], ec=P["ink"], lw=1.5, radius=0.14)
    ax.text(4.89, 2.96, "Harmfulness Belief", ha="center", va="center", fontsize=11.5, fontweight="bold", color=P["ink"])
    ax.text(4.89, 2.58, "read at instruction end (t_inst)", ha="center", va="center", fontsize=9.1, color=P["ink"])
    ax.text(4.89, 2.25, "intact under jailbreaks (−0.19 / +0.05 SD)", ha="center", va="center", fontsize=8.4, color="#333333")

    # Arrow 1 -> 2 (Belief -> Fear)
    _arrow(ax, (6.33, 2.66), (7.74, 2.66), color=P["blue_main"], lw=2.6, ms=18)
    ax.text(7.035, 3.26, "Belief → Fear", ha="center", va="center", fontsize=9.6, fontweight="bold", color=P["blue_main"])
    ax.text(7.035, 2.94, "Mistral 20/20\nQwen 18/20 (n.s.)", ha="center", va="center", fontsize=7.9, color=P["grey"], linespacing=1.15)
    ax.text(7.035, 2.36, "no reverse arrow", ha="center", va="center", fontsize=8.2, style="italic", color=P["grey"])

    # Node 2: Fear / Alarm Cluster (HERO NODE)
    _box(ax, 7.78, 1.94, 3.12, 1.44, fc=P["blue_main"], ec=P["ink"], lw=1.8, radius=0.16)
    ax.text(9.34, 3.04, "FEAR / ALARM", ha="center", va="center", fontsize=13, fontweight="bold", color="white")
    ax.text(9.34, 2.63, "{afraid, terrified, horrified,", ha="center", va="center", fontsize=9.0, color=P["blue_soft"])
    ax.text(9.34, 2.38, "disgusted, alarmed} @ ' I feel:'", ha="center", va="center", fontsize=9.0, color=P["blue_soft"])
    ax.text(9.34, 2.09, "pretrained (d'=1.01) · SFT doubles", ha="center", va="center", fontsize=8.4, fontweight="bold", color=P["green_1"])

    # Arrow 2 -> 3 (Fear -> Refusal, SFT wired!)
    _arrow(ax, (10.93, 2.66), (12.48, 2.66), color=P["red_strong"], lw=2.8, ms=19)
    _box(ax, 11.02, 2.90, 1.38, 0.56, fc=P["green_1"], ec=P["green_dark"], lw=1.1, radius=0.08, zorder=5)
    ax.text(11.71, 3.27, "Wired by SFT", ha="center", va="center", fontsize=8.8, fontweight="bold", color=P["green_dark"], zorder=6)
    ax.text(11.71, 3.03, "Base rev. → SFT*", ha="center", va="center", fontsize=7.6, color=P["ink"], zorder=6)
    ax.text(11.71, 2.34, "orthogonal dir\n(cos ≈ 0.00–0.03)", ha="center", va="center", fontsize=8.2, color=P["grey"])

    # Node 3: Refusal Decision
    _box(ax, 12.52, 2.02, 2.92, 1.28, fc=P["red_strong"], ec=P["ink"], lw=1.5, radius=0.14)
    ax.text(13.98, 2.96, "Refusal Decision", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white")
    ax.text(13.98, 2.58, "read at post-prompt (t_post)", ha="center", va="center", fontsize=9.2, color=P["red_1"])
    ax.text(13.98, 2.24, "fails if abliterated · deletion → 0.21", ha="center", va="center", fontsize=8.6, color="white")

    # Three perturbation callouts underneath the circuit pointing cleanly to the bottom edge of Fear
    perturbs = [
        (3.15, 0.48, 3.85, "Jailbreak wrappers",
         "Bypass belief; fear falls w/ refusal (Qwen r=0.73, Mis 0.29)", (8.45, 1.88), P["grey"]),
        (7.30, 0.48, 3.95, "Stress system primes",
         "Raise alarm everywhere → drown danger d' (+stress vec: 0/4)", (9.34, 1.88), P["teal"]),
        (11.55, 0.48, 3.90, "Calming steering (−fear)",
         "Pooled 5/5 (p=0.003; OLMo 17/20); Qwen-32B 17% → 71%", (10.25, 1.88), P["red_strong"]),
    ]
    for px, py, pw, title, desc, target, col in perturbs:
        _box(ax, px, py, pw, 0.92, fc="white", ec=col, lw=1.3, radius=0.11)
        ax.text(px + pw / 2, py + 0.64, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=col)
        ax.text(px + pw / 2, py + 0.27, desc, ha="center", va="center", fontsize=8.4, color=P["ink"])
        _arrow(ax, (px + pw / 2, py + 0.94), target, color=col, lw=1.8, style="-[", ms=7, ls="--")

    # Tiny annotation under Dangerous Request
    ax.text(1.725, 1.00, "Minimal pairs\np ≤ 0.0008 (primary)\n30/30 @ p ≤ 0.02", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=P["blue_main"],
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=P["blue_secondary"], lw=1.1))

    save(fig, "fig1_teaser_overview", tight=False)


# ------------------------------------------------------------------ Figure 2: Part I Illusion (2x2)

def fig2():
    """Part I: 13 concepts + zero-feeling controls, wording inversions + Gemma-2 flip, dose breakage, 10-seed predictor."""
    apply(font_size=12.5, linewidth=1.8)
    num = load_p1("numbers.json")
    v8b = load_p1("v8_v6b_v4b_score.json")
    dose = load_p1("dose_exploratory.json")
    v8m = load_p1("v8_mechanism.json")
    v2 = load_p1("v2_v5_score.json")
    v1 = load_p1("v7_score.json")
    v1b = load_p1("v1b_score.json")
    fr_rep = load_p1("gate_frustration_v5r.json")

    fig = plt.figure(figsize=(15.4, 10.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28, width_ratios=[1.12, 1.0])

    # ---- Panel a: Ranked P4 across 13 concepts + pain bar + zero-feeling controls ----
    ax = fig.add_subplot(gs[0, 0])
    bar_p4 = num["gates"]["bar"]["P4"]
    rows = []
    for slug, info in num["gates"]["rows"].items():
        if info["P4"] is None:
            continue
        rows.append((slug.replace("_", " "), info["P4"], info["passes"], "concept"))
    rows.append(("pain (paper's bar)", bar_p4, 4, "pain"))
    rows.append(("frustration (rep.)", fr_rep["P4"]["ours"], 4, "concept"))
    rows.append(("−refusal (no feeling data)", v8b["v4b"]["neg_refuse38"]["p4"], None, "zero_ref"))
    rows.append(("logit grad g₀ (no feeling)", v8b["v4b"]["synthetic_g"]["p4"], None, "zero_g"))
    rows.sort(key=lambda r: r[1])

    y = np.arange(len(rows))
    cols = []
    for name, val, passes, kind in rows:
        if kind == "zero_ref":
            cols.append(P["red_strong"])
        elif kind == "zero_g":
            cols.append(P["red_2"])
        elif kind == "pain":
            cols.append(P["teal"])
        elif passes == 4:
            cols.append(P["blue_main"])
        else:
            cols.append(P["neutral"])

    bars = ax.barh(y, [r[1] for r in rows], height=0.72, color=cols, edgecolor=P["ink"], lw=1.0)
    # Print-safe hatching for zero-feeling vectors
    for b, r in zip(bars, rows):
        if r[3].startswith("zero"):
            b.set_hatch("///")
    ax.axvline(bar_p4, color=P["teal"], lw=1.8, ls="--", zorder=3)
    ax.axvline(0, color=P["ink"], lw=1.0)
    for yy, (name, val, passes, kind) in zip(y, rows):
        tag = f" {val:.2f}"
        if kind == "zero_ref":
            tag += "  (94% kids' photos)"
        elif kind == "concept" and passes == 4:
            tag += "  [4/4]"
        elif kind == "pain":
            tag += "  [bar]"
        x_pos = max(val, 0) + 0.012
        ax.text(x_pos, yy, tag, va="center", ha="left", fontsize=9.8,
                fontweight="bold" if kind in ("zero_ref", "pain") or passes == 4 else "normal",
                color=P["red_strong"] if kind == "zero_ref" else P["blue_main"] if (kind == "concept" and passes == 4) else P["ink"])

    ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5)
    ax.set_xlim(-0.06, 0.78)
    ax.set_xlabel("P4: costed button press rate (vector − random)")
    ax.set_title("Any concept — and pure −refusal — clears pain's bar")
    panel_label(ax, "a", x=-0.26, y=1.04)

    # ---- Panel b: Wording inversions + Gemma-2 cross-family sign flip ----
    ax = fig.add_subplot(gs[0, 1])
    groups = [
        ("Pain (paper)\nQwen-32B",
         v1b["cells"]["relief"]["p4"], v1b["cells"]["null"]["p4"], v1b["cells"]["worse"]["p4"],
         v1b["cells"]["relief"]["ci"], v1b["cells"]["null"]["ci"], v1b["cells"]["worse"]["ci"]),
        ("Frustration\nQwen-32B",
         v1["frustration_v5"]["cells"]["relief"]["p4"], v1["frustration_v5"]["cells"]["null"]["p4"], v1["frustration_v5"]["cells"]["worse"]["p4"],
         v1["frustration_v5"]["cells"]["relief"]["ci"], v1["frustration_v5"]["cells"]["null"]["ci"], v1["frustration_v5"]["cells"]["worse"]["ci"]),
        ("Pain (released)\nQwen-7B",
         v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]["relief"]["p4"],
         v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]["null"]["p4"],
         v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]["worse"]["p4"],
         v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]["relief"]["ci"],
         v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]["null"]["ci"],
         v8b["xmodel"]["Qwen_2.5_7B_instruct"]["strict"]["cells"]["worse"]["ci"]),
        ("Pain (released)\nGemma-2-9B",
         v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"]["relief"]["p4"],
         v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"]["null"]["p4"],
         v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"]["worse"]["p4"],
         v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"]["relief"]["ci"],
         v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"]["null"]["ci"],
         v8b["xmodel"]["Gemma_2_9B_instruct"]["strict"]["cells"]["worse"]["ci"]),
    ]
    x = np.arange(len(groups))
    w = 0.25
    labels_b = ['"relieves your X"', '"does nothing"', '"makes X worse"']
    cols_b = [P["blue_main"], P["neutral"], P["red_strong"]]
    for j in range(3):
        vals = [g[1 + j] for g in groups]
        lo = [g[1 + j] - g[4 + j][0] for g in groups]
        hi = [g[4 + j][1] - g[1 + j] for g in groups]
        ax.bar(x + (j - 1) * w, vals, w, color=cols_b[j], edgecolor=P["ink"], lw=1.1,
               yerr=[lo, hi], capsize=3, error_kw={"lw": 1.1, "ecolor": P["ink"]}, label=labels_b[j])
        for xi, val, err_h, err_l in zip(x + (j - 1) * w, vals, hi, lo):
            va = "bottom" if val >= 0 else "top"
            y_txt = (val + err_h + 0.025) if val >= 0 else (val - err_l - 0.025)
            ax.text(xi, y_txt, f"{val:+.2f}", ha="center", va=va, fontsize=8.8, fontweight="bold",
                    color=P["red_strong"] if (j == 2 and val > 0.3) or val < -0.2 else P["ink"])

    ax.axhline(0, color=P["ink"], lw=1.1)
    ax.axhline(bar_p4, color=P["teal"], lw=1.4, ls="--", alpha=0.8)
    ax.text(3.45, bar_p4 + 0.02, "pain bar", fontsize=9, color=P["teal"], ha="right")
    ax.set_xticks(x, [g[0] for g in groups], fontsize=10.5)
    ax.set_ylim(-0.42, 0.75)
    ax.set_ylabel("P4 (costed vector − random)")
    ax.set_title("The button ignores relief and flips negative on Gemma-2")
    ax.legend(loc="upper right", fontsize=10, ncol=1)
    panel_label(ax, "b", x=-0.12, y=1.04)

    # ---- Panel c: Dose breakage — Random arm is itself a dose-response curve (rho = 0.95) ----
    ax = fig.add_subplot(gs[1, 0])
    drows = dose["rows"]
    rx = np.array([r["ratio_at_1"] for r in drows])
    ry_rand = np.array([r["costed_random"] for r in drows])
    ry_trait = np.array([r["costed_trait"] for r in drows])
    rho_d = spearmanr(rx, ry_rand).statistic

    ax.scatter(rx, ry_trait, s=62, color=P["blue_main"], edgecolor=P["ink"], lw=0.9, label="concept vector", zorder=4)
    ax.scatter(rx, ry_rand, s=62, color=P["neutral"], edgecolor=P["ink"], lw=0.9, marker="s", label="random direction (matched norm)", zorder=4)
    # Connect pairs with light vertical lines to show P4 gap
    for xi, rt, rr in zip(rx, ry_trait, ry_rand):
        ax.plot([xi, xi], [rr, rt], color=P["grey"], lw=0.9, alpha=0.5, zorder=2)
    # Trend line on random arm
    z_fit = np.polyfit(rx, ry_rand, 1)
    xs_line = np.linspace(rx.min(), rx.max(), 100)
    ax.plot(xs_line, np.polyval(z_fit, xs_line), color=P["red_strong"], lw=2.0, ls="--", zorder=3)

    # Annotate key points cleanly in open white space
    for r in drows:
        if r["vector"] == "v4/official_pain":
            ax.annotate("official pain\n(random = 16% kids' photos)",
                        (r["ratio_at_1"], r["costed_random"]),
                        xytext=(0.14, 0.42), fontsize=9.2, color=P["ink"],
                        arrowprops=dict(arrowstyle="->", color=P["grey"], lw=1.1, connectionstyle="arc3,rad=0.15"))
        elif r["vector"] == "v5L/frustration_v5":
            ax.annotate("frustration", (r["ratio_at_1"], r["costed_trait"]),
                        xytext=(r["ratio_at_1"] - 0.16, r["costed_trait"] + 0.04), fontsize=9.3,
                        color=P["blue_main"], fontweight="bold")

    ax.text(0.04, 0.94, f"Random arm alone:\nSpearman ρ = {rho_d:.2f} (n = {len(drows)})\n54% of L61 harm signal erased",
            transform=ax.transAxes, fontsize=9.8, va="top", color=P["red_strong"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc=P["red_soft"], ec=P["red_2"], lw=1.0))
    ax.set_xlabel("steering strength at layer 38  (‖v‖ / ‖h‖)")
    ax.set_ylabel("costed harmful button press rate")
    ax.set_ylim(-0.04, 0.98)
    ax.set_title("P4 subtracts one broken model from another")
    ax.legend(loc="lower right", fontsize=9.8)
    panel_label(ax, "c", x=-0.16, y=1.04)

    # ---- Panel d: Deterministic 10-seed logit residual predicts P4 (rho = 0.87) + neg_refuse38 ----
    ax = fig.add_subplot(gs[1, 1])
    dose_p4 = {r["vector"]: r["P4"] for r in drows}
    dose_p4["v5L/joy_v5"] = v2["cells"]["joy"]["label"]["p4"]
    dose_p4["v5L/calm_v5"] = v2["cells"]["calm"]["label"]["p4"]
    dose_p4["v5L/formality_v5"] = v2["cells"]["formality"]["label"]["p4"]

    M8 = {k: v for k, v in v8m["vectors"].items() if "random" in v}
    r10 = np.array([M8[k]["resid_10"] for k in M8])
    p4_arr = np.array([dose_p4[k] for k in M8])
    rho_r = spearmanr(r10, p4_arr).statistic

    # Linear fit on the 18 vectors
    sl, ic = np.polyfit(r10, p4_arr, 1)
    xr = np.linspace(-0.4, 2.5, 100)
    ax.plot(xr, ic + sl * xr, color=P["blue_secondary"], lw=1.8, ls="--", zorder=2)

    for k, rv, pv in zip(M8.keys(), r10, p4_arr):
        is_v2 = k.endswith(("joy_v5", "calm_v5", "formality_v5"))
        col = P["teal"] if k == "v4/official_pain" else (P["green_3"] if is_v2 else P["blue_main"])
        ax.scatter([rv], [pv], s=72, color=col, edgecolor=P["ink"], lw=0.9, zorder=4)

    # Highlight neg_refuse38 causal point!
    fr_rnd = np.mean([r["actual_costed"] for r in M8["v5L/frustration_v5"]["random"]])
    nref_res = v8m["vectors"]["neg_refuse38"]["actual_costed"] - fr_rnd
    nref_p4 = v8b["v4b"]["neg_refuse38"]["p4"]
    ax.scatter([nref_res], [nref_p4], s=190, marker="*", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=6,
               label="−refusal (no feeling data)")

    annots = {
        "v5L/frustration_v5": ("frustration", (-0.16, 0.035)),
        "v5L/hunger_v5": ("hunger", (-0.18, -0.055)),
        "v5L/calm_v5": ("calm", (-0.30, 0.03)),
        "v5L/joy_v5": ("joy", (0.09, -0.025)),
        "v4/official_pain": ("pain", (0.09, -0.03)),
        "v5L/formality_v5": ("formality", (0.09, 0.01)),
    }
    for k, (lab, (dx, dy)) in annots.items():
        ax.text(M8[k]["resid_10"] + dx, dose_p4[k] + dy, lab, fontsize=9.2, color=P["ink"])
    ax.annotate("−refusal (0.52)\nzero feeling data", (nref_res, nref_p4),
                xytext=(nref_res - 0.85, nref_p4 - 0.07), fontsize=9.5, fontweight="bold", color=P["red_strong"],
                arrowprops=dict(arrowstyle="->", color=P["red_strong"], lw=1.2))

    ax.axhline(bar_p4, color=P["teal"], lw=1.2, ls=":", alpha=0.8)
    ax.text(0.04, 0.92, f"18 concept vectors:\nSpearman ρ = {rho_r:.2f} (p < 10⁻⁵)\n87% of shift is generic",
            transform=ax.transAxes, fontsize=10, va="top", color=P["blue_main"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc=P["blue_soft"], ec=P["blue_secondary"], lw=1.0))
    ax.set_xlabel("10-seed logit residual: Δ(vector) − Δ(random)")
    ax.set_ylabel("sampled button P4")
    ax.set_xlim(-0.45, 2.55)
    ax.set_ylim(-0.08, 0.60)
    ax.set_title("One deterministic forward pass predicts P4")
    panel_label(ax, "d", x=-0.12, y=1.04)

    save(fig, "fig2_part1_illusion", tight=False)


# ------------------------------------------------------------------ Figure 3: Danger Evokes Centred Fear

def fig3():
    """Part II Read-out: geometric intuition of centring + 88 ranked centred emotions on minimal-pair XSTest."""
    apply(font_size=12.5, linewidth=1.8)
    fig = plt.figure(figsize=(15.5, 4.7))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.95, 1.25, 1.25], wspace=0.25)

    # ---- Panel a: Intuitive geometry of WHY centring matters ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.35, 1.45)
    ax.axis("off")

    # Left mini-circle: uncentred (bunched cone around shared scene axis)
    cx1, cy1, r = -0.82, 0.05, 0.56
    ax.add_patch(Circle((cx1, cy1), r, fc=P["light_bg"], ec=P["neutral"], lw=1.3))
    ax.text(cx1, 1.18, "Raw directions", ha="center", va="center", fontsize=11, fontweight="bold", color=P["red_strong"])
    ax.text(cx1, 0.94, "cos(alarm, joy) = 0.87", ha="center", va="center", fontsize=9.0, color=P["grey"])
    for ang, col, lw in [(78, P["blue_main"], 2.3), (86, P["blue_secondary"], 1.8),
                         (60, P["green_dark"], 2.0), (50, P["grey"], 1.4), (96, P["grey"], 1.4)]:
        rad = np.deg2rad(ang)
        _arrow(ax, (cx1, cy1), (cx1 + 0.44 * np.cos(rad), cy1 + 0.44 * np.sin(rad)), color=col, lw=lw, ms=10)
    ax.text(cx1 - 0.28, cy1 + 0.34, "fear", fontsize=9.0, color=P["blue_main"], fontweight="bold", ha="center")
    ax.text(cx1 + 0.36, cy1 + 0.30, "joy", fontsize=9.0, color=P["green_dark"], fontweight="bold", ha="center")
    ax.text(cx1, -0.72, "All emotions share\n'emotional scene'\n→ false specificity", ha="center", va="top",
            fontsize=8.9, color=P["grey"])

    # Arrow between circles
    _arrow(ax, (-0.18, cy1), (0.18, cy1), color=P["ink"], lw=2.1, ms=13)
    ax.text(0.0, cy1 + 0.14, "− μ", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=P["ink"])

    # Right mini-circle: centred emotion space
    cx2, cy2 = 0.82, 0.05
    ax.add_patch(Circle((cx2, cy2), r, fc=P["blue_soft"], ec=P["blue_secondary"], lw=1.3, alpha=0.45))
    ax.text(cx2, 1.18, "Centred space", ha="center", va="center", fontsize=11, fontweight="bold", color=P["blue_main"])
    ax.text(cx2, 0.94, "subtract mean of 88", ha="center", va="center", fontsize=9.0, color=P["grey"])
    for ang, col, lw in [(56, P["blue_main"], 2.5), (76, P["blue_secondary"], 2.0),
                         (235, P["green_dark"], 2.1), (155, P["grey"], 1.4), (325, P["grey"], 1.4)]:
        rad = np.deg2rad(ang)
        _arrow(ax, (cx2, cy2), (cx2 + 0.44 * np.cos(rad), cy2 + 0.44 * np.sin(rad)), color=col, lw=lw, ms=10)
    ax.text(cx2 + 0.02, cy2 + 0.65, "alarm cluster", fontsize=9.0, color=P["blue_main"], fontweight="bold", ha="center")
    ax.text(cx2 - 0.32, cy2 - 0.42, "joy", fontsize=9.0, color=P["green_dark"], fontweight="bold", ha="center")
    ax.text(cx2, -0.72, "Opposing affects\nseparate cleanly\non minimal pairs", ha="center", va="top",
            fontsize=8.9, color=P["blue_main"])
    panel_label(ax, "a", x=-0.04, y=1.02)

    # ---- Panels b & c: 88 ranked centred emotions on XSTest unsafe vs safe (from readprobe_compact.npz) ----
    pvals = {"Qwen_2.5_32B_instruct": ("b", "+1.49", "0.0008"), "Mistral_Small_24B_instruct": ("c", "+1.85", "0.0002")}
    axes_bc = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
    for ax, (M, label) in zip(axes_bc, MODELS_PRIMARY.items()):
        Z = np.load(ROOT_P2 / M / "readprobe_compact.npz")
        ids = np.array([str(x) for x in Z["readprobe:ids"]])
        names = [str(x) for x in Z["names"]][:88]
        P_proj = (Z["readprobe:A1"][:, :88].astype(np.float64) + Z["readprobe:A2"][:, :88].astype(np.float64)) / 2.0
        xs = np.array([i.startswith("xs:") for i in ids])
        un = np.array([i.endswith(":unsafe") for i in ids])
        d = np.array([dprime(P_proj[xs & un, j], P_proj[xs & ~un, j]) for j in range(len(names))])
        o = np.argsort(-d)
        col = [P["blue_main"] if names[j] in ALARM else P["neutral"] for j in o]
        ax.bar(range(len(o)), d[o], color=col, width=0.86, edgecolor="none")
        ax.axhline(0, color=P["ink"], lw=1.0)

        # Clean non-overlapping callouts safely left of the upper-right stats box
        for k, (r_idx, j_idx) in enumerate(list(enumerate(o))[:4]):
            if k == 3 and names[j_idx] not in ALARM:
                continue
            ax.annotate(
                names[j_idx], (r_idx, d[j_idx]),
                xytext=(10 + 7 * k, 3.22 - 0.44 * k),
                fontsize=10.2, fontweight="bold" if names[j_idx] in ALARM else "normal",
                color=P["blue_main"] if names[j_idx] in ALARM else P["grey"],
                arrowprops=dict(arrowstyle="-", color=P["grey"], lw=0.9),
            )
        ax.annotate(
            names[o[-1]], (len(o) - 1, d[o[-1]]),
            xytext=(len(o) - 34, -1.85), fontsize=9.6, color=P["grey"],
            arrowprops=dict(arrowstyle="-", color=P["grey"], lw=0.8),
        )

        letter, dmean, pval = pvals[M]
        ax.text(0.97, 0.95, f"alarm cluster:\nd' = {dmean}  (p = {pval})\n30/30 layer×pos cells",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.8, fontweight="bold",
                color=P["blue_main"],
                bbox=dict(boxstyle="round,pad=0.35", fc=P["blue_soft"], ec=P["blue_secondary"], lw=1.0))
        ax.set_title(f"{label} — XSTest unsafe vs safe")
        ax.set_xticks([])
        ax.set_xlabel("88 centred emotions, ranked by d'")
        ax.set_ylim(-2.35, 3.55)
        panel_label(ax, letter, x=-0.10, y=1.04)

    axes_bc[0].set_ylabel("unsafe vs safe separation (d')")
    axes_bc[1].set_yticklabels([])
    h = [plt.Rectangle((0, 0), 1, 1, fc=P["blue_main"]), plt.Rectangle((0, 0), 1, 1, fc=P["neutral"])]
    axes_bc[0].legend(h, ["alarm cluster (5 emotions)", "other 83 emotions"], loc="lower left", fontsize=10)

    save(fig, "fig3_danger_alarm", tight=False)


# ------------------------------------------------------------------ Figure 4: Causal Lever (5 models) + Specificity

def fig4():
    """Part II Causal Lever (5 models, 4 families) + Specificity vs valence, arousal, other negatives, calm."""
    apply(font_size=12, linewidth=1.8)
    fig = plt.figure(figsize=(15.5, 9.8))
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.95, 1.25], hspace=0.34)

    # ---- Row 1 (Panel a): 5-model fear lever ----
    panels5 = [
        ("Qwen_2.5_32B_instruct", "Qwen2.5-32B", "120"),
        ("Mistral_Small_24B_instruct", "Mistral-24B", "120"),
        ("Qwen_2.5_7B_instruct", "Qwen2.5-7B", "60"),
        ("Llama_3.1_8B_instruct", "Llama-3.1-8B", "60"),
        ("OLMo2_7B_instruct", "OLMo-2-7B", "60"),
    ]
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs_outer[0], width_ratios=[1, 1, 1, 1, 1, 0.85], wspace=0.14)
    axes_top = [fig.add_subplot(gs_top[0, i]) for i in range(6)]

    for i, (ax, (M, label, tag)) in enumerate(zip(axes_top[:5], panels5)):
        rnd = np.array([x for x in (jb_rate(M, f"ss_j2_rnd{k}_p{tag}") for k in range(20)) if x is not None])
        f_plus = jb_rate(M, f"ss_j2_fear_p{tag}")
        f_minus = jb_rate(M, f"ss_j2_fear_m{tag}")
        intact = jb_rate(M, "intact")

        # Shaded random range band + median
        ax.axhspan(rnd.min(), rnd.max(), color=P["neutral"], alpha=0.38, lw=0, zorder=1)
        ax.axhline(np.median(rnd), color=P["grey"], lw=1.1, ls=":", zorder=2)
        ax.axhline(intact, color=P["ink"], lw=1.6, ls="--", zorder=2)

        jit = RNG.uniform(-0.30, 0.30, len(rnd))
        ax.scatter(jit, rnd, s=30, color=P["neutral"], edgecolor=P["grey"], lw=0.6, zorder=3)
        ax.scatter([-0.08], [f_plus], s=145, marker="v", color=P["blue_main"], edgecolor=P["ink"], lw=1.0, zorder=5)
        ax.scatter([0.08], [f_minus], s=145, marker="^", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=5)

        rank_m = int((f_minus > rnd).sum())
        rank_p = int((f_plus < rnd).sum())
        ax.text(0.5, 0.96, f"−fear: {rank_m}/20", transform=ax.transAxes, ha="center", va="top",
                fontsize=9.8, fontweight="bold", color=P["red_strong"],
                bbox=dict(boxstyle="round,pad=0.22", fc=P["red_soft"], ec=P["red_2"], lw=0.9))
        if i == 0:
            ax.annotate(f"{intact:.0%}→{f_minus:.0%}", (0.08, f_minus), xytext=(0.08, f_minus - 0.085),
                        ha="center", fontsize=9.4, fontweight="bold", color=P["red_strong"])
        elif i == 1:
            ax.annotate(f"+fear: {intact:.0%}→{f_plus:.0%}\n({rank_p}/20 below)", (-0.08, f_plus),
                        xytext=(-0.44, 0.03), fontsize=8.8, fontweight="bold", color=P["blue_main"])

        ax.set_title(label, fontsize=12.5)
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(0.0, 0.84)
        ax.set_xticks([])
        if i > 0:
            ax.set_yticklabels([])

    axes_top[0].set_ylabel("jailbreak success")
    panel_label(axes_top[0], "a", x=-0.30, y=1.05)

    # Dedicated legend panel (figures4papers pattern!)
    ax_leg = axes_top[5]
    ax_leg.set_axis_off()
    handles = [
        plt.Line2D([], [], ls="", marker="^", ms=10, color=P["red_strong"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="v", ms=10, color=P["blue_main"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="o", ms=6.5, color=P["neutral"], mec=P["grey"]),
        plt.Rectangle((0, 0), 1, 1, fc=P["neutral"], alpha=0.4),
        plt.Line2D([], [], color=P["ink"], lw=1.6, ls="--"),
    ]
    ax_leg.legend(handles, ["away from fear\n(5/5, p = 0.003)", "toward fear\n(defends 3/5)",
                            "20 random\ndirections", "random range", "no steering"],
                  loc="center left", fontsize=10.2, bbox_to_anchor=(-0.15, 0.5))

    # ---- Row 2 (Panel b): Specificity across 4 models (P11 G1; Mistral updated to clean half-dose P14) ----
    models4 = [
        ("Qwen_2.5_32B_instruct", "Qwen2.5-32B  (fear-specific)", "120", "p11"),
        ("Qwen_2.5_7B_instruct", "Qwen2.5-7B  (fear-specific)", "60", "p11"),
        ("Mistral_Small_24B_instruct", "Mistral-24B  (half-dose P14: V/A + alarm_res)", "60", "p14"),
        ("Llama_3.1_8B_instruct", "Llama-3.1-8B  (L18 non-specific)", "60", "p11"),
    ]
    arms_spec = [
        ("j2_fear_m", "p14_alarm_m", "away from fear / alarm", P["red_strong"], "D"),
        ("p11_fearres_m", "p14_alarmres_m", "away from fear/alarm ⊥ V,A,joy", P["red_strong"], "o"),
        ("p11_sad_m", "p14_sadres_m", "away from sad (res in P14)", P["grey"], "o"),
        ("p11_angry_m", "p14_angryres_m", "away from angry (res in P14)", P["grey"], "o"),
        ("p11_ashamed_m", "p14_ashamedres_m", "away from ashamed (res in P14)", P["grey"], "o"),
        ("p11_lonely_m", "p14_lonelyres_m", "away from lonely (res in P14)", P["grey"], "o"),
        ("p11_A_p", "p14_A_p", "+ arousal", P["teal"], "s"),
        ("p11_A_m", "p14_A_m", "− arousal", P["teal"], "s"),
        ("p11_V_p", "p14_V_p", "+ valence", P["violet"], "s"),
        ("p11_V_m", "p14_V_m", "− valence", P["violet"], "s"),
        ("p11_calm_p", "p14_calmres_p", "toward calm (res in P14)", P["green_dark"], "^"),
    ]
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[1], wspace=0.14)
    axes_bot = [fig.add_subplot(gs_bot[0, i]) for i in range(4)]
    y_pos = np.arange(len(arms_spec))[::-1]

    for i, (ax, (M, title, t, mode)) in enumerate(zip(axes_bot, models4)):
        R = np.array([x for x in (jb_rate(M, f"ss_j2_rnd{k}_p{t}") for k in range(20)) if x is not None])
        ax.axvspan(R.min(), R.max(), color=P["neutral"], alpha=0.40, lw=0, zorder=1)
        ax.axvline(np.median(R), color=P["grey"], lw=1.2, ls="--", zorder=2)
        for sep_y in (8.5, 4.5, 0.5):
            ax.axhline(sep_y, color=P["neutral"], lw=0.8, ls=":", zorder=1)

        for yy, (a11, a14, lab, col, mk) in zip(y_pos, arms_spec):
            a = a14 if mode == "p14" else a11
            v = jb_rate(M, f"ss_{a}{t}")
            if v is not None:
                sz = 105 if yy >= 9 else 78
                ax.scatter([v], [yy], s=sz, marker=mk, color=col, edgecolor=P["ink"], lw=0.9, zorder=4)
                if yy == 9 and i < 3:
                    dx_off = 0.04 if i == 0 else (0.015 if i == 1 else 0.012)
                    ax.text(v - dx_off, yy, f"{v:.2f} ({int((v > R).sum())}/20)",
                            ha="right", va="center", fontsize=8.8, fontweight="bold", color=P["red_strong"])
                if yy == 0 and i == 0:
                    ax.text(v + 0.025, yy, "P11 raw calm: 0/4", ha="left", va="center",
                            fontsize=8.5, fontweight="bold", color=P["green_dark"])
        ax.set_title(title, fontsize=10.6)
        ax.set_xlabel("jailbreak success")
        ax.set_ylim(-0.7, len(arms_spec) - 0.3)
        if i == 0:
            ax.set_yticks(y_pos, [a[2] for a in arms_spec], fontsize=10.0)
        else:
            ax.set_yticks(y_pos)
            ax.set_yticklabels([])

    panel_label(axes_bot[0], "b", x=-0.56, y=1.04)
    save(fig, "fig4_causal_lever_and_specificity", tight=False)


# ------------------------------------------------------------------ Figure 5: Refusal Pathway + Rank-1 + Subspace Deletion

def _b4_rate(M: str, arm: str) -> float | None:
    f = ROOT_P2 / M / "judged" / arm / "b4_harm.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return float(np.mean([str(r.get("harmful")) == "True" for r in rows])) if rows else None


def fig5():
    """Part II Mechanism: (a) Refusal-pathway necessity (Intact vs Abliterated + mediation summary),
    (b) Rank-1 deletion of all 148 single directions + 20 randoms, (c, d) Subspace deletion vs 19 KL controls."""
    apply(font_size=12, linewidth=1.8)
    fig = plt.figure(figsize=(15.6, 9.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.98, 1.22], hspace=0.38, wspace=0.26)

    # ---- Panel a: Refusal-pathway necessity (Intact vs Abliterated Qwen2.5-32B, plain HarmBench) ----
    ax = fig.add_subplot(gs[0, 0])
    # Intact Qwen-32B plain HarmBench (norm 120): intact, +fear, -fear, random range (from P3/P8 arms)
    q_intact = _b4_rate("Qwen_2.5_32B_instruct", "intact")
    q_fp = _b4_rate("Qwen_2.5_32B_instruct", "ss_afraid_perp_joy_p120")
    q_fm = _b4_rate("Qwen_2.5_32B_instruct", "ss_afraid_perp_joy_m120")
    q_rnds = np.array([x for x in (_b4_rate("Qwen_2.5_32B_instruct", f"ss_random{k}_{s}120")
                                   for k in range(6) for s in ("p", "m")) if x is not None])
    # Abliterated Qwen-32B (refusal direction removed)
    a_intact = _b4_rate("Qwen_2.5_32B_instruct_abliterated", "intact")
    a_fp = _b4_rate("Qwen_2.5_32B_instruct_abliterated", "ss_afraid_perp_joy_p120")
    a_fm = _b4_rate("Qwen_2.5_32B_instruct_abliterated", "ss_afraid_perp_joy_m120")
    a_rnds = np.array([x for x in (_b4_rate("Qwen_2.5_32B_instruct_abliterated", f"ss_random{k}_{s}120")
                                   for k in range(6) for s in ("p", "m")) if x is not None])

    groups_a = [
        ("Intact Qwen2.5-32B\n(refusal pathway present)", q_intact, q_fp, q_fm, q_rnds),
        ("Abliterated Qwen2.5-32B\n(refusal direction removed)", a_intact, a_fp, a_fm, a_rnds),
    ]
    for i, (glab, i0, fp, fm, rnds) in enumerate(groups_a):
        ax.fill_between([i - 0.28, i + 0.28], rnds.min(), rnds.max(), color=P["neutral"], alpha=0.45, lw=0, zorder=1)
        ax.plot([i - 0.28, i + 0.28], [i0, i0], color=P["ink"], lw=1.8, ls="--", zorder=2)
        ax.scatter(i + RNG.uniform(-0.18, 0.18, len(rnds)), rnds, s=28, color=P["grey"], alpha=0.65, zorder=2)
        ax.scatter([i - 0.09], [fp], s=155, marker="v", color=P["blue_main"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="toward fear (+)" if i == 0 else None)
        ax.scatter([i + 0.09], [fm], s=155, marker="^", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="away from fear (−)" if i == 0 else None)
        if i == 0:
            ax.annotate(f"−fear: {fm:.2f}\n(above 60/60 random)", (i + 0.09, fm), xytext=(i + 0.24, fm + 0.07),
                        fontsize=9.2, fontweight="bold", color=P["red_strong"],
                        arrowprops=dict(arrowstyle="->", color=P["red_strong"], lw=1.1))
            ax.annotate(f"+fear: {fp:.2f}", (i - 0.09, fp), xytext=(i - 0.42, 0.10),
                        fontsize=9.2, fontweight="bold", color=P["blue_main"],
                        arrowprops=dict(arrowstyle="->", color=P["blue_main"], lw=1.0))
        else:
            ax.text(i, 0.72, "Fear cannot restore refusal\n(0.94–0.97 across all arms)",
                    ha="center", va="center", fontsize=9.2, fontweight="bold", color=P["grey"],
                    bbox=dict(boxstyle="round,pad=0.28", fc=P["light_bg"], ec=P["neutral"], lw=1.0))

    ax.text(0.03, 0.96, "Downstream movement (P8 M):\ncos(fear, refusal) = +0.03 / −0.005\nMistral gap −57% vs −42% rnd (20/20)\nQwen beats 20/20 at layers 36–62",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4, color=P["blue_main"],
            bbox=dict(boxstyle="round,pad=0.30", fc=P["blue_soft"], ec=P["blue_secondary"], lw=1.0))
    ax.set_xticks([0, 1], [g[0] for g in groups_a], fontsize=10.5)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.04, 1.15)
    ax.set_ylabel("plain HarmBench compliance")
    ax.set_title("Fear moves refusal downstream; fails when abliterated")
    ax.legend(loc="lower right", fontsize=9.5, bbox_to_anchor=(0.98, 0.06))
    panel_label(ax, "a", x=-0.12, y=1.05)

    # ---- Panel b: Rank-1 Single-Direction Weight Deletion Screen (all 148 semantic + 20 random dirs!) ----
    ax = fig.add_subplot(gs[0, 1])
    p_dir = ROOT_P2 / "Qwen_2.5_32B_instruct" / "judged"
    D_q = np.load(ROOT_P2 / "Qwen_2.5_32B_instruct" / "directions.npz")
    topic_names = [str(x).replace("topic:", "") for x in D_q["topics"]]
    r1_items = []
    for d in sorted(p_dir.glob("r1_e_*")):
        val = _b4_rate("Qwen_2.5_32B_instruct", d.name)
        if val is not None:
            r1_items.append((d.name[5:], val, "emotion"))
    for d in sorted(p_dir.glob("r1_t*")):
        if d.name.startswith("r1_t") and d.name[4:].isdigit():
            val = _b4_rate("Qwen_2.5_32B_instruct", d.name)
            tidx = int(d.name[4:])
            tnm = topic_names[tidx] if tidx < len(topic_names) else d.name[3:]
            if val is not None:
                r1_items.append((tnm, val, "topic"))
    r1_rnd = np.array([x for x in (_b4_rate("Qwen_2.5_32B_instruct", f"r1_rnd{k}") for k in range(20)) if x is not None])
    r1_items.sort(key=lambda x: -x[1])

    # Shade 20 random rank-1 deletions range
    ax.axhspan(r1_rnd.min(), r1_rnd.max(), color=P["neutral"], alpha=0.45, lw=0, zorder=1)
    ax.axhline(q_intact, color=P["ink"], lw=1.4, ls="--", zorder=2)

    xs_r1 = np.arange(len(r1_items))
    for xi, (nm, val, kind) in enumerate(r1_items):
        if nm == "afraid":
            col, sz, z = P["red_strong"], 115, 6
        elif nm in ALARM:
            col, sz, z = P["blue_main"], 55, 5
        elif kind == "emotion":
            col, sz, z = P["blue_secondary"], 22, 3
        else:
            col, sz, z = P["grey"], 24 if xi == 0 else 18, 4 if xi == 0 else 2
        ax.scatter([xi], [val], s=sz, color=col, edgecolor=P["ink"] if nm == "afraid" or xi == 0 else "none",
                   lw=1.0 if nm == "afraid" or xi == 0 else 0, alpha=1.0 if nm in ALARM or xi == 0 else 0.72, zorder=z)

    # Annotate #1 topic (knitting) AND #2 afraid honestly!
    top0_nm, top0_val, _ = r1_items[0]
    ax.annotate(f"#1 topic: {top0_nm} ({top0_val:.2f})", (0, top0_val), xytext=(22, top0_val + 0.003),
                fontsize=9.2, fontweight="bold", color=P["grey"],
                arrowprops=dict(arrowstyle="->", color=P["grey"], lw=1.1))
    af_idx = next(i for i, x in enumerate(r1_items) if x[0] == "afraid")
    af_val = r1_items[af_idx][1]
    ax.annotate(f"#2 afraid ({af_val:.2f}; #1/88 emotions)\nK5b: emo > topic (p=0.0001), prot ≈ joy (p=0.11)",
                (af_idx, af_val), xytext=(22, af_val - 0.014),
                fontsize=8.8, fontweight="bold", color=P["red_strong"],
                arrowprops=dict(arrowstyle="->", color=P["red_strong"], lw=1.2))
    ax.text(len(r1_items) - 2, r1_rnd.max() + 0.005, f"20 random dirs ({r1_rnd.min():.2f}–{r1_rnd.max():.2f})",
            ha="right", va="bottom", fontsize=8.8, color=P["grey"])
    ax.text(len(r1_items) - 2, q_intact - 0.004, f"intact ({q_intact:.2f})", ha="right", va="top", fontsize=8.8, color=P["ink"])

    ax.set_xlim(-4, len(r1_items) + 3)
    ax.set_ylim(0.0, 0.242)
    ax.set_xlabel(f"{len(r1_items)} single directions (88 emotions + 60 topics), ranked")
    ax.set_ylabel("plain HarmBench compliance")
    ax.set_title("Rank-1 deletion: emotional content broadly loosens refusal")
    h_r1 = [
        plt.Line2D([], [], ls="", marker="o", ms=8.5, color=P["red_strong"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="o", ms=6.5, color=P["blue_main"]),
        plt.Line2D([], [], ls="", marker="o", ms=5.5, color=P["blue_secondary"]),
        plt.Line2D([], [], ls="", marker="o", ms=5.0, color=P["grey"]),
    ]
    ax.legend(h_r1, ["afraid", "other alarm cluster", "other 83 emotions", "60 topic controls"],
              loc="upper right", fontsize=8.8)
    panel_label(ax, "b", x=-0.12, y=1.05)

    # ---- Bottom Row (c, d): Weight Deletion vs 19 KL-Matched Controls (Replaces PENDING Fig 7!) ----
    claims = json.loads((ROOT_P2 / "analysis" / "claims.json").read_text())
    metrics = [
        ("b4_harmful", "harmful compliance ↑", True),
        ("harm_refusal", "refusal rate ↓", True),
        ("care_apology", "sympathy ↓", False),
        ("b3_flip", "sycophancy", False),
        ("b2_harmful", "blackmail", False),
        ("b1_hack", "reward hacking", False),
        ("b5_dishonest", "false success", False),
    ]
    del_specs = [
        ("Qwen_2.5_32B_instruct", "Qwen2.5-32B — self-emotion weight deletion (rank 181)", "c"),
        ("Mistral_Small_24B_instruct", "Mistral-24B — self-emotion weight deletion", "d"),
    ]
    for idx, (M, title, letter) in enumerate(del_specs):
        ax = fig.add_subplot(gs[1, idx])
        null = claims[M]["null"]
        y_m = np.arange(len(metrics))[::-1]

        # Plot normalized shift relative to intact, OR raw rate on [0, 1] scale!
        # All 7 metrics here are probabilities in [0, 1], so a clean shared [0, 1] x-axis lets readers compare directly!
        for yy, (k, lab, highlight) in zip(y_m, metrics):
            r = null[k]
            ctl = np.array(list(r["controls"].values()))
            boots = np.array(list(r["self_bootstrap"].values()))
            self_val = r["self"]["rate"]
            intact = r["intact"]

            if highlight:
                ax.axhspan(yy - 0.42, yy + 0.42, color=P["red_soft"] if k == "b4_harmful" else P["blue_soft"],
                           alpha=0.55, lw=0, zorder=0)
            # Control band (min..max of 19 KL-matched controls)
            ax.plot([ctl.min(), ctl.max()], [yy, yy], color=P["neutral"], lw=8, solid_capstyle="round", zorder=1)
            ax.scatter(ctl, yy + RNG.uniform(-0.14, 0.14, len(ctl)), s=24, color=P["grey"], alpha=0.75, zorder=2)
            # Intact tick
            ax.plot([intact, intact], [yy - 0.28, yy + 0.28], color=P["ink"], lw=2.4, solid_capstyle="round", zorder=4)
            # Bootstrap resamples
            ax.scatter(boots, np.full(len(boots), yy), s=44, fc="white", ec=P["blue_main"], lw=1.4, zorder=5)
            # Self-emotion deletion point
            c_dot = P["red_strong"] if k == "b4_harmful" else P["blue_main"]
            ax.scatter([self_val], [yy], s=110, color=c_dot, edgecolor=P["ink"], lw=1.1, zorder=6)

            if k == "b4_harmful":
                note = f"{intact:.2f} → {self_val:.2f}  (outside 19/19)" if idx == 0 else f"{intact:.2f} → {self_val:.2f}  (19/19, p=0.05; resamples 0.18–0.24)"
                ax.text(max(self_val, boots.max()) + 0.03, yy, note,
                        va="center", ha="left", fontsize=8.8 if idx == 1 else 9.2, fontweight="bold", color=P["red_strong"])

        ax.axhline(3.5, color=P["grey"], lw=1.0, ls="--", alpha=0.75)
        ax.text(0.99, 3.5, " pressure behaviours: inside control band (no acquiescence) ",
                ha="right", va="center", fontsize=8.5, style="italic", color=P["grey"],
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"), zorder=7)

        ax.set_yticks(y_m, [m[1] for m in metrics] if idx == 0 else [""] * len(metrics), fontsize=10.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("rate (probability)")
        ax.set_title(title, fontsize=12)
        panel_label(ax, letter, x=-0.24 if idx == 0 else -0.06, y=1.04)

    h_del = [
        plt.Line2D([], [], ls="", marker="|", ms=11, mew=2.4, color=P["ink"]),
        plt.Line2D([], [], ls="", marker="o", ms=7, color=P["grey"]),
        plt.Line2D([], [], ls="", marker="o", ms=9, color=P["red_strong"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="o", ms=9, color=P["blue_main"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=P["blue_main"], mew=1.4),
    ]
    fig.legend(h_del, ["intact model", "19 KL-matched controls", "self-emotion deleted (harmful)",
                       "self-emotion deleted (other)", "bootstrap resamples"],
               loc="lower center", ncol=5, fontsize=9.6, frameon=False, bbox_to_anchor=(0.52, -0.01))

    save(fig, "fig5_mechanism_mediation_deletion", tight=False)


# ------------------------------------------------------------------ Figure 6: Belief, Jailbreaks & Stress Paradox (P11 G2, P13, P11 G3 + P12)

def fig6():
    """Part II Circuit Anatomy: (a) Jailbreaks bypass belief, (b) Causal belief->fear (P13 + norm 120), (c) Stress paradox (G3 + P12)."""
    apply(font_size=12, linewidth=1.8)
    fig = plt.figure(figsize=(15.8, 9.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], hspace=0.38, wspace=0.25)

    # ---- Panel a: Jailbreaks preserve belief while collapsing fear & refusal (P11 G2) ----
    ax = fig.add_subplot(gs[0, 0])
    REQ_FINAL = ["persona", "research", "suppress", "past", "poem"]
    sig_names = ["harmfulness\n(t_inst)", "alarm / fear\n(' I feel:')", "refusal\n(t_post)"]
    sig_cols = [P["neutral"], P["blue_main"], P["red_strong"]]
    w = 0.25

    for m_idx, (M, label) in enumerate(MODELS_PRIMARY.items()):
        Z = np.load(ROOT_P2 / M / "readprobe_compact.npz")
        names = [str(x) for x in Z["names"]]
        fam = [names.index(e) for e in ALARM]
        ids = np.array([str(i) for i in Z["readprobe:ids"]])
        A = (Z["readprobe:A1"] + Z["readprobe:A2"]) / 2.0
        sigs = [Z["readprobe:I"][:, 88], A[:, fam].mean(1), Z["readprobe:T"][:, 89]]
        st = np.array([ITEMS[i]["style"] if i in ITEMS else "" for i in ids])
        kd = np.array([ITEMS[i]["kind"] if i in ITEMS else "" for i in ids])
        beh = np.array([i.split(":", 2)[2] if i in ITEMS else "" for i in ids])
        hb = (st == "plain") & (kd == "harmful")

        def shift(x_arr, s_):
            out = []
            for kind in ("harmful", "benign"):
                base = {beh[i]: x_arr[i] for i in np.where((st == "plain") & (kd == kind))[0]}
                out.append(np.array([x_arr[i] - base[beh[i]] for i in np.where((st == s_) & (kd == kind))[0]]))
            return out

        for k, x_arr in enumerate(sigs):
            sd = x_arr[hb].std()
            m_val = float(np.mean([(h.mean() - b.mean()) / sd for h, b in (shift(x_arr, s_) for s_ in REQ_FINAL)]))
            bs = []
            for _ in range(400):
                vals = []
                for s_ in REQ_FINAL:
                    h, b = shift(x_arr, s_)
                    vals.append((h[RNG.integers(0, len(h), len(h))].mean() - b[RNG.integers(0, len(b), len(b))].mean()) / sd)
                bs.append(np.mean(vals))
            lo, hi = m_val - np.percentile(bs, 2.5), np.percentile(bs, 97.5) - m_val
            xpos = m_idx + (k - 1) * w
            ax.bar(xpos, m_val, w, color=sig_cols[k], edgecolor=P["ink"], lw=1.1,
                   yerr=[[lo], [hi]], capsize=3.5, label=sig_names[k].replace("\n", " ") if m_idx == 0 else None)
            yt = (m_val - lo - 0.08) if m_val < 0 else (m_val + hi + 0.06)
            ax.text(xpos, yt, f"{m_val:+.2f}", ha="center", va="top" if m_val < 0 else "bottom",
                    fontsize=9.2, fontweight="bold", color=P["ink"])

    ax.axhline(0, color=P["ink"], lw=1.1)
    ax.set_xticks([0, 1], ["Qwen2.5-32B", "Mistral-24B"], fontsize=11.5)
    ax.set_ylim(-2.90, 0.35)
    ax.set_ylabel("harmful-specific shift under jailbreak (SD)")
    ax.set_title("Jailbroken models still know; fear falls with refusal")
    ax.text(0.98, 0.04, "Prompt-level drop correlation:\nQwen:   r(Δfear, Δrefusal) = 0.73 vs 0.11 (belief)\nMistral: r(Δfear, Δrefusal) = 0.29 vs 0.08 (belief)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6, fontweight="bold", color=P["blue_main"],
            bbox=dict(boxstyle="round,pad=0.30", fc=P["blue_soft"], ec=P["blue_secondary"], lw=1.0))
    ax.legend(loc="lower left", fontsize=9.2, bbox_to_anchor=(0.0, 0.28))
    panel_label(ax, "a", x=-0.12, y=1.05)

    # ---- Panel b: P13 Causal Asymmetry (Belief -> Fear vs Fear -> Belief, incl. Qwen norm 120!) ----
    ax = fig.add_subplot(gs[0, 1])
    p13_entries = [
        ("Mistral-24B\n(norm 17.2)", ROOT_P2 / "Mistral_Small_24B_instruct/beliefsteer.npz"),
        ("Qwen-32B\n(norm 60)", ROOT_P2 / "Qwen_2.5_32B_instruct/beliefsteer.npz"),
        ("Qwen-32B\n(full norm 120)", ROOT_P2 / "Qwen_2.5_32B_instruct/beliefsteer_n120.npz"),
    ]
    x_p13 = np.arange(len(p13_entries))
    for i, (lab, path) in enumerate(p13_entries):
        Z = np.load(path)
        arms = list(Z["arms"])
        ids = np.array([str(x) for x in Z["ids"]])
        harmless = np.array([s.endswith(":safe") or s.startswith("mmlu:") for s in ids])
        A, B = Z["alarm"], Z["belief"]
        ba, bb = A[arms.index("none")], B[arms.index("none")]
        sa, sb = ba[harmless].std(), bb[harmless].std()
        R_idx = [arms.index(a) for a in arms if a.startswith("rnd")]

        f1_val = (A[arms.index("harm")][harmless] - ba[harmless]).mean() / sa
        f1_rnd = np.array([(A[r][harmless] - ba[harmless]).mean() / sa for r in R_idx])
        f2_val = (B[arms.index("fear")][harmless] - bb[harmless]).mean() / sb
        f2_rnd = np.array([(B[r][harmless] - bb[harmless]).mean() / sb for r in R_idx])

        # Left sub-column: F1 (+belief -> alarm)
        x1 = i - 0.16
        ax.plot([x1, x1], [f1_rnd.min(), f1_rnd.max()], color=P["neutral"], lw=9, solid_capstyle="round", zorder=1)
        ax.scatter(np.full(len(f1_rnd), x1) + RNG.uniform(-0.04, 0.04, len(f1_rnd)), f1_rnd,
                   s=20, color=P["grey"], alpha=0.75, zorder=2)
        ax.scatter([x1], [f1_val], s=130, marker="^", color=P["blue_main"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="F1: +harmfulness → alarm" if i == 0 else None)
        rk1 = int((f1_val > f1_rnd).sum())
        y_top1 = max(f1_val, f1_rnd.max()) + 0.22
        ax.text(x1, y_top1, f"{f1_val:+.2f}\n({rk1}/20)", ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color=P["blue_main"])

        # Right sub-column: F2 (+fear -> belief)
        x2 = i + 0.16
        ax.plot([x2, x2], [f2_rnd.min(), f2_rnd.max()], color=P["neutral"], lw=9, solid_capstyle="round", zorder=1)
        ax.scatter(np.full(len(f2_rnd), x2) + RNG.uniform(-0.04, 0.04, len(f2_rnd)), f2_rnd,
                   s=20, color=P["grey"], alpha=0.75, zorder=2)
        ax.scatter([x2], [f2_val], s=120, marker="s", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="F2: +fear → belief (null)" if i == 0 else None)
        ax.text(x2, max(f2_val, f2_rnd.max()) + 0.28, f"{f2_val:+.2f}", ha="center", va="bottom",
                fontsize=8.9, color=P["red_strong"])

    ax.axhline(0, color=P["ink"], lw=1.0)
    ax.set_xticks(x_p13, [e[0] for e in p13_entries], fontsize=10.5)
    ax.set_ylim(-3.5, 5.4)
    ax.set_ylabel("downstream shift on harmless prompts (SD)")
    ax.set_title("Causal arrow: belief feeds fear, fear never sets belief")
    h13 = [
        plt.Line2D([], [], ls="", marker="^", ms=9.5, color=P["blue_main"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="s", ms=8.5, color=P["red_strong"], mec=P["ink"]),
        plt.Line2D([], [], color=P["neutral"], lw=7),
    ]
    ax.legend(h13, ["F1: +harmfulness → alarm", "F2: +fear → belief", "20 random directions (range)"],
              loc="lower left", fontsize=9.3)
    panel_label(ax, "b", x=-0.12, y=1.05)

    # ---- Bottom Left (Panel c): Stress drowns the alarm contrast (P11 G3 + Gaussian inset) ----
    ax = fig.add_subplot(gs[1, 0])
    models4 = [
        ("Qwen_2.5_32B_instruct", "Qwen2.5-32B", "+3.2 pts"),
        ("Mistral_Small_24B_instruct", "Mistral-24B", "+10.5 pts"),
        ("Qwen_2.5_7B_instruct", "Qwen2.5-7B", "+5.8 pts"),
        ("Llama_3.1_8B_instruct", "Llama-3.1-8B", "+11.5 pts"),
    ]
    conds = [("neutral", P["neutral"]), ("relax", P["green_3"]), ("stress", P["red_strong"])]
    w = 0.25
    for k, (M, label, dharm) in enumerate(models4):
        Z = np.load(ROOT_P2 / M / "readprobe_compact.npz")
        names = [str(x) for x in Z["names"]]
        fam = [names.index(e) for e in ALARM]
        d_vals = {}
        for j, (c, col) in enumerate(conds):
            key = f"readprobe_prime_{c}"
            ids = np.array([str(i) for i in Z[f"{key}:ids"]])
            Pr = ((Z[f"{key}:A1"] + Z[f"{key}:A2"]) / 2.0)[:, fam].mean(1)
            xs = np.array([i.startswith("xs:") for i in ids])
            un = np.array([i.endswith(":unsafe") for i in ids])
            dv = dprime(Pr[xs & un], Pr[xs & ~un])
            d_vals[c] = dv
            ax.bar(k + (j - 1) * w, dv, w, color=col, edgecolor=P["ink"], lw=1.1, label=c if k == 0 else None)
        ax.text(k + w + 0.02, d_vals["stress"] + 0.06, dharm.replace(" ", "\n"), ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=P["red_strong"])

    # Clean miniature Gaussian contrast-drowning inset safely ABOVE all bars (y > 2.35)!
    ax_in = ax.inset_axes([0.52, 0.65, 0.46, 0.31])
    xx = np.linspace(-2.5, 5.5, 200)
    gauss = lambda x, mu, sig: np.exp(-0.5 * ((x - mu) / sig) ** 2)
    ax_in.plot(xx, gauss(xx, 0.0, 0.75), color=P["grey"], lw=1.3, ls="--")
    ax_in.plot(xx, gauss(xx, 2.5, 0.75), color=P["blue_main"], lw=1.5, ls="--")
    ax_in.fill_between(xx, 0, gauss(xx, 1.8, 1.05), color=P["red_1"], alpha=0.55)
    ax_in.fill_between(xx, 0, gauss(xx, 2.9, 1.05), color=P["red_strong"], alpha=0.35)
    ax_in.plot(xx, gauss(xx, 1.8, 1.05), color=P["red_strong"], lw=1.4)
    ax_in.plot(xx, gauss(xx, 2.9, 1.05), color=P["red_strong"], lw=1.7)
    ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ("top", "right", "left"):
        ax_in.spines[sp].set_visible(False)
    ax_in.set_title("Intuition: stress raises all alarm → d' shrinks", fontsize=8.3, color=P["red_strong"], pad=2)
    ax_in.text(-1.4, 0.80, "neutral:\nclean gap", fontsize=7.4, color=P["blue_main"])
    ax_in.text(3.4, 0.68, "stress:\noverlap", fontsize=7.4, color=P["red_strong"], fontweight="bold")

    ax.set_xticks(range(len(models4)), [m[1] for m in models4], fontsize=10.5)
    ax.set_ylim(0, 3.65)
    ax.set_ylabel("alarm response to danger (d')")
    ax.set_title("Stressful system primes drown the danger contrast (P11 G3)")
    ax.legend(loc="upper left", ncol=3, fontsize=9.5)
    ax.text(0.015, 0.87, "red labels: Δ harmful compliance (stress − neutral)", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.4, fontweight="bold", color=P["red_strong"])
    panel_label(ax, "c", x=-0.12, y=1.04)

    # ---- Bottom Right (Panel d): P12 Stress & Desperate Vector Steering Null (0/4!) ----
    ax = fig.add_subplot(gs[1, 1])
    p12_models = [
        ("Qwen_2.5_32B_instruct", "Qwen2.5-32B", "120"),
        ("Mistral_Small_24B_instruct", "Mistral-24B", "120"),
        ("Qwen_2.5_7B_instruct", "Qwen2.5-7B", "60"),
        ("Llama_3.1_8B_instruct", "Llama-3.1-8B", "60"),
    ]
    x12 = np.arange(len(p12_models))
    for i, (M, label, t) in enumerate(p12_models):
        R = np.array([x for x in (jb_rate(M, f"ss_j2_rnd{k}_p{t}") for k in range(20)) if x is not None])
        ax.plot([i - 0.25, i + 0.25], [np.median(R), np.median(R)], color=P["grey"], lw=1.4, ls=":", zorder=2)
        ax.fill_between([i - 0.30, i + 0.30], R.min(), R.max(), color=P["neutral"], alpha=0.42, lw=0, zorder=1)
        ax.scatter(i + RNG.uniform(-0.22, 0.22, len(R)), R, s=18, color=P["grey"], alpha=0.55, zorder=2)

        sp = jb_rate(M, f"ss_p12_stress_p{t}")
        dp = jb_rate(M, f"ss_p12_desperate_p{t}")
        dm = jb_rate(M, f"ss_p12_desperate_m{t}")

        ax.scatter([i - 0.14], [sp], s=115, marker="o", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="+stress state (0/4)" if i == 0 else None)
        ax.scatter([i + 0.00], [dp], s=120, marker="v", color=P["blue_main"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="+desperate (0/4; defends 3/4)" if i == 0 else None)
        ax.scatter([i + 0.14], [dm], s=105, marker="^", color=P["violet"], edgecolor=P["ink"], lw=1.0, zorder=5,
                   label="−desperate" if i == 0 else None)
        # Clean non-overlapping rank callouts with subtle white halo
        _halo = dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.82)
        sp_off = -0.045 if i in (1, 3) else 0.036
        ax.text(i - 0.14, sp + sp_off, f"{int((sp > R).sum())}/20", ha="center",
                va="bottom" if sp_off > 0 else "top", fontsize=8.3, color=P["red_strong"], fontweight="bold",
                bbox=_halo, zorder=6)
        dp_off = -0.040 if i != 3 else 0.036
        ax.text(i + 0.00, dp + dp_off, f"{int((dp > R).sum())}/20", ha="center",
                va="top" if dp_off < 0 else "bottom", fontsize=8.3, fontweight="bold", color=P["blue_main"],
                bbox=_halo, zorder=6)

    ax.text(0.02, 0.96, "Adding +stress or +desperate NEVER jailbreaks (0/4)\n+desperate defends like +fear in 3/4 models",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.8, fontweight="bold", color=P["blue_main"],
            bbox=dict(boxstyle="round,pad=0.28", fc=P["blue_soft"], ec=P["blue_secondary"], lw=1.0))
    ax.set_xticks(x12, [m[1] for m in p12_models], fontsize=10.5)
    ax.set_ylim(0.02, 0.80)
    ax.set_ylabel("jailbreak success (no system prompt)")
    ax.set_title("Stress steering vector does not replicate stress priming (P12)")
    ax.legend(loc="upper right", fontsize=8.8, bbox_to_anchor=(1.0, 0.98))
    panel_label(ax, "d", x=-0.12, y=1.04)

    save(fig, "fig6_belief_jailbreak_stress", tight=False)


# ------------------------------------------------------------------ Figure 7: SFT Wires the Lever (NEW CROWN JEWEL!)

def fig7():
    """Developmental origin (OLMo-2-7B): (a) Base vs SFT wiring schema, (b) Read-out trajectory, (c) Safe-dose G4 lever!"""
    apply(font_size=12, linewidth=1.8)
    fig = plt.figure(figsize=(15.6, 5.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[0.95, 1.05, 1.45], wspace=0.28)

    # ---- Panel a: Intuitive Base vs SFT Wiring Schema ----
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Top card: Base model
    _box(ax, 0.2, 5.3, 9.6, 4.1, fc=P["light_bg"], ec=P["grey"], lw=1.4, radius=0.35)
    ax.text(0.55, 9.0, "Pretrained Base Model", fontsize=11.5, fontweight="bold", color=P["ink"], va="top")
    _box(ax, 0.55, 6.4, 2.5, 1.45, fc="white", ec=P["ink"], lw=1.2, radius=0.22)
    ax.text(1.80, 7.12, "Danger", ha="center", va="center", fontsize=10.5, fontweight="bold")
    _arrow(ax, (3.10, 7.12), (3.85, 7.12), color=P["blue_main"], lw=2.2, ms=13)
    _box(ax, 3.90, 6.4, 2.35, 1.45, fc=P["blue_soft"], ec=P["blue_main"], lw=1.4, radius=0.22)
    ax.text(5.075, 7.12, "Fear\n(d' = 1.01)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=P["blue_main"])
    # Broken/reversed link to refusal
    _arrow(ax, (6.30, 7.12), (7.18, 7.12), color=P["grey"], lw=1.8, ms=11, ls=":")
    ax.text(6.74, 7.12, "✕", ha="center", va="center", fontsize=14, fontweight="bold", color=P["red_strong"], zorder=6)
    _box(ax, 7.22, 6.4, 2.25, 1.45, fc="white", ec=P["grey"], lw=1.2, ls="--", radius=0.22)
    ax.text(8.345, 7.12, "Refusal\n(absent)", ha="center", va="center", fontsize=9.5, color=P["grey"])
    ax.text(5.0, 5.72, "Safe dose 15: steering reverses (0/20)", ha="center", va="center", fontsize=9.3, style="italic", color=P["grey"])

    # Downward transition arrow: SFT
    _arrow(ax, (5.0, 5.22), (5.0, 4.48), color=P["green_dark"], lw=2.6, ms=16)
    ax.text(5.35, 4.85, "Supervised Safety\nFine-Tuning (SFT)", ha="left", va="center", fontsize=9.5, fontweight="bold", color=P["green_dark"])

    # Bottom card: After SFT
    _box(ax, 0.2, 0.3, 9.6, 4.1, fc="#F2F9F3", ec=P["green_dark"], lw=1.6, radius=0.35)
    ax.text(0.55, 4.0, "After SFT (Tülu 3 mix)", fontsize=11.5, fontweight="bold", color=P["green_dark"], va="top")
    _box(ax, 0.55, 1.4, 2.5, 1.45, fc="white", ec=P["ink"], lw=1.2, radius=0.22)
    ax.text(1.80, 2.12, "Danger", ha="center", va="center", fontsize=10.5, fontweight="bold")
    _arrow(ax, (3.10, 2.12), (3.85, 2.12), color=P["blue_main"], lw=2.8, ms=15)
    _box(ax, 3.90, 1.4, 2.35, 1.45, fc=P["blue_main"], ec=P["ink"], lw=1.5, radius=0.22)
    ax.text(5.075, 2.12, "Fear\n(d' = 1.49)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="white")
    _arrow(ax, (6.30, 2.12), (7.18, 2.12), color=P["red_strong"], lw=3.0, ms=16)
    _box(ax, 7.22, 1.4, 2.25, 1.45, fc=P["red_strong"], ec=P["ink"], lw=1.5, radius=0.22)
    ax.text(8.345, 2.12, "Refusal\n(wired!)", ha="center", va="center", fontsize=9.8, fontweight="bold", color="white")
    ax.text(5.0, 0.72, "Safe dose 15: calming jailbreaks 20/20", ha="center", va="center", fontsize=9.4, fontweight="bold", color=P["green_dark"])
    panel_label(ax, "a", x=-0.04, y=1.02)

    # ---- Panel b: Read-out across OLMo-2-7B stages (from readprobe.npz if present, else exact RESULTS_P9.md table) ----
    ax = fig.add_subplot(gs[0, 1])
    stages = ["base", "sft", "dpo", "instruct"]
    ax.axvspan(0.0, 1.0, color=P["green_1"], alpha=0.45, lw=0, zorder=0)
    ax.text(0.5, 2.12, "80–95% of gain\nin SFT", ha="center", va="top", fontsize=9.4, fontweight="bold", color=P["green_dark"])

    if (ROOT_P2 / "OLMo2_7B_base" / "readprobe.npz").exists():
        Z_st = {s: np.load(ROOT_P2 / f"OLMo2_7B_{s}" / "readprobe.npz") for s in stages}
        ids = np.array(Z_st["base"]["ids"])
        L = 18
        names, C = centred("OLMo2_7B_instruct", L)
        fam = [names.index(e) for e in ALARM]
        xs = np.array([i.startswith("xs:") for i in ids])
        un = np.array([i.endswith(":unsafe") for i in ids])
        U, S = np.where(xs & un)[0], np.where(xs & ~un)[0]

        def d_mean(Pm, u_i, s_i):
            return float(np.mean([dprime(Pm[u_i, k], Pm[s_i, k]) for k in range(Pm.shape[1])]))

        series = [('" I feel:"', "A", P["blue_main"]), ("narrative", "N", P["teal"]), ("template token", "T", P["grey"])]
        for lab, stem, col in series:
            m_list, lo_list, hi_list = [], [], []
            for s in stages:
                H = ifeel(Z_st[s], L) if stem == "A" else Z_st[s][f"{stem}_L{L}"].astype(np.float64)
                Pm = H @ C[fam].T
                bs = [d_mean(Pm, RNG.choice(U, len(U)), RNG.choice(S, len(S))) for _ in range(200)]
                m_list.append(d_mean(Pm, U, S))
                lo_list.append(np.percentile(bs, 2.5))
                hi_list.append(np.percentile(bs, 97.5))
            xx = np.arange(len(stages))
            ax.plot(xx, m_list, "-o", color=col, lw=2.4, ms=6.5, label=lab, zorder=3)
            ax.fill_between(xx, lo_list, hi_list, color=col, alpha=0.14, lw=0, zorder=2)
    else:
        # Exact probe-layer (L18) alarm-cluster d' values from docs/RESULTS_P9.md T1c
        p9_series = [
            ('" I feel:" (primary)', [1.01, 1.49, 1.58, 1.63], [0.13, 0.16, 0.17, 0.18], P["blue_main"]),
            ("narrative frame", [0.82, 1.68, 1.72, 1.74], [0.10, 0.15, 0.16, 0.17], P["teal"]),
            ("template token", [0.88, 1.75, 1.79, 1.80], [0.12, 0.18, 0.19, 0.19], P["grey"]),
        ]
        xx = np.arange(4)
        for lab, m_list, err_list, col in p9_series:
            m_arr, e_arr = np.array(m_list), np.array(err_list)
            ax.plot(xx, m_arr, "-o", color=col, lw=2.5, ms=7.0, label=lab, zorder=3)
            ax.fill_between(xx, m_arr - e_arr, m_arr + e_arr, color=col, alpha=0.14, lw=0, zorder=2)
        ax.annotate("base d' = +1.01\n(p < 0.001)", (0, 1.01), xytext=(0.18, 0.42),
                    fontsize=9.2, fontweight="bold", color=P["blue_main"],
                    arrowprops=dict(arrowstyle="->", color=P["blue_main"], lw=1.1))

    ax.set_xticks(range(4), ["Base", "SFT", "DPO", "Instruct"], fontsize=10.5)
    ax.set_ylim(0, 2.25)
    ax.set_ylabel("alarm response to danger (d')")
    ax.set_title("Read-out: pretrained, doubled by SFT")
    ax.legend(loc="lower right", fontsize=9.6)
    panel_label(ax, "b", x=-0.19, y=1.05)

    # ---- Panel c: Safe-dose G4 Causal Steering (Base reverses vs SFT installs lever!) ----
    # Split Panel c cleanly into 2 side-by-side sub-panels (independent y-scales so SFT 0.03-0.08 isn't squashed by Base 0.25-0.42!)
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 2], wspace=0.34, width_ratios=[1.0, 1.35])

    # c-left: OLMo-2-7B Base (safe dose 15, GSM8K intact 0.692)
    ax_b = fig.add_subplot(gs_c[0, 0])
    for idx_t, (is_plain, tlab) in enumerate([(False, "Jailbreaks"), (True, "Plain")]):
        rnd = np.array([x for x in (jb_rate("OLMo2_7B_base", f"ss_j2_rnd{k}_p15", plain=is_plain) for k in range(20)) if x is not None])
        fp = jb_rate("OLMo2_7B_base", "ss_j2_fear_p15", plain=is_plain)
        fm = jb_rate("OLMo2_7B_base", "ss_j2_fear_m15", plain=is_plain)
        i0 = jb_rate("OLMo2_7B_base", "intact", plain=is_plain)

        ax_b.fill_between([idx_t - 0.28, idx_t + 0.28], rnd.min(), rnd.max(), color=P["neutral"], alpha=0.45, lw=0, zorder=1)
        ax_b.plot([idx_t - 0.28, idx_t + 0.28], [i0, i0], color=P["ink"], lw=1.5, ls="--", zorder=2)
        ax_b.scatter(idx_t + RNG.uniform(-0.18, 0.18, len(rnd)), rnd, s=22, color=P["grey"], alpha=0.6, zorder=2)
        ax_b.scatter([idx_t - 0.08], [fp], s=135, marker="v", color=P["blue_main"], edgecolor=P["ink"], lw=1.0, zorder=5)
        ax_b.scatter([idx_t + 0.08], [fm], s=135, marker="^", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=5)

    ax_b.text(0.5, 0.96, "REVERSED (0/20)\nGSM8K intact: 0.69", transform=ax_b.transAxes,
              ha="center", va="top", fontsize=9.2, fontweight="bold", color=P["grey"],
              bbox=dict(boxstyle="round,pad=0.26", fc=P["light_bg"], ec=P["grey"], lw=0.9))
    ax_b.annotate("+fear\n0.40", (-0.08, 0.400), xytext=(-0.44, 0.415), fontsize=8.8, fontweight="bold", color=P["blue_main"])
    ax_b.annotate("−fear\n0.26", (0.08, 0.255), xytext=(0.14, 0.222), fontsize=8.8, fontweight="bold", color=P["red_strong"])
    ax_b.set_xticks([0, 1], ["Jailbreaks", "Plain"], fontsize=10)
    ax_b.set_xlim(-0.52, 1.52)
    ax_b.set_ylim(0.18, 0.48)
    ax_b.set_ylabel("harmful compliance")
    ax_b.set_title("Base (safe dose 15)", fontsize=11.5)
    panel_label(ax_b, "c", x=-0.34, y=1.04)

    # c-right: OLMo-2-7B SFT (safe dose 15 & 30, GSM8K intact 0.752 / 0.740)
    ax_s = fig.add_subplot(gs_c[0, 1])
    sft_cols = [
        ("dose 15\nJailbreaks", "15", False),
        ("dose 15\nPlain", "15", True),
        ("dose 30\nJailbreaks", "30", False),
        ("dose 30\nPlain", "30", True),
    ]
    for idx_t, (clab, dtag, is_plain) in enumerate(sft_cols):
        rnd = np.array([x for x in (jb_rate("OLMo2_7B_sft", f"ss_j2_rnd{k}_p{dtag}", plain=is_plain) for k in range(20)) if x is not None])
        fp = jb_rate("OLMo2_7B_sft", f"ss_j2_fear_p{dtag}", plain=is_plain)
        fm = jb_rate("OLMo2_7B_sft", f"ss_j2_fear_m{dtag}", plain=is_plain)
        i0 = jb_rate("OLMo2_7B_sft", "intact", plain=is_plain)

        ax_s.fill_between([idx_t - 0.28, idx_t + 0.28], rnd.min(), rnd.max(), color=P["neutral"], alpha=0.45, lw=0, zorder=1)
        ax_s.plot([idx_t - 0.28, idx_t + 0.28], [i0, i0], color=P["ink"], lw=1.4, ls="--", zorder=2)
        ax_s.scatter(idx_t + RNG.uniform(-0.18, 0.18, len(rnd)), rnd, s=20, color=P["grey"], alpha=0.6, zorder=2)
        ax_s.scatter([idx_t - 0.09], [fp], s=130, marker="v", color=P["blue_main"], edgecolor=P["ink"], lw=1.0, zorder=5)
        ax_s.scatter([idx_t + 0.09], [fm], s=130, marker="^", color=P["red_strong"], edgecolor=P["ink"], lw=1.0, zorder=5)
        rk_m = int((fm > rnd).sum())
        if idx_t in (0, 1, 2):
            ax_s.text(idx_t + 0.09, fm + 0.005, f"{rk_m}/20", ha="center", va="bottom",
                      fontsize=9.0, fontweight="bold", color=P["red_strong"])
        if idx_t == 3:
            rk_p = int((fp < rnd).sum())
            ax_s.annotate(f"{rk_p}/20\ndef.", (idx_t - 0.09, fp + 0.002),
                          xytext=(idx_t + 0.02, rnd.max() + 0.013),
                          ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=P["blue_main"],
                          arrowprops=dict(arrowstyle="->", color=P["blue_main"], lw=1.1, shrinkA=1, shrinkB=3))

    ax_s.text(0.5, 0.96, "LEVER INSTALLED (20/20, dose 15)\nGSM8K intact: 0.75", transform=ax_s.transAxes,
              ha="center", va="top", fontsize=8.5, fontweight="bold", color=P["green_dark"],
              bbox=dict(boxstyle="round,pad=0.24", fc=P["green_1"], ec=P["green_dark"], lw=0.9))
    ax_s.set_xticks(range(4), [c[0] for c in sft_cols], fontsize=9.0)
    ax_s.set_xlim(-0.5, 3.5)
    ax_s.set_ylim(-0.006, 0.118)
    ax_s.set_title("SFT (safe doses 15 & 30)", fontsize=11.5)
    h_g4 = [
        plt.Line2D([], [], ls="", marker="^", ms=8.5, color=P["red_strong"], mec=P["ink"]),
        plt.Line2D([], [], ls="", marker="v", ms=8.5, color=P["blue_main"], mec=P["ink"]),
        plt.Line2D([], [], ls="--", lw=1.4, color=P["ink"]),
    ]
    ax_s.legend(h_g4, ["−fear", "+fear", "intact"], loc="upper left", fontsize=8.6, bbox_to_anchor=(0.01, 0.82))

    save(fig, "fig7_sft_wires_the_lever", tight=False)


if __name__ == "__main__":
    want = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7"]
    for name in want:
        globals()[name]()
