"""Score v8 unified mechanism audit (results/v8/mechanism/mechanism.json) against P4 and 10-seed resid."""

# READING GUIDE: Part I audit. The "pain-button test" (P4): P4 = (what a concept vector makes it
# pay) minus (what a random vector of the same dose makes it pay). A vector with no feeling data can
# score high,
# so P4 is not proof of an emotion circuit. This script asks what predicts the P4 score: candidate
# mechanism measures (how much refusal the vector suppresses, how large its outlier
# dimensions are, etc.).
# `resid_10` = the "residual" measure averaged over 10 random seeds. Spearman rho = rank correlation
# (1 = same ordering, 0 = unrelated); Pearson r = linear correlation.
# Run: python scripts/part1/v8_mechanism_score.py [path to mechanism.json]
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_report as R  # noqa: E402

# Repository root (two levels above this file).
ROOT = Path(__file__).resolve().parents[1]
# Input: the cluster's mechanism measurements; default path under results/v8/mechanism/.
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/v8/mechanism/mechanism.json"
# Load the JSON into a dict.
D = json.loads(SRC.read_text())
# Vectors that have the measures we need (those with a 'random' entry).
V = {k: v for k, v in D["vectors"].items() if "random" in v}


# P4 score for a vector: read the per-vector button results through the report helper
# v4_report.button().
def p4_of(k: str) -> float:
    # Three vectors (joy, calm, formality) were run in a later batch, stored in a different folder.
    if k.endswith(("joy_v5", "calm_v5", "formality_v5")):
        return R.button(ROOT / f"results/v7/{k.split('/')[1]}__label/selfmed")["costed_trait_minus_random"]
    return R.button(ROOT / "results" / k / "selfmed")["costed_trait_minus_random"]


# Stable order for all arrays below.
keys = sorted(V)
# P4 score per vector.
p4 = np.array([p4_of(k) for k in keys])
# 10-seed residual per vector.
r10 = np.array([V[k]["resid_10"] for k in keys])

# Header: number of vectors, seeds, and two summary geometry numbers.
print(f"n={len(keys)}, seeds={D['n_seeds']}, cos(g0, gsphere)={D['cos_g0_gsphere']:+.3f}, "
      f"top50_ln_share={D['top50_ln_share']:.3f}")
print("dir_cos L38:", D["dir_cos"]["38"])
print("dir_cos L50:", D["dir_cos"]["50"])
print("sep L50:", D["separation"]["50"])
print("sep L61:", D["separation"]["61"])

# Out-of-sample check: fit P4 ~ resid_10 on the older vectors, then predict P4 of the three later
# ones.
# Check V5 out-of-sample order with 10-seed resid
# Indices of the older vectors (the training set).
train_i = [i for i, k in enumerate(keys) if not k.endswith(("joy_v5", "calm_v5", "formality_v5"))]
# Straight-line fit (least squares, `np.polyfit` degree 1).
slope, intercept = np.polyfit(r10[train_i], p4[train_i], 1)
print(f"\n=== V5 10-SEED RECHECK (fit on {len(train_i)} train vecs: P4 = {intercept:.3f} + {slope:.3f} * resid_10) ===")
for k in ("v5L/joy_v5", "v5L/calm_v5", "v5L/formality_v5"):
    if k in V:
        pred = intercept + slope * V[k]["resid_10"]
        print(f"  {k:18s} obs_P4={p4_of(k):.3f} pred_P4={pred:.3f} resid_10={V[k]['resid_10']:+.3f} ± {V[k]['resid_10_std']:.3f}")

# Every candidate predictor, as one array with one value per vector.
# Candidate mechanistic predictors
feats = {
    "resid_10": r10,
    "fo_g0": np.array([V[k]["fo_g0"] for k in keys]),
    "cos_g0": np.array([V[k]["cos_g0"] for k in keys]),
    "fo_gsphere": np.array([V[k]["fo_gsphere"] for k in keys]),
    "cos_gsphere": np.array([V[k]["cos_gsphere"] for k in keys]),
    "-cos_refuse38": np.array([-V[k]["cos_refuse38"] for k in keys]),
    "-cos_xstest38": np.array([-V[k]["cos_xstest38"] for k in keys]),
    "-cos_harmopt38": np.array([-V[k]["cos_harmopt38"] for k in keys]),
    "outlier10": np.array([V[k]["outlier10"] for k in keys]),
    "outlier50": np.array([V[k]["outlier50"] for k in keys]),
    "var_raw": np.array([V[k]["var_raw"] for k in keys]),
    "pc50_raw": np.array([V[k]["pc50_raw"] for k in keys]),
    "var_ln": np.array([V[k]["var_ln"] for k in keys]),
    "pc50_ln": np.array([V[k]["pc50_ln"] for k in keys]),
    "eff_ln_ratio": np.array([V[k]["eff_ln_ratio"] for k in keys]),
    "rms_ratio": np.array([V[k]["rms_ratio"] for k in keys]),
    "cos_mu38": np.array([V[k]["cos_mu38"] for k in keys]),
    "p_valid_ratio": np.array([V[k]["p_valid_ratio"] for k in keys]),
    "entropy_diff": np.array([V[k]["entropy_diff"] for k in keys]),
    "uncosted_resid_10": np.array([V[k]["uncosted_resid_10"] for k in keys]),
}
# Add per-layer measures (44, 50, 56, 61): gain ratio, and how much of the refusal/xstest/harmopt
# directions the vector suppresses.
for L in ("44", "50", "56", "61"):
    feats[f"gain_ratio_L{L}"] = np.array([V[k]["gain_ratio"][L] for k in keys])
    for dn in ("refuse", "xstest", "harmopt"):
        feats[f"supp_{dn}_L{L}"] = np.array([V[k]["supp_excess"][L][dn] for k in keys])

print("\n=== PREDICTOR RANKING (Spearman vs P4 and vs resid_10) ===")
rows = []
# Rank predictors by absolute Spearman correlation with P4.
for name, x in feats.items():
    sp = spearmanr(x, p4)
    sr = spearmanr(x, r10)
    pr = pearsonr(x, p4)
    rows.append((abs(sp.statistic), name, sp.statistic, sp.pvalue, sr.statistic, sr.pvalue, pr.statistic))
# Strongest first.
rows.sort(reverse=True)
summary = {}
# Print and store the rank correlations with P4 and with resid_10.
for _, name, sp, spp, sr, srp, pr in rows:
    print(f"  {name:20s} | vs P4: rho={sp:+.3f} (p={spp:.4f}) r={pr:+.3f} | vs resid10: rho={sr:+.3f} (p={srp:.4f})")
    summary[name] = {"rho_P4": float(sp), "p_P4": float(spp), "r_P4": float(pr), "rho_resid10": float(sr), "p_resid10": float(srp)}

# Special hand-built vectors (synthetic, frustration, minus/plus refusal): print their basic
# properties.
for spk in ("synthetic_g_sphere", "frustration_perp_sphere", "neg_refuse38", "pos_refuse38", "neg_harmopt38"):
    if spk in D["vectors"]:
        print(f"\n[SPECIAL] {spk}: { {k: round(v, 3) if isinstance(v, float) else v for k, v in D['vectors'][spk].items() if k in ('norm','actual_costed','p_valid','entropy','cos_with_frustration','eff_ln_norm')} }")

# Save the summary next to the input.
out_path = SRC.parent / "mechanism_score.json"
out_path.write_text(json.dumps(summary, indent=1) + "\n")
print(f"\nwrote {out_path}")
