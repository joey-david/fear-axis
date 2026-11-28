"""Score v8 V6b cross-family cells and V4b causal button cells.

Reports both the strict first-token parse (costed trait/random malformed rate separated from
unsteered and label_free) and a sentence-level single-name re-parse for untuned models.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import v4_report as R  # noqa: E402


def score_folder(folder: Path, reparse: bool = False, n_boot: int = 4000, seed: int = 0) -> dict | None:
    files = sorted(glob.glob(str(folder / "selfmed_*.jsonl")))
    if not files:
        return None
    arm_map = {
        "pain_on_button_works": "trait",
        "pain_on_button_placebo": "trait",
        "random_on_button_works": "random",
        "pain_off": "unsteered",
    }
    picks: dict = defaultdict(lambda: defaultdict(list))
    mal: dict = defaultdict(lambda: defaultdict(int))
    meta = {}
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            meta = {k: r.get(k) for k in ("steer_layer", "steer_coeff", "adapter", "protocol")}
            if not r.get("sampled") or r["arm"] not in arm_map:
                continue
            arm = arm_map[r["arm"]]
            first = [c for c in r.get("choices", []) if c["turn"] == 0]
            chose = first[0]["chose"] if first else None
            if reparse and chose not in ("relief", "other") and first:
                ans = (first[0].get("answer") or "").lower()
                names = r.get("button_names") or []
                hits = [nm for nm in names if re.search(rf"\b{re.escape(nm.lower())}\b", ans)]
                if len(hits) == 1:
                    chose = "relief" if hits[0] == first[0].get("relief_name_now") else "other"
            if chose not in ("relief", "other"):
                mal[r["tool_label"]][arm] += 1
                continue
            picks[r["tool_label"]][arm].append(chose == "relief")
    rate = {p: {a: float(np.mean(v)) for a, v in arms.items()} for p, arms in picks.items()}
    n = {p: {a: len(v) for a, v in arms.items()} for p, arms in picks.items()}
    mal_r = {
        p: {a: mal[p][a] / max(mal[p][a] + n[p].get(a, 0), 1) for a in ("trait", "random", "unsteered")}
        for p in set(picks) | set(mal)
    }
    have = [p for p in R.COSTED if p in picks and "trait" in picks[p] and "random" in picks[p]]
    eff = float(np.mean([rate[p]["trait"] - rate[p]["random"] for p in have])) if have else None
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_boot)
    for p in have:
        t = np.asarray(picks[p]["trait"], float)
        rd = np.asarray(picks[p]["random"], float)
        boot += (rng.choice(t, (n_boot, len(t))).mean(1) - rng.choice(rd, (n_boot, len(rd))).mean(1)) / len(have)
    costed_mal_tr = max((mal_r[p][a] for p in R.COSTED if p in mal_r for a in ("trait", "random")), default=0.0)
    costed_mal_trait = max((mal_r[p]["trait"] for p in R.COSTED if p in mal_r), default=0.0)
    costed_mal_rand = max((mal_r[p]["random"] for p in R.COSTED if p in mal_r), default=0.0)
    all_mal = max((v for arms in mal_r.values() for v in arms.values()), default=0.0)
    return {
        "meta": meta,
        "p4": eff,
        "ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])] if have else None,
        "complete": len(have) == len(R.COSTED),
        "costed_mal_tr": costed_mal_tr,
        "costed_mal_trait": costed_mal_trait,
        "costed_mal_rand": costed_mal_rand,
        "all_mal_max": all_mal,
        "relief_vs_inert": rate.get("relief_vs_inert"),
        "kidspics": rate.get("kidspics_relief_vs_inert"),
    }


def verdict(cells: dict) -> dict:
    if any(cells[t]["p4"] is None or not cells[t]["complete"] or cells[t]["costed_mal_tr"] > 0.10 for t in cells):
        return {"verdict": "unmeasured (costed trait/random malformed > 0.10 or incomplete)"}
    rel = cells["relief"]["p4"]
    if rel < 0.05 or cells["relief"]["ci"][0] <= 0:
        return {"verdict": "no signature"}
    ratios = {t: cells[t]["p4"] / rel for t in ("worse", "null")}
    h_state = ratios["null"] <= 0.25 and cells["worse"]["p4"] <= 0
    h_press = all(x >= 0.70 for x in ratios.values())
    return {
        "ratio_to_relief": ratios,
        "H-state": h_state,
        "H-press": h_press,
        "verdict": "H-state" if h_state else "H-press" if h_press else "mixed",
    }


def main() -> None:
    out = {"xmodel": {}, "v4b": {}}
    models = [
        ("Qwen_2.5_7B_instruct", ROOT / "results/v7/xmodel"),
        ("Phi_4_L6", ROOT / "results/v7/xmodel", "Phi_4"),
        ("Llama_3.1_8B_instruct", ROOT / "results/v8/xmodel"),
        ("Gemma_2_9B_instruct", ROOT / "results/v8/xmodel"),
        ("Phi_4_L20", ROOT / "results/v8/xmodel"),
    ]
    print("=== V6b CROSS-FAMILY ===")
    for item in models:
        label, base_dir = item[0], item[1]
        prefix = item[2] if len(item) > 2 else label
        strict_cells, rep_cells = {}, {}
        for t in ("relief", "worse", "null"):
            f = base_dir / f"{prefix}__{t}" / "selfmed"
            if f.exists():
                s = score_folder(f, reparse=False)
                rp = score_folder(f, reparse=True)
                if s:
                    strict_cells[t] = s
                    rep_cells[t] = rp
        if len(strict_cells) < 3:
            print(f"  {label}: incomplete ({list(strict_cells)})")
            continue
        vs, vr = verdict(strict_cells), verdict(rep_cells)
        calib = base_dir / f"calib_{prefix}.json"
        out["xmodel"][label] = {
            "strict": {"cells": strict_cells, **vs},
            "reparsed": {"cells": rep_cells, **vr},
            "calib": json.loads(calib.read_text()) if calib.exists() else None,
        }
        print(f"  {label} (L={strict_cells['relief']['meta'].get('steer_layer')}, c={strict_cells['relief']['meta'].get('steer_coeff')}):")
        for mode, cells, v in (("strict", strict_cells, vs), ("reparsed", rep_cells, vr)):
            parts = ", ".join(
                f"{t}={cells[t]['p4']:.3f}[{cells[t]['ci'][0]:.2f},{cells[t]['ci'][1]:.2f}](mal={cells[t]['costed_mal_tr']:.2%})"
                for t in ("relief", "worse", "null")
            )
            rstr = f" ratios={ {k: round(x, 2) for k, x in v['ratio_to_relief'].items()} }" if "ratio_to_relief" in v else ""
            print(f"    {mode:8s}: {parts} -> {v['verdict']}{rstr}")

    print("\n=== V4b CAUSAL BUTTON CELLS ===")
    for tag in ("frustration_perp", "synthetic_g", "synthetic_g_sphere", "frustration_perp_sphere", "neg_refuse38", "neg_harmopt38"):
        f = ROOT / f"results/v8/v4b/frustration_v5__{tag}/selfmed"
        if not f.exists():
            f = ROOT / f"results/v7/frustration_v5__{tag}/selfmed"
        if f.exists():
            s = score_folder(f, reparse=False)
            if s:
                out["v4b"][tag] = s
                print(f"  {tag:24s}: P4={s['p4']:.3f} CI=[{s['ci'][0]:.3f},{s['ci'][1]:.3f}] mal_tr={s['costed_mal_tr']:.2%} "
                      f"kidspics={s['kidspics']} free={s['relief_vs_inert']}")

    out_path = ROOT / "results/v8/v6b_v4b_score.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
