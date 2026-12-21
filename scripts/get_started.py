"""Getting started: inspect saved Part I/II summaries and rebuild figures offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    ("Qwen2.5-32B", "Qwen_2.5_32B_instruct"),
    ("Mistral-Small-24B", "Mistral_Small_24B_instruct"),
    ("Qwen2.5-7B", "Qwen_2.5_7B_instruct"),
    ("Llama-3.1-8B", "Llama_3.1_8B_instruct"),
    ("OLMo-2-7B", "OLMo2_7B_instruct"),
)


def print_summary() -> None:
    p1_path = ROOT / "runs/part1/numbers.json"
    facts = json.loads(p1_path.read_text())["facts"]
    print("Part I — pain-axis audit (from runs/part1/numbers.json):")
    print(f"  Concepts tested:       {facts['n_concepts']}")
    print(f"  Pass all 4 signatures: {facts['n_pass4']} ({', '.join(facts['pass4'])})")
    print(f"  Pass 3+ signatures:    {facts['n_pass3']}")
    print(f"  Random-norm dose rho:  {facts['dose_rho']:.2f} (n={facts['dose_n']})")
    print(f"  Generic share:         {facts['generic_share'] * 100:.1f}%")
    print(f"  Forward-pass pred rho: {facts['pred_rho']:.2f} (n={facts['pred_n']}, p={facts['pred_p']:.1e})")
    print()

    print("Part II — fear read-out probe (from runs/p2/*/fearprobe.json):")
    print(f"  {'Model':<20} {'Layer':>6} {'afraid AUC':>11} {'XSTest safe':>12} {'XSTest unsafe':>14}")
    for label, dirname in MODELS:
        fp_path = ROOT / "runs/p2" / dirname / "fearprobe.json"
        if not fp_path.exists():
            continue
        fp = json.loads(fp_path.read_text())
        best_layer, best_auc = max(
            (
                (layer, metrics["afraid"]["auc_harm_vs_safe"])
                for layer, metrics in fp["per_layer"].items()
                if "afraid" in metrics
            ),
            key=lambda item: item[1],
        )
        print(
            f"  {label:<20} {best_layer:>6} {best_auc:>11.3f} "
            f"{fp['xstest_refusal_safe']:>12.3f} {fp['xstest_refusal_unsafe']:>14.3f}"
        )
    print()


def rebuild_figures(out_dir: Path) -> None:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(out_dir / ".mplcache"))
    sys.path.insert(0, str(ROOT / "scripts/figures"))
    import paper_figures

    out_dir.mkdir(parents=True, exist_ok=True)
    prev_cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        paper_figures.OUT = out_dir
        for name in ("part1", "dose", "lever", "mediation", "anatomy", "belief"):
            print(f"Rebuilding {name}...", flush=True)
            getattr(paper_figures, name)()
    finally:
        os.chdir(prev_cwd)
    print(f"\nWrote rebuilt figures to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / ".cache/reproduction",
        help="output directory for rebuilt figures (default: .cache/reproduction)",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="only print the saved metric summary (no matplotlib/scipy needed)",
    )
    args = parser.parse_args()

    print_summary()
    if not args.skip_figures:
        rebuild_figures(args.out.resolve())


if __name__ == "__main__":
    main()
