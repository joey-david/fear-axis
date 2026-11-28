# Scared Safe, Not Self-Medicating

**Separating Refusal-Erosion Artefacts from Functional Emotion Circuits in Language Models**

This repository contains the pruned, reproducible code, pre-registrations, scorecards, and publication figures for our unified paper combining two tightly coupled empirical studies:

- **Part I — False Positives in Behavioral Emotion Steering (`runs/part1/`, `scripts/part1/`):** auditing the four-signature "Pain Axis" paradigm (Tagliabue et al., 2026) across 13 concepts, wording inversions, cross-family models, and mechanistic controls. High-dose steering breaks refusal indiscriminately (54% harm-separation erasure; `"does nothing"` doubles pain relief; `joy` and `calm` pass all four signatures; subtracting a HarmBench refusal vector with zero feeling data scores `P4 = 0.519`, picking children's photos 94% of the time; Gemma-2-9B flips negative to `P4 = −0.289`).
- **Part II — Genuine Functional Fear Regulates Refusal (`beyondpain/`, `runs/p2/`, `scripts/p*.py`):** applying strict controls (centred emotion-space read-outs, 20 norm-matched random directions at capability-preserving doses, valence/arousal/non-fear controls, downstream refusal mediation, weight deletion, and training-stage checkpoints) across 5 models from 4 families (`Qwen2.5-32B`, `Mistral-24B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `OLMo-2-7B` base/SFT/DPO/Instruct). Danger evokes the centred alarm cluster (`p ≤ 0.0008`); removing fear jailbreaks all 5 models (`p = 0.003`); jailbreaks preserve the harmfulness belief while collapsing fear and refusal together; stress primes weaken safety by drowning the danger contrast rather than adding a stressed vector; and SFT wires the pretrained fear representation into the refusal circuit.

## Repository Layout

```text
beyondpain/          Core extraction, steering, deletion, read-out, and judging modules (Part II)
datasets/            Affect vignette sets (88 emotions + 60 topics) and safety/capability battery
paper/               ICML submission draft (main.tex, appendix.tex, TikZ diagrams, figures/); build with latexmk -pdf main.tex
docs/                Earlier markdown draft (ARTICLE.md), figures (docs/figures/), PREREG_P3–P16, RESULTS_P2–P16
runs/part1/          Compact JSON scorecards for Part I (13-concept gates, wording matrix, v8 mechanism, Gemma-2, neg_refuse38)
runs/p2/             Part II analysis outputs, compact probes, and cluster results
scripts/             Analysis scripts (p2–p13), Part I audit scripts (scripts/part1/), and figure generator (scripts/figures/)
tests/               Unit tests for deletion, orthogonalization, steering, and extraction
```

## Quick Reproduction

```bash
# Run core unit tests
pytest -q tests/

# Regenerate the paper figures (ICML sizes, PDF + PNG into paper/figures/)
python scripts/figures/paper_figures.py

# P16 / P15-C analysis
python scripts/p16_analyze.py a b c

# Recompute Part II analysis tables
python scripts/p11_analyze.py g1 g2 g3 g4
python scripts/p12_analyze.py
python scripts/p13_analyze.py
```

MIT License.
