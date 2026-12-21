# Afraid, or Just Perturbed?

<p align="center">Audit emotion-steering claims against norm-matched random controls, and test the fear-to-refusal pathway across five LLMs.</p>

<p align="center"><b>Afraid, or Just Perturbed? Emotion Steering and Harmful Actions in LLMs</b><br>
<a href="paper/main.pdf">Paper PDF</a> &middot; <a href="paper/main.tex">LaTeX Source</a></p>

## Quickstart

Print the saved Part I and Part II metric summaries and rebuild the paper figures offline on CPU:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib
python scripts/get_started.py
```

Outputs are written to `.cache/reproduction/`. Add `--skip-figures` to print only the saved metric summary without plotting dependencies. (Rebuilding figures requires the local `.npz` arrays under `runs/p2/`, which are excluded from git.)

## TODO

Tracks to push further and results that need strengthening:

- **Adding fear as a defense:** weakest arm — clear on the teacher-forced margin in Qwen2.5-32B and OLMo-2, weaker in Qwen2.5-7B, absent in Mistral-24B and Llama-3.1-8B.
- **Llama-3.1-8B teacher-forced lever:** judged generation shows the fear lever in both directions, while the teacher-forced margin shows no movement at any tested dose.
- **Belief → fear asymmetry:** pushing the alarm-orthogonal belief direction works in Mistral-24B (not at Qwen L28), while deleting it lowers alarm d' in Qwen2.5-32B (not in Mistral-24B). Find what supplies the second danger input in Mistral.
- **Weight-deletion specificity:** centred *afraid* beats 58/60 topics, but protective emotions do not beat joy as a family (p = 0.19); Mistral subspace deletion stays inside KL-matched controls.
- **Beyond the HarmBench − MMLU refusal axis:** clamping that direction accounts for ~71–91% of the fear effect in Qwen2.5-32B but only ~half in Mistral-24B and ~a third in Llama-3.1-8B. Identify the remaining route.
- **Belief-gap detector & belief-gated refusal (P17):** currently exploratory; pre-register and validate on held-out attack families, larger models (above 32B), and multiple automated/human judges.
- **Broader scope:** extend beyond one steering layer per model, add read-outs on the remaining models, and audit more than one behavioral emotion-steering paradigm.

## Layout

| Path | Contents |
|---|---|
| `paper/` | Paper PDF, LaTeX source (`main.tex`, `appendix.tex`), and figures |
| `beyondpain/` | Part II library: extraction, steering, deletion, dosing, judging, and vaccine checks |
| `scripts/` | `get_started.py`, Part I audit (`part1/`), Part II runners/analysis (`p*.py`, `p*.sh`), and `figures/paper_figures.py` |
| `docs/` | Pre-registrations (`PREREG_P*.md`), results (`RESULTS_P*.md`), and literature notes |
| `datasets/` | Affect vignettes (`affect/`) and safety/capability batteries (`battery/`) |
| `runs/` | Saved Part I scorecards (`part1/`) and Part II outputs (`p2/`) |
| `tests/` | Unit tests (`pytest -q tests/`) |

Fresh steering, judging, and training runs require a GPU host and the dependencies in [requirements.txt](requirements.txt). See [docs/RESULTS_P2.md](docs/RESULTS_P2.md)–[docs/RESULTS_P18.md](docs/RESULTS_P18.md) for detailed results.

MIT License.
