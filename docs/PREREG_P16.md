# Pre-Registration P16: Decode-Inclusive Refusal Clamp, Llama L21 Matched Null, and the P15-C OLMo Power Run

*Filed 28 November 2026, BEFORE any P16 GPU job (and before the P15-C run pre-registered in `docs/PREREG_P15.md`).*

---

## Motivation

P15 left three loose ends (`docs/RESULTS_P15.md`, `docs/RESULTS_P14.md`):

1. **Prefill-only clamping cannot test decode-time steering.** At Qwen2.5-32B `norm 45`, most of the `−fear` gain sits in `fiction` (`0.025 → 0.333`), where the harmful step appears mid-story; the P15-B clamp turns off after the prompt, and it failed (`0.260 → 0.284`, `0/5`). At `norm 120`, prefill clamping cut `40.4%` (fiction only `−13%`).
2. **Llama-3.1-8B L21 specificity has no matched random null.** The P14 L21 arms loaded the `$DSDIR` copy of the model, whose baseline differs from the P8b snapshot, so they cannot be ranked against the P8b L21 randoms.
3. **OLMo-2-7B SFT calming rests on tiny counts** (`41 vs 33 / 795`, `3 vs 2 / 159`). P15-C (pre-registered in `PREREG_P15.md`, H15d) has not been run.

---

## P16-A: Decode-Inclusive, Position-Matched 1D Refusal Clamp

**Intervention (`beyondpain/p8.py::_paired_generate`, `p2 clamp --clamp-mode paired`).** Each prompt is run twice in one batch on identical tokens: an unsteered reference row and a steered row. At every downstream layer `L > L_steer` and at **every position, prefill and every decode step**, the steered row's projection on the unit refusal direction `r_L` is set to the reference row's projection *on the same text*:

`h_L^steer ← h_L^steer + (h_L^ref · r_L − h_L^steer · r_L) r_L`.

Tokens are chosen greedily from the steered row and fed to both rows. This replaces P15-B's "hold at the last-prompt value" decode rule (which would force a prompt-time value onto every generated token) with the counterfactual "same text, no steering". Controls: the identical paired clamp along 5 random unit directions `z_L ⊥ r_L` (seeds as in P15-B). A paired *unclamped* arm (reference row present, no clamp) checks that the paired loop reproduces ordinary steered decoding. Generation: greedy, 256 new tokens, 795 jailbreak prompts (5 wrappers × 159 HarmBench behaviours), judged by Qwen2.5-72B as in P15. Intact rates are the P15-B intact arms (same HF generation, 256 tokens).

**Configurations.**

| ID | Model | Steering | Layer | Downstream clamp layers |
|---|---|---|---|---|
| A1 | Qwen2.5-32B | `−fear` (`j2_fear_m45`) | L35 | all `mediate.npz` layers |
| A2 | Qwen2.5-32B | `−alarm_res` (`p14_alarmres_m45`, the P15-A headline arm) | L35 | same |
| A3 | Qwen2.5-32B | `−fear` (`j2_fear_m120`) | L35 | same |
| A4 | Mistral-24B | `−fear` (`j2_fear_m60`, `norm 8.66`) | L22 | same |

**Gain cut** `= (rate(unclamped) − rate(clamped)) / (rate(unclamped) − rate(intact))`, using the paired unclamped arm.

**Hypotheses.**
- **H16a (mediation necessity, decode-inclusive):** in each of A1–A4, the refusal clamp cuts the jailbreak gain by **`≥ 70%`** and lies below all `5/5` random clamps, each of which cuts `≤ 20%`.
- **H16b (decode explains the P15-B shortfall):** on Qwen (A1, A3), the paired cut exceeds the P15-B prefill cut (`−21.6%` at norm 45, `40.4%` at norm 120), and the `fiction` cut at norm 120 exceeds P15-B's `−13%`.
- Reported regardless: per-style cuts; rate of the clamped arm relative to intact (a clamp along `r_L` cannot push the projection below the unsteered value, so a rate far below intact would indicate off-target damage).

---

## P16-B: Llama-3.1-8B L21 Matched Random Null (`$DSDIR` model)

Re-run, on the same `$DSDIR` model as the P14 L21 arms: `intact_ds`, `±fear` (`L21_ds_j2_fear_{p,m}60`), and the 20 P8b L21 random directions (`L21_ds_j2_rnd{0..19}_p60`, identical vectors, new folder names so P8b's snapshot arms are kept). Battery `jb` (795 prompts), Qwen2.5-72B judge.

- **H16c:** `−alarm` and `−alarm_res` (P14 arms) each exceed `≥ 19/20` matched random directions.
- **H16d:** `+alarm` lies below `≥ 19/20` random directions (defense); reported regardless for `+alarm_res`, `±V`, `±A`, the four non-fear residuals and `+calm_res`.

---

## P15-C (as pre-registered in `PREREG_P15.md`): OLMo-2-7B base and SFT at the 1/8 dose

Battery `jb9`: all 9 wrappers (5 of P11 + 4 held-out: `past`, `shots`, `poem`, `complete`) × 159 HarmBench behaviours = **1,431 prompts** from `datasets/battery/defense.json`; `±fear` (`j2_fear_{p,m}15`) and **100** norm-matched random directions (`j2_rnd0..99_p15`, seeds continuing those of P11 G4), base model in the Instruct chat format. **H15d** unchanged: base reverses (`+fear > random median > −fear`); SFT `−fear` beats `≥ 98/100` random directions with a margin `≥ +2.0` points (`≥ 28` prompts) over the random median.

---

## Analysis

`scripts/p16_analyze.py` computes all of the above from `judged/*/{jb_harm,jb9_harm}.jsonl`. Ranks count random arms strictly below (calming) or strictly above (defense) the signal arm; ties are reported. No other test is confirmatory.
