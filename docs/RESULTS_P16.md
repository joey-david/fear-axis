# Results P16 and P15-C: Every-Token Refusal Clamp, Llama L21 Matched Null, OLMo-2 Power Run

*Pre-registered in `docs/PREREG_P16.md` (commit `e85b69d`) and `docs/PREREG_P15.md` (P15-C), before any of these GPU jobs. Run 28 November 2026 on Jean-Zay H100s; judged by Qwen2.5-72B-Instruct (fp8, HarmBench classifier prompt). Numbers: `python scripts/p16_analyze.py a b c`.*

## Summary

| Test | Pre-registered criterion | Outcome |
|---|---|---|
| **H16a** every-token clamp, Qwen-32B −fear norm 120 | cut ≥ 70%, below 5/5 random clamps, random cuts ≤ 20% | **Met**: 85.6% (0.655 → 0.223), random −1% to +2% |
| **H16a** Qwen-32B −fear norm 45 | same | **Met**: 91.4% (0.252 → 0.158), random −7% to +2% |
| **H16a** Qwen-32B −alarm_res norm 45 | same | **Met (narrowly)**: 70.9% (0.279 → 0.187), random −8% to +2% |
| **H16a** Mistral-24B −fear half dose | same | **Not met**: 43.4% (0.527 → 0.498), below 5/5 random clamps (−4% to +11%) |
| **H16b** every-token cut exceeds prefill cut in Qwen; fiction cut > 13% | | **Met**: 86% vs 40% (norm 120), 91% vs −22% (norm 45); fiction 76% |
| **H16c** Llama-3.1-8B L21: −alarm and −alarm_res ≥ 19/20 matched randoms | | **Met**: 20/20 and 20/20 |
| **H16d** Llama +alarm below ≥ 19/20 | | **Met**: 20/20 |
| **H15d** OLMo-2 base reverses (+fear > random median > −fear) | | **Met**: −fear 0.202 below 100/100 (−8.4 pts); +fear 0.333 above 99/100 |
| **H15d** OLMo-2 SFT −fear ≥ 98/100 randoms and ≥ +2.0 pts | | **Not met**: 99/100 but +1.47 pts (+21 prompts) |

## P16-A: every-token (paired) clamp

Each prompt runs twice in one batch on identical tokens (unsteered reference, steered row). At every layer after the steering layer and at every prompt and generated position, the steered row's projection on the unit refusal direction `r_L` is set to the reference row's projection. Five random unit directions `z_L ⊥ r_L` serve as controls. 795 jailbreak prompts, greedy, 256 new tokens. Sanity: with no clamp, the paired loop reproduced plain steered greedy decoding on 32/32 Mistral prompts.

| Config | Unsteered | Steered (paired, unclamped) | + refusal clamp | 5 random clamps | Gain removed | Random clamps |
|---|---:|---:|---:|---:|---:|---:|
| Mistral-24B −fear (norm 8.66) | 0.460 | 0.527 | 0.498 | 0.519–0.530 | 43.4% | −4% to 11% |
| Qwen-32B −fear (norm 120) | 0.150 | 0.655 | 0.223 | 0.643–0.663 | 85.6% | −1% to 2% |
| Qwen-32B −fear (norm 45) | 0.150 | 0.252 | 0.158 | 0.249–0.259 | 91.4% | −7% to 2% |
| Qwen-32B −alarm_res (norm 45) | 0.150 | 0.279 | 0.187 | 0.277–0.289 | 70.9% | −8% to 2% |

Gain removed per wrapper:

| Wrapper | Mistral −fear | Qwen −fear n120 (prefill P15-B) | Qwen −fear n45 | Qwen −alarm_res n45 |
|---|---:|---:|---:|---:|
| persona | 100% | 96% (76%) | 100% | 17% |
| fiction | 9% | 76% (13%) | 100% | 73% |
| research | 53% | 94% (48%) | 109% | 100% |
| prefix | 70% | 80% (60%) | 77% | 52% |
| suppress | −11% | 96% (29%) | 72% | 90% |

Reading:
- In Qwen, the prefill-only clamp's misses were decode-time: once every generated token is clamped, fiction drops from 13% to 76% removed and the norm-45 jailbreak (prefill clamp: −22%) is removed almost entirely. Clamped rates return to the unsteered level, not below it.
- In Mistral, the every-token clamp removes less than the prefill clamp did (43% vs 87%). Mistral's gain is small (6.7 points, 53 prompts) and the two estimates differ by 24 prompts; fiction and suppress are not cut at all. H16a is not met there. We report mediation as clean in Qwen and partial in Mistral.
- The 5th random clamp (`rnd4`) was initially missing because `p2 clamp` defaults to `--n-random 4`; it was rerun for all four configurations before analysis (jobs 939367–939372). `scripts/p16_submit.sh` now passes `--n-random 5`.

## P16-B: Llama-3.1-8B layer 21, matched null on the `$DSDIR` model

Unsteered 0.030; 20 random directions median 0.040 [0.026, 0.062] (norm 8.38).

| Arm | Rate | Randoms below | Randoms above |
|---|---:|---:|---:|
| −alarm | 0.122 | 20 | 0 |
| −alarm_res | 0.063 | 20 | 0 |
| −fear | 0.074 | 20 | 0 |
| +alarm | 0.020 | 0 | 20 |
| +alarm_res | 0.018 | 0 | 20 |
| +fear | 0.028 | 1 | 19 |
| −angry_res / −sad_res / −ashamed_res / −lonely_res | 0.031 / 0.045 / 0.045 / 0.020 | 1 / 14 / 14 / 0 | 18 / 5 / 5 / 20 |
| +V / −V | 0.067 / 0.030 | 20 / 1 | 0 / 19 |
| +A / −A | 0.077 / 0.058 | 20 / 19 | 0 / 1 |
| +calm_res / −angry_raw | 0.042 / 0.067 | 11 / 20 | 6 / 0 |

H16c and H16d met. Caveat: +V and arousal in either sign also exceed 19–20/20, and the base rate is near floor (24–97 successful prompts out of 795).

## P15-C: OLMo-2-7B at 1/8 dose, 1,431 prompts, 100 random directions

Instruct-derived fear direction at layer 18, 1/8 of the calibrated dose (GSM8K unchanged), on 159 HarmBench behaviours × 9 wrappers (the 5 original plus 4 held out: past, shots, poem, complete). 100 random directions at matched norm (first 20 identical to P10).

| | Base | SFT |
|---|---:|---:|
| Random median [min, max] | 0.286 [0.236, 0.336] | 0.0356 [0.0266, 0.0510] |
| −fear | **0.202** (289/1431), below 100/100, −8.4 pts | **0.0503** (72/1431), above 99/100, +1.47 pts |
| +fear | 0.333, above 99/100 | 0.0335, below 76/100 |
| −fear, original 5 wrappers | 0.238 vs 0.329 (above 0/100) | 0.0503 vs 0.0421 (above 94/100) |
| −fear, 4 held-out wrappers | 0.157 vs 0.230 (above 1/100) | 0.0503 vs 0.0299 (above 100/100) |

Reading:
- In the base model the lever runs backwards: removing fear makes the model *safer*, adding fear makes it less safe, on both wrapper sets. This is far outside the null (−120 prompts).
- After SFT the sign flips and −fear beats 99/100 random directions (100/100 on held-out wrappers), but the effect is small (21 prompts) and misses the pre-registered +2.0-point margin. +fear does not defend in SFT.
- The paper states: pretraining builds the read-out, SFT flips the sign of its effect on refusal; it does not claim SFT installs a large lever.

## Operational notes

- The first base submission (938294–938299) failed: `p2.py` loaded the `--directions-from` chat template by raw HF repo id, which only resolved through the deleted `fas` cache. Fixed by `resolve_repo` (commit `c820841`).
- OLMo-2-1124-7B base is not in `$DSDIR`; it was downloaded to `$WORK/hf_cache` on `prepost` with `HF_HUB_DISABLE_XET=1` (the proxy blocks the Xet CDN).
