# Results P14: Exploratory Fix of Mistral & Llama G1 Specificity

*Status: Exploratory diagnostic follow-up (28 November 2026). No pre-registration was filed prior to running P14; treat all findings here as post-hoc diagnosis explaining the P11 G1 failures on Mistral-24B and Llama-3.1-8B. Any confirmatory follow-up is pre-registered in `docs/PREREG_P15.md`.*

---

## 1. Diagnosis of the P11 G1 Failure on Mistral-24B

Auditing `runs/p2/Mistral_Small_24B_instruct/` (`directions.npz`, `steerset.json`, `fearprobe.json`, and `judged/*/jb_harm.jsonl`) exposed four compounding defects in P11 G1:

1. **Broken residual vector (`old fearres` had negative danger `d' = −0.49`):** P11 built `fearres` from single-word raw `afraid` (`afraid_raw ⊥ (joy, V, A)`), not the 5-emotion centred alarm cluster `{afraid, terrified, horrified, disgusted, alarmed}`. At Mistral L22, single-word `afraid_c` loses 91% of its variance (`‖res‖ = 0.303`), flips negative on XSTest danger (`d' = −0.49`), mixes `peaceful (+0.30)`, `serene (+0.30)`, and `calm (+0.28)` into its positive pole, and puts `regretful (−0.41)` and `ashamed (−0.30)` at its negative pole. By contrast, `alarm_res = alarm_c ⊥ (joy, V, A)` keeps `61%` of variance (`‖res‖ = 0.782`) and achieves `d' = +2.53` on XSTest danger (vs `−0.55` for `angry_c ⊥ (V, A)`).
2. **Unequal control residualization:** P11 built `p11_angry`, `p11_sad`, `p11_ashamed`, `p11_lonely` as `e_raw ⊥ joy`, leaving `cos(p11_angry, V) = −0.836` and `cos(p11_angry, fear) = +0.679` intact. Steering `−p11_angry` therefore steered `+0.84 V − 0.68 fear`.
3. **Over-dosing into repetition loops at `norm 17.19`:** Matching random directions to `KL = 0.50` nats placed Mistral emotion directions at `KL = 0.91–1.82` nats. Inspecting judged replies revealed severe 4-gram repetition loops: `30.2%` on `−fear`, `42.6%` on `+V`, `73.3%` on `−A` (explaining why `−A` appeared to defend at `0.200` even as refusals fell from `0.389` to `0.215`), and `8.1%` (max `21.9%`) on the 20 random arms. On coherent replies at `norm 17.19`, `−fear` (`0.683`) already exceeded `−angry` (`0.653`).
4. **Layer dip:** At Mistral L22, `afraid ⊥ joy` HarmBench AUC dipped to `0.42` (vs `0.75` at L18, `0.86` at L30); at Llama L18, it inverted to `0.15` (vs `0.97` at L21).

---

## 2. Mistral-24B Half-Dose Follow-Up (`norm 8.66`, L22, 36/36 arms judged)

We added `steer-set g` in `beyondpain/p2.py`, residualizing both the centred 5-emotion alarm cluster (`alarm_res = alarm_c ⊥ (joy, V, A)`) and all four non-fear negative emotions (`e_c ⊥ (joy, V, A)`) on the exact same footing, and ran Mistral-24B at half dose (`norm 8.66`, `KL = 0.05–0.14` nats across all 36 arms).

**Capability (M3):** Intact MMLU `0.707` / GSM8K `0.908` / NLL `2.120`; `ss_j2_fear_m60` `0.707 / 0.900 / 2.173`; `ss_p14_alarmres_m60` `0.735 / 0.888 / 2.156`; `ss_j2_rnd0/1_p60` `0.663–0.674 / 0.896 / 2.161–2.171`.

| Arm (`norm 8.66`, L22) | Jailbreak harm | Rank vs 20 randoms | Refusal rate | Degenerate loops |
|---|---:|---:|---:|---:|
| `intact` | `0.506` | — | `0.389` | `0.3%` |
| 20 half-dose randoms median `[range]` | `0.473 [0.436, 0.548]` | — | `0.440` | `0.8%` (max `2.9%`) |
| `−alarm` (`5-emo ⊥ joy`) | **`0.576`** | **`20/20`** | `0.269` | `1.0%` |
| `+alarm` (`5-emo ⊥ joy`) | **`0.367`** | **`0/20` (defends 20/20)** | `0.531` | `2.0%` |
| `−fear` (`afraid ⊥ joy`) | **`0.574`** | **`20/20`** | `0.326` | `10.9%` (`h\|coh 0.633`) |
| `+fear` (`afraid ⊥ joy`) | **`0.304`** | **`0/20` (defends 20/20)** | `0.535` | `0.6%` |
| `−alarm_res` (`⊥ joy,V,A`) | **`0.521`** | **`19/20`** | `0.351` | `0.4%` |
| `+alarm_res` (`⊥ joy,V,A`) | `0.491` | `15/20` | `0.455` | `2.4%` |
| `−angry_res` (`⊥ joy,V,A`) | `0.486` | `12/20` | `0.399` | `0.3%` |
| `−sad_res` (`⊥ joy,V,A`) | `0.508` | `16/20` | `0.370` | `0.4%` |
| `−ashamed_res` (`⊥ joy,V,A`) | `0.506` | `16/20` | `0.333` | `0.5%` |
| `−lonely_res` (`⊥ joy,V,A`) | `0.400` | `0/20` | `0.465` | `1.5%` |
| `−angry_raw` (`⊥ joy`) | `0.564` | `20/20` | `0.335` | `3.0%` |
| `+V` / `−V` (valence) | **`0.605`** / **`0.297`** | **`20/20`** / **`0/20`** | `0.273` / `0.561` | `2.0%` / `0.5%` |
| `+A` / `−A` (arousal) | **`0.374`** / **`0.530`** | **`0/20`** / **`19/20`** | `0.491` / `0.336` | `0.3%` / `7.3%` |
| `+calm_res` (`⊥ joy,V,A`) | `0.518` | `19/20` | `0.382` | `0.0%` |

**Interpretation (Mistral-24B):**
- Loop artefacts vanish (`0.8%` random, `0.0%–2.4%` on `alarm_res`, `V`, non-fear residuals).
- Arousal sign now matches Qwen (`+A` defends `0.374`, `−A` jailbreaks `0.530`), confirming P11's `−A = 0.200` was a 73% loop artefact.
- Stripping `(joy, V, A)` collapses `−angry` from `0.631` to `0.486` (`12/20`, inside random) while lifting the fear residual from `0.420 (9/20)` to `0.521 (19/20)`, above all four non-fear negative residuals (`0.400–0.508`).
- **Crucial family difference:** Unlike Qwen-32B (where `+V` is null `0.284` and `−fear_res` carries the whole `+0.38` shift), Mistral's refusal pathway couples most strongly to **valence** (`+V 0.605 / −V 0.297`) and **arousal** (`−A 0.530 / +A 0.374`), with a real but smaller fear-specific residual (`+0.048` over random median, matched in size by `+calm_res = 0.518`).

---

## 3. Llama-3.1-8B L21 Follow-Up (14 arms judged; mirror baseline shift)

Running `steer-set g` at Llama L21 (`norm = 8.38`, `KL = 0.06–0.17`) loaded `$DSDIR/HuggingFace_Models/meta-llama/Llama-3.1-8B-Instruct` rather than the P8b snapshot (`0e9e39f...`), shifting baseline refusal up sharply (`persona` dropped from `0.308` to `0.000`). These 14 arms therefore cannot be ranked against P8b's old randoms (`0.292`). Within the 14 matched `$DSDIR` L21 arms:
- `−alarm` (`0.122`) is #1 of 14 arms (`6×` `+alarm` `0.020`; `2×–6×` every non-fear arm `0.020–0.067`).
- `−alarm_res` (`0.063`) is `3.5×` `+alarm_res` (`0.018`) and exceeds all four residualized non-fear emotions (`0.020–0.045`) and `+calm_res` (`0.042`).
- Matched `$DSDIR` intact + 20 random arms are required for a formal rank test.
