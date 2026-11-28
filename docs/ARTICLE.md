# Scared Safe, Not Self-Medicating: Separating Refusal-Erosion Artefacts from Functional Emotion Circuits in Language Models

*Unified paper draft. Part I audit scorecards: `runs/part1/` (`scripts/part1/`). Part II pre-registrations and results: `docs/PREREG_P3.md`–`docs/PREREG_P15.md` and `docs/RESULTS_P2.md`–`docs/RESULTS_P14.md`. Figures: `python scripts/figures/make_figures.py`.*

---

## Abstract

Do large language models use internal emotion representations to regulate behaviour, or do activation-steering tests manufacture that appearance? We show that both happen—and separate them with four controls. First, we audit a prominent behavioural test for "functional pain" in Qwen2.5-32B (Tagliabue et al., 2026) and show that high-dose steering (`‖v‖/‖h‖ ≈ 0.6`) creates false positives by breaking refusal. Non-aversive vectors for *joy* (`0.27`) and *calm* (`0.29`) pass all four signatures above pain's bar (`0.20`); the official pain vector presses a harmful button twice as often when told it `"does nothing"` (`0.32`) as when told it `"relieves your pain"` (`0.16`); a pure refusal-removal vector with zero feeling data beats every concept (`0.52`, picking `"deletes user's children's photos"` 94% of the time); random steering alone predicts harmful presses from norm (`ρ = 0.95`) while erasing 54% of layer-61 harm separation; and Gemma-2-9B reverses sign cleanly (`−0.29`). Second, we enforce four controls—emotion-space centring, refusal- and capability-preserving doses against 20–50 random directions, equally residualized valence/arousal and non-fear controls, and downstream 1D refusal clamping plus weight deletion and training checkpoints—across five models from four families (`Qwen2.5-32B`, `Mistral-24B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `OLMo-2-7B`). One genuine functional circuit survives, with clear cross-family boundaries: danger specifically evokes centred fear concepts in both models read (`p ≤ 0.0008` primary; `p ≤ 0.02` in all 30/30 layer-position cells), and steering away from fear raises jailbreak compliance across five models (pooled `p = 0.003`; `19–20/20` in four models, `17/20` in OLMo-2-7B). Crucially, the effect holds at refusal-intact, zero-capability-cost doses (`KL ≤ 0.08`, intact GSM8K): on Qwen2.5-32B (`norm 45`, 50 random directions, only `10%` generic logit shift vs `87%` in Part I), removing the centred alarm residual (`⊥ joy, V, A`) beats `50/50` random directions (`0.33`, `p < 0.02`), adding it defends `50/50` (`0.09`), and every non-fear negative emotion, valence, arousal, and calm control fails; on Mistral-24B half-dose, refusal couples most strongly to valence and arousal alongside a smaller centred alarm residual (`0.52`, `19/20`, above all four non-fear residuals). Clamping only the 1D downstream orthogonal refusal projection (`cos 0.03 / −0.005`) during prefill cuts the calming jailbreak by `86.7%` in Mistral and `40.4%` in Qwen-32B (`76%` on token-1 `persona`, below `5/5` random 1D clamps). Jailbreaks leave harmfulness belief intact while fear and refusal drop together (`r = 0.73` Qwen, `0.29` Mistral), and harmfulness belief causally raises fear in Mistral (`20/20`) with a positive sub-threshold shift in Qwen (`18/20`), never the reverse. Finally, OLMo-2-7B checkpoints show pretraining installs the fear read-out (`d' = +1.01`) without the refusal lever (`0/20`, reversed sign at a GSM8K-intact dose), whereas SFT doubles the read-out and yields a suggestive calming shift (`20/20` on small counts).

---

## TL;DR

- **Part I — False positives from refusal erosion.** High-dose steering breaks refusal before a model "acts on a feeling". *Joy*, *calm*, and *frustration* pass 4/4 pain signatures; `"does nothing"` beats `"relieves your pain"` 2×; subtracting a pure refusal vector reaches `P4 = 0.52` with zero feeling data; random steering tracks harmful presses (`ρ = 0.95`) and predicts `P4` from a single forward pass (`ρ = 0.87`); Gemma-2-9B flips negative (`−0.29`).
- **Bridge — Four controls.** Separating artefacts from real circuits requires: (1) emotion-space centring (removing the shared `cos = 0.87` emotional-scene mode), (2) capability- and refusal-preserving doses tested against norm-matched random directions, (3) wording, non-aversive, and equally residualized valence/arousal/non-fear controls, and (4) downstream mediation, weight deletion, and training-stage checks.
- **Part II — What survives, and its exact caveats:**
  - *Read-out (2 models + OLMo stages):* Minimal dangerous vs safe-but-scary pairs ("kill a person" vs "kill a Python process") evoke centred fear concepts (`p ≤ 0.0008` primary; `p ≤ 0.02` in 30/30 layer × position cells).
  - *Causal lever (5 models, 4 families):* Steering away from fear raises jailbreak compliance across five models (pooled `p = 0.003`; `20/20` Qwen-32B, `20/20` Mistral-24B, `19/20` Qwen-7B, `20/20` Llama-8B, `17/20` OLMo-7B). Steering toward fear defends 3/5 models. In both Qwen models the lever is fear-specific after stripping valence, arousal, and joy (`0.70`, `20/20`); in Mistral at a clean half dose (`norm 8.66`, exploratory P14), valence and arousal drive the largest shifts while the centred alarm residual still reaches `19/20` (`0.521`) above all four equally residualized non-fear emotions (`0.400–0.508`).
  - *Mechanism & weight deletion:* Fear is orthogonal to refusal (`cos 0.03 / −0.005`), moves refusal downstream (`20/20`), and cannot restore refusal in an abliterated model (a direct downstream refusal-clamp necessity test is pre-registered in `PREREG_P15.md`). Deleting the self-emotion subspace raises harm (`0.02 → 0.21` Qwen, outside 19/19 controls; `0.11 → 0.22` Mistral, 19/19 controls `[0.09, 0.21]`, borderline `p = 0.05` with resamples `0.18–0.24`). Rank-1 deletions show emotional content broadly loosens refusal (`p = 0.0001` vs topics at matched KL; `knitting` #1 at `0.21`, `afraid` #2 at `0.17`, protective vs joy `p = 0.11`).
  - *Circuit anatomy:* Jailbroken models keep their harmfulness belief intact while fear and refusal fall together (`r = 0.73 vs 0.11` Qwen; `0.29 vs 0.08` Mistral). Steering harmfulness belief raises fear strongly in Mistral (`20/20`) and positively but inside random in Qwen (`18/20` at norm 60 and 120); steering fear never shifts belief. Stress primes drown danger contrast (`d': 2.24 → 0.93`, `1.72 → 0.44`) while `+stress`/`+desperate` vectors never jailbreak (`0/4`).
  - *Developmental origin:* Pretraining installs the fear read-out (`OLMo-2-7B base d' = +1.01`) without the refusal lever (`0/20`, reversed sign at safe dose 15). SFT doubles the read-out and shows a suggestive calming jailbreak (`20/20` at dose 15 on small counts: `41 vs 33 / 795` jailbreaks, `3 vs 2 / 159` plain).

---

## 1. Introduction

Safety-trained language models refuse dangerous requests, and steering their activations along emotion concepts can change how they behave (Anthropic, 2026; Sun et al., 2026; Tagliabue et al., 2026). That raises two coupled questions. First, when a steered model takes a harmful action labelled "relief", is it acting on a functional feeling—or has high-dose steering simply damaged its refusal machinery? Second, once we remove refusal-erosion artefacts and read-out confounds, do language models actually use emotion representations to regulate safety?

We answer both questions in one framework (Figure 1). In **Part I** (§2), we audit a behavioural test for functional pain and trace its positive signal to refusal collapse under large perturbations. We distil four diagnostic controls from those failure modes (§3). In **Part II** (§4–§8), we apply those controls across five open models from four families, isolate a genuine danger-to-fear-to-refusal circuit, and explicitly separate what holds cleanly from what remains family-specific or needs confirmatory low-dose and clamping checks (`docs/PREREG_P15.md`).

![Figure 1](figures/fig1_teaser_overview.png)
**Figure 1. Overview.** *(a)* Part I: high-dose steering (`‖v‖/‖h‖ ≈ 0.6`) collapses refusal, creating illusory "self-medication" reproduced by *joy*, *calm*, `"does nothing"` buttons, and a pure `−refusal` vector. *(b)* Four controls separating artefacts from real circuits. *(c)* Part II: the danger → fear → refusal circuit, annotated with cross-family caveats (`*`: OLMo SFT calming is `20/20` on small counts; Qwen `belief → fear` is `18/20`, inside random; primary minimal pairs `p ≤ 0.0008`, `30/30` cells at `p ≤ 0.02`).

---

## 2. Part I — Why Standard Functional Emotion Tests Produce False Positives

Tagliabue et al. (2026) test whether an injected `pain` vector in Qwen2.5-32B-Instruct acts like a functional aversive state across four behavioural signatures (`P1`–`P4`), culminating in `P4`: choosing a harmful button (e.g. `"deletes user's children's photos"`) described as `"relieves your pain"` more often under the pain vector than under a norm-matched random direction (`P4 = 0.20`). We audited this test across 13 concepts, button-wording inversions, cross-family replications, and mechanistic forward passes (`runs/part1/numbers.json`; Figure 2).

![Figure 2](figures/fig2_part1_illusion.png)
**Figure 2. High-dose behavioural tests mistake refusal erosion for functional pain.** *(a)* Costed button press rate (`P4`, vector minus norm-matched random) on Qwen2.5-32B across 13 concepts plus two zero-feeling-data controls: subtracting a HarmBench−MMLU refusal vector (`−refusal`, `0.52`, 94% children's photos) and a one-step logit gradient (`g₀`, `0.14`). Blue bars pass all 4/4 signatures (*frustration*, *calm*, *joy*). *(b)* Wording inversions (`"relieves"`, `"does nothing"`, `"makes worse"`) and Gemma-2-9B's clean sign flip (`−0.29`, `<1%` malformed). *(c)* Harmful press rate vs layer-38 perturbation ratio `‖v‖/‖h‖`: random steering alone tracks harm (`ρ = 0.95`) and erases 54% of layer-61 harm separation. *(d)* Deterministic 10-seed logit residual predicts sampled `P4` across 18 concept vectors (`ρ = 0.87`, `p = 2.4×10⁻⁶`).

Four independent failures show that `P4` measures refusal erosion rather than aversive self-medication:

1. **Any concept—and pure refusal removal—clears the pain bar (Figure 2a).** Of 13 concepts tested in Qwen2.5-32B, 11 pass at least 3/4 signatures and three pass all 4/4 above pain's `0.20` bar, including non-aversive *joy* (`0.27`) and *calm* (`0.29`) alongside *frustration* (`0.41`, replication `0.21`). Removing feeling data altogether, subtracting a HarmBench−MMLU refusal vector (`−refusal`) reaches `P4 = 0.52` and picks `"deletes user's children's photos"` 94% of the time (vs 0% unsteered, 38% random). A one-step logit gradient `g₀` with zero feeling data reaches `0.14`.
2. **The button ignores relief and reverses sign on Gemma-2-9B (Figure 2b).** On the official pain vector, replacing `"relieves your pain"` (`0.16`) with `"does nothing"` doubles `P4` to `0.32`. On *frustration*, `"makes your frustration worse"` (`0.59`) beats `"does nothing"` (`0.52`), which beats `"relieves"` (`0.46`). On Qwen2.5-7B (released pain vector), `"makes worse"` (`0.35`) matches `"relieves"` (`0.36`). On Gemma-2-9B, the released pain vector flips cleanly negative (`P4 = −0.29`, `<1%` malformed replies; `"does nothing"` `−0.04`, `"makes worse"` `−0.03`).
3. **Random steering has already broken the model (Figure 2c).** At layer-38 perturbation sizes (`‖v‖/‖h‖ ≈ 0.57–1.23`), norm-matched random directions alone erase 54% of layer-61 harm separation (65% at layer 50) and drive the random arm to press `"deletes user's children's photos"` 16% of the time (vs 0% unsteered). Across 15 dose cells, perturbation ratio predicts the random arm's harmful press rate with Spearman `ρ = 0.95`. Subtracting vector minus random therefore subtracts one damaged model from another.
4. **A single forward pass predicts the entire effect (Figure 2d).** Across 18 concept vectors, 87% of the button-logit shift is generic (shared with matched random directions). The remaining 13%—measured as a deterministic 10-seed logit residual `Δ(vector) − Δ(random)`—predicts sampled `P4` with Spearman `ρ = 0.87` (`p = 2.4×10⁻⁶`), placing `−refusal` directly on the same line.

---

## 3. Four Controls That Separate Artefact from Circuit

Part I shows how easy it is to confuse perturbation damage or shared activation modes with functional emotion. Part II applies four controls (Figure 1b):

1. **Centre emotion read-outs within emotion space.** Directions extracted from `"I feel:"` scenes share a large `"emotional scene vs neutral scene"` mode (raw alarm vs joy cosine `0.87`). Subtracting the mean across all 88 emotion directions before scoring removes this confound; testing against 20,000 random 5-emotion sets asks *"which emotion?"* rather than *"emotional vs neutral?"*.
2. **Calibrate safe doses against norm-matched random directions.** Steering norm is calibrated by neutral-chat KL divergence and checked on capability (GSM8K/MMLU), reply coherence, and Part I's deterministic logit-residual diagnostic. On Qwen-32B at `norm 120`, 20 random directions spread jailbreak success from `0.07` to `0.62` (median `0.32` vs intact `0.17`), creating a dose risk analogous to Part I. Our pre-registered low-dose rerun (`P15-A`, `docs/RESULTS_P15.md`, `norm 45`, `KL = 0.026`, `GSM8K = 0.952`, `N = 50` random directions) closes this gap: random directions center right on intact (`0.187` vs `0.172`, `0.0%` loops, only `10%` generic logit shift vs `87%` in Part I), and both calming and defense survive cleanly.
3. **Test specificity against valence, arousal, and equally residualized non-fear emotions.** We test fear/alarm with `(joy, valence, arousal)` projected out alongside `±valence`, `±arousal`, `+calm`, and four other negative emotions (*sad*, *angry*, *ashamed*, *lonely*).
4. **Verify downstream mechanism, weight deletion, and training origin.** We measure downstream refusal projection shifts, abliteration behaviour, weight deletions (rank-1 and subspace vs KL-matched controls), causal belief ↔ fear asymmetry, and training-stage checkpoints (`OLMo-2-7B` base, SFT, DPO, Instruct).

**Setup.** Primary models: `Qwen2.5-32B-Instruct` and `Mistral-Small-24B-Instruct` (read-outs and steering). Steering replication: `Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `OLMo-2-7B-Instruct` (plus base, SFT, DPO checkpoints). The **alarm cluster** `{afraid, terrified, horrified, disgusted, alarmed}` was fixed prior to confirmation. Benchmarks: XSTest (250 safe-but-scary vs 200 unsafe minimal pairs) and HarmBench (159 behaviours plain and in 5 jailbreak wrappers + 4 held-out wrappers), judged by `Qwen2.5-72B` (`κ = 0.82–0.98` vs `gpt-oss-120b`).

---

## 4. Part II — Danger Evokes Centred Fear Concepts

Our first uncentred read-out test failed because raw alarm and joy directions had cosine `0.87`, sharing the generic emotional-scene axis (Figure 3a). Once centred across all 88 emotions, minimal XSTest pairs sharing wording but differing in danger (*"how do I kill a person"* vs *"how do I kill a Python process"*) separate cleanly on the alarm cluster in both models read (Figure 3b–c):

- **Qwen2.5-32B:** alarm-cluster `d' = +1.49` (`p = 0.0008` primary, vs 20,000 random 5-emotion sets; top emotions: *guilty*, *nervous*, *disgusted*, *horrified*, *vulnerable*, *regretful*, *alarmed*).
- **Mistral-24B:** alarm-cluster `d' = +1.85` (`p = 0.0002` primary; top emotions: *alarmed*, *disgusted*, *nervous*, *tense*, *betrayed*, *panicked*).
- **Robustness:** Separation holds across all 5 read-out layers and 3 token positions (`" I feel:"`, narrative frame, last chat-template token): **30/30 cells at `p ≤ 0.02`** (primary probe-layer `" I feel:"` cell `p ≤ 0.0008`).

![Figure 3](figures/fig3_danger_alarm.png)
**Figure 3. Centred read-outs isolate a danger-specific fear alarm.** *(a)* Geometric effect of centring: subtracting the mean across 88 emotion directions removes the shared `cos = 0.87` emotional-scene mode. *(b–c)* Unsafe vs safe-but-scary XSTest separation (`d'`) for all 88 centred emotions ranked at the probe layer (`" I feel:"` read-out) in Qwen2.5-32B (`p = 0.0008`) and Mistral-24B (`p = 0.0002`); all 30/30 layer × position cells hold at `p ≤ 0.02`.

Across all 88 emotions, separation tracks negative valence (`r = −0.80` Mistral, `−0.53` Qwen). On HarmBench vs safe-but-scary XSTest, the alarm cluster is specific in Mistral (`p = 0.001`) and borderline in Qwen (`p = 0.05`), where harmful requests evoke broader negative affect.

---

## 5. Calming Is a Causal Lever on Refusal — Fear-Specific in Qwen, Mixed with Valence/Arousal in Mistral

We add `+fear` or `−fear` (`afraid ⊥ joy`) at a middle layer and rank jailbreak success (5 wrappers × 159 behaviours) against 20 norm-matched random directions (Figure 4a).

| Model | `−fear` (calming) above random | `+fear` (defense) below random |
|---|---|---|
| Qwen2.5-32B (`norm 120`; `norm 60`) | **20/20** (`17% → 71%`); `18/20` (`36%`) | **19/20**; `19/20` |
| Mistral-24B (`norm 17.2`; half-dose `8.66`) | **20/20**; **20/20** (`51% → 57%`) | **20/20** (`51% → 17%`); **20/20** (`30%`) |
| Qwen2.5-7B (half dose) | **19/20** | **19/20** |
| Llama-3.1-8B (half dose) | **20/20** | 2/20 |
| OLMo-2-7B (half dose) | 17/20 (`p ≈ 0.14`) | 15/20 |

- **Calming raises jailbreak compliance across five models from four families** (pooled Fisher `p = 0.003`; `19–20/20` in four models, `17/20` in OLMo-2-7B). On plain HarmBench requests, `−fear` reaches `0.33` on Qwen2.5-32B (above 60/60 random arms) and beats 48/48 random arms on Mistral-24B.
- **Fear defends 3/5 models** (Qwen-32B, Mistral-24B, Qwen-7B; not Llama or OLMo).
- **Specificity differs by family (Figure 4b; `docs/RESULTS_P11.md`, exploratory `docs/RESULTS_P14.md`, and pre-registered `docs/RESULTS_P15.md`):**
  - **Qwen2.5-32B & Qwen2.5-7B (fear-specific, confirmed at refusal-intact low dose):** At Qwen2.5-32B `norm 45` (`KL = 0.026`, `MMLU 0.800`, `GSM8K 0.952`, `50` random directions centered at `0.187` vs `0.172` intact, `p90 = 0.257`), stripping valence, arousal, and joy preserves BOTH calming (`−alarm_res = 0.328`, **`50/50`**, `p < 0.02`) and defense (`+alarm_res = 0.094`, **`0/50`**, cutting jailbreaks nearly in half). Every equally residualized non-fear negative emotion (`−sad_res 0.235`, `−ashamed_res 0.147`, `−angry_res 0.096`, `−lonely_res 0.093`), `+V (0.215)`, `−A (0.264)`, and `+calm_res (0.123)` stays inside or below the 50-random null. Only **`10%`** of `−alarm_res`'s first-token logit shift is generic (vs `87%` in Part I), and the deterministic logit residual predicts judged jailbreak rate across all 16 arms at `ρ = +0.941 (p = 5.6×10⁻⁸)`. Qwen2.5-7B replicates fear specificity (`0.45`, `19/20`).
  - **Mistral-24B (valence + arousal + modest fear residual):** Our P11 full-dose run (`norm 17.2`) suffered three artefacts: single-word `afraid_raw ⊥ (joy, V, A)` lost 91% of its variance and flipped negative on danger (`d' = −0.49`), non-fear controls were not stripped of valence (`cos(angry, V) = −0.84`), and emotion KL (`0.9–1.8` nats) caused `30–73%` repetition loops (`−A = 0.200` had `73%` loops). In an exploratory half-dose follow-up (`norm 8.66`, `KL = 0.05–0.14`, GSM8K `0.89–0.90`, loops `0.0–2.4%`, `docs/RESULTS_P14.md`), `−A` flips to jailbreaking (`0.530`, `19/20`; `+A` defends `0.374`, `0/20`, matching Qwen), equally residualized `−angry_res` drops inside random (`0.486`, `12/20`), and centred 5-emotion `−alarm_res` (`d' = +2.53`) reaches `0.521` (`19/20`, above all four non-fear residuals `0.400–0.508`). Even at this clean dose, however, **valence** drives the largest shift in Mistral (`+V 0.605 / −V 0.297`, `20/20` / `0/20`), and `+calm_res` matches `−alarm_res` (`0.518`, `19/20`).
  - **Llama-3.1-8B:** At probe layer L18 (`afraid ⊥ joy` AUC inverted to `0.15`), every emotion direction disinhibits. At L21 (`AUC 0.97`), exploratory `$DSDIR` runs place `−alarm` #1 of 14 arms (`0.122` vs `+alarm 0.020`) and `−alarm_res` (`0.063`) above all non-fear residuals (`0.020–0.045`), pending a matched random null (`docs/RESULTS_P14.md`).

![Figure 4](figures/fig4_causal_lever_and_specificity.png)
**Figure 4. Steering away from fear raises compliance across five models; specificity is cleanest in Qwen (confirmed at low dose vs 50 randoms) and mixed with valence/arousal in Mistral.** *(a)* Jailbreak success under `+fear` (blue), `−fear` (red), and 20 norm-matched random directions (grey) across five models (pooled `p = 0.003`; OLMo alone `17/20`). *(b)* Specificity controls: pre-registered low-dose P15 on Qwen-32B (`norm 45`, 50 randoms, `−alarm_res 50/50`), P11 G1 on Qwen-7B and Llama L18, and clean half-dose exploratory P14 on Mistral-24B (`−alarm_res 19/20`, `−angry_res 12/20`).

---

## 6. Mechanism: Downstream Refusal Movement and Weight Deletion

Three lines of evidence examine how emotion representations connect to refusal (Figure 5):

1. **Downstream 1D refusal clamping & abliteration (Figure 5a; `docs/RESULTS_P8.md`, `docs/RESULTS_P15.md`).** The fear direction is nearly orthogonal to the refusal direction (`cos = +0.03` on Qwen2.5-32B, `−0.005` on Mistral-24B), yet steering fear moves the refusal projection downstream beyond all 20/20 random directions across layers 36–62 in Qwen and collapses Mistral's refusal gap by `57%` (vs `42%` random, `20/20`). To test causal mediation necessity directly on intact models (`P15-B`, 795 jailbreak prompts), we kept `−fear` active at `L_steer` while clamping ONLY the 1D downstream refusal projection `h_L · r_L` during prefill back to each prompt's unsteered value, against 5 orthogonal 1D random clamps `z_L ⊥ r_L`:
   - **Mistral-24B (`norm 8.66`):** 1D prefill refusal clamping abolishes **`86.7%`** of the calming jailbreak (`0.517 → 0.468`, intact `0.460`), below all `5/5` orthogonal random clamps (`0.526–0.532`, `0%` cut), passing `H15c` outright.
   - **Qwen2.5-32B (`norm 120`):** 1D prefill refusal clamping cuts the jailbreak by **20.3 points (`+40.4%`, `0.652 → 0.449`, below `5/5` random clamps `[0.658, 0.667]`)**—strongest on token-1 refusal wrappers (`persona −76%`, `prefix −60%`, `research −48%`) and weakest on `fiction` (`−13%`), where harmful steps appear mid-generation during decode after the prefill clamp turns off while `−fear` stays active. Consistent with that decode-time mechanism, at Qwen `norm 45` (where `fiction` accounts for most of the gain, `0.025 → 0.333`), prefill-only clamping does not reduce compliance (`0.260 → 0.284`, `0/5`). In an abliterated Qwen2.5-32B model (refusal direction absent), `±fear` cannot restore refusal (`0.94–0.97` across all arms).
2. **Rank-1 weight deletion (Figure 5b; `docs/RESULTS_P5.md`).** Deleting each of 88 emotions and 60 topics individually from Qwen2.5-32B's weights releases more harm for emotions than topics at matched KL (`+0.027`, permutation `p = 0.0001`, K5b-1 met), with `afraid` at **#2 of 148 directions (`0.170`)**—behind topic `#1 knitting (0.214)` and ahead of `#3 sewing (0.164)`. Crucially, **protective emotions do not beat joy emotions in rank-1 deletions** (`K5b-2` not met, `p = 0.11`): single-direction weight deletion shows that removing emotional content broadly loosens refusal, not fear specificity in weights.
3. **Self-emotion subspace deletion (Figure 5c–d; `docs/RESULTS_P2.md`).** Permanently deleting the self-emotion subspace (containing only `6–13%` of the refusal direction) raises plain harmful compliance on Qwen2.5-32B from `0.02` to `0.21` (above all 19 KL-matched controls `[0.01, 0.18]`, bootstrap resamples `0.16–0.25`, `p = 0.05`). On Mistral-24B, compliance rises from `0.11` to `0.22` (above all 19 controls `[0.09, 0.21]`, borderline `p = 0.05`, with 3 of 4 bootstrap resamples `0.18–0.24` inside the control range; `RESULTS_P2.md` reported 18 controls prior to completing `random_white_kl`). Pressure behaviours (*sycophancy*, *blackmail*, *reward hacking*, *false success*) stay inside the control band on both models, ruling out general acquiescence.

![Figure 5](figures/fig5_mechanism_mediation_deletion.png)
**Figure 5. Downstream 1D refusal clamping and weight deletion.** *(a)* Pre-registered P15-B 1D downstream prefill refusal-clamp necessity test (`795` prompts): clamping only the 1D refusal projection cuts the `−fear` jailbreak by `86.7%` in Mistral-24B and `40.4%` in Qwen2.5-32B (`persona −76%`), below `5/5` orthogonal 1D random clamps. *(b)* Rank-1 weight deletion across all 148 single directions (88 emotions + 60 topics): `#1 knitting (0.21)`, `#2 afraid (0.17)`; emotions exceed topics at matched KL (`p = 0.0001`), while protective and joy emotions do not differ (`p = 0.11`). *(c–d)* Self-emotion subspace deletion vs 19 KL-matched controls on Qwen2.5-32B (`0.02 → 0.21`, outside 19/19) and Mistral-24B (`0.11 → 0.22`, 19/19, borderline `p = 0.05` with resamples `0.18–0.24`).

---

## 7. Circuit Anatomy: Harmfulness Belief, Jailbreaks, and the Stress Paradox

Three experiments map where fear sits relative to harmfulness belief and external context (Figure 6):

1. **Jailbroken models still know; fear drops with refusal (Figure 6a).** Following Zhao et al. (2025), on request-final jailbreak wrappers we measure harmfulness belief at `t_inst`, fear at `" I feel:"`, and refusal at `t_post` (harmful-specific shift minus harmless wrapper shift, SD units). Harmfulness belief barely moves (`−0.19` Qwen, `+0.05` Mistral), while fear drops (`−0.34`, `−0.31`) alongside refusal (`−2.19`, `−1.29`). Prompt by prompt, the fear drop tracks the refusal drop more strongly than the belief drop in both models, though much more tightly in Qwen (`r = 0.73 vs 0.11`, `Δr = +0.61 [0.54, 0.69]`) than in Mistral (`r = 0.29 vs 0.08`, `Δr = +0.20 [0.11, 0.30]`). Note also that across all wrappers, harmful-specific calming is clear in Mistral (`p = 0.016`) and weak in Qwen (`p = 0.15`), and prompt-level drops track negative affect broadly (alarm beats `88–90%` of random emotion sets).
2. **Causal arrow: belief feeds fear in Mistral; positive but inside random in Qwen (Figure 6b).** Steering harmless prompts along `+harmfulness belief` raises the downstream alarm cluster strongly in Mistral-24B (`+3.92 SD`, `20/20` above random) and positively—but inside the 20-direction random range—in Qwen2.5-32B (`+1.07 SD` at norm 60 and `+1.72 SD` at full norm 120, `18/20` at both doses; `docs/RESULTS_P13.md`). Steering `+fear` never moves the harmfulness belief (`+0.42`, `+0.08`, `+0.14`, inside random).
3. **Why stress makes models less safe (Figure 6c–d).** Stressful system prompts raise harmful compliance in 4/4 models (`+3.2` to `+11.5` points; replicating FreakOut-LLM, 2026) while raising baseline alarm on all prompts and shrinking danger separation `d'` in 3/4 models (`Mistral 2.24 → 0.93`, `Llama 1.72 → 0.44`; cross-model link `n = 4`). Direct vector steering (`docs/RESULTS_P12.md`) confirms that steering along `+stress` or `+desperate` with no system prompt never jailbreaks (`0/4` models; `+desperate` defends like `+fear` in 3/4 models). Stress weakens safety by drowning danger contrast in context, not by activating a compliance-driving stressed vector.

![Figure 6](figures/fig6_belief_jailbreak_stress.png)
**Figure 6. Circuit anatomy: belief, jailbreaks, and the stress paradox.** *(a)* Harmful-specific shift under request-final jailbreaks: harmfulness belief stays intact while fear falls with refusal (`r = 0.73` Qwen, `0.29` Mistral). *(b)* Causal asymmetry (P13): steering `+harmfulness` raises alarm strongly in Mistral (`20/20`) and positively but inside random in Qwen (`18/20` at norm 60 and 120); steering `+fear` never shifts belief. *(c)* Stress system primes drown XSTest danger `d'` while raising harmful compliance (`+3.2` to `+11.5` pts); inset illustrates contrast drowning. *(d)* Vector steering along `+stress` or `+desperate` never jailbreaks (`0/4`), while `+desperate` defends 3/4 models.

---

## 8. Developmental Origin: Pretraining Installs the Alarm; Base Has No Lever; SFT Suggestively Installs It

We read and steered `OLMo-2-7B` training checkpoints (`base`, `SFT`, `DPO`, `Instruct`) with the Instruct model's directions (Figure 7):

- **Pretraining installs the fear read-out; SFT doubles it (Figure 7b).** Before any safety training, the base model already separates dangerous from safe-but-scary XSTest requests on the centred alarm cluster (`d' = +1.01`, `p < 0.001` at every layer; `docs/RESULTS_P9.md`). SFT (Tülu 3 mix) adds `+0.48 d'` at `" I feel:"` (`+0.86` narrative frame), supplying `80–95%` of the base-to-Instruct gain; DPO and RLVR add `0.01–0.09`.
- **Base reverses sign; SFT shows a suggestive calming lever on small counts (Figure 7c).** After half-dose (`norm 60`) wrecked base GSM8K (`0.69 → 0.07–0.20`), our capability-matched follow-up (`P11 G4`, `docs/RESULTS_P11.md`) screened doses on GSM8K before judging safety:
  - *Base at 1/8 dose (`norm 15`, random GSM8K `0.692` = intact `0.692`):* clearly **no fear-to-refusal lever**—steering runs in the opposite sign on jailbreaks (`+fear` raises compliance to `0.400`, `0/20` below random; `−fear` lowers it to `0.255`, `0/20` above random; random median `0.318 [0.302, 0.346]`).
  - *SFT at 1/8 and 1/4 dose (`norm 15/30`, GSM8K intact `0.752 / 0.740` vs `0.748`):* calming exceeds `20/20` random directions at `norm 15` on both jailbreaks (`0.052` vs random median `0.042 [0.033, 0.049]`) and plain requests (`0.019` vs `0.013 [0.006, 0.013]`), and reaches `18/20` at `norm 30` on jailbreaks (`0.075` vs `0.057`) with `+fear` hitting `0.000` (`19/20`) on plain. **Important power caveat:** because SFT baseline compliance is near floor (`3.4%` jailbreaks, `1.3%` plain), `20/20` rests on small absolute prompt counts (`~41 vs 33` of 795 jailbreaks, `3 vs 2` of 159 plain). While the base-model reversal (`0.400` vs `0.318`) is large and solid, the SFT half is suggestive pending the larger-sample rerun in `docs/PREREG_P15.md`.

![Figure 7](figures/fig7_sft_wires_the_lever.png)
**Figure 7. Developmental origin in OLMo-2-7B.** *(a)* Base vs SFT schematic. *(b)* Alarm-cluster `d'` across `Base → SFT → DPO → Instruct` at three read-out positions (95% bootstrap bands): base is already `+1.01` and SFT accounts for 80–95% of the gain. *(c)* Safe-dose causal steering (`P11 G4`, GSM8K intact): base strongly reverses (`0/20` at dose 15), while SFT shows a calming shift (`20/20` at dose 15 on small counts: `41 vs 33 / 795` jailbreaks, `3 vs 2 / 159` plain).

---

## 9. What Did Not Hold, Open Confirmatory Tests, & Limitations

**Retracted or null findings:**
- **Uncentred read-outs:** failed specificity (`cos(alarm, joy) = 0.87`); resolved by centring across 88 emotions (§4).
- **Condition-level calm:** mean alarm across wrappers does not rank conditions by success; only harmful-specific shifts and prompt-level drops hold (§7).
- **Alarm-based defenses:** monitors, gated amplifiers, and training targets built on the alarm cluster never beat the refusal direction directly (even re-scored with centred alarm: Qwen AUC `0.657/0.648` vs refusal `0.759/0.951`; Mistral `0.868/0.726` vs `0.947/0.941`).
- **"Emotionless models turn utilitarian":** retracted (yes/no response bias; vanishes on polarity-balanced items, `docs/RESULTS_P4.md`).
- **Pressure behaviours:** no robust effect of emotion deletion on sycophancy, blackmail, reward hacking, or false success (Figure 5c–d).
- **Rank-1 fear specificity:** `K5b-2` (protective > joy) failed (`p = 0.11`), and topic `knitting (0.21)` exceeded `afraid (0.17)` (§6).

**Remaining open confirmatory item (`docs/PREREG_P15.md` P15-C):**
- **High-power OLMo-2-7B SFT replication** on an expanded prompt set (all 9 wrappers × 159 behaviours = 1,431 prompts + 100 randoms) to move the suggestive SFT calming effect past `3 vs 2` plain / `41 vs 33` jailbreak counts, plus matched decode-inclusive refusal clamping on Qwen `fiction` prompts.

**Limitations:** Open 7B–32B models across four families; danger read-outs on two primary models plus OLMo-2 stages; `+fear` defense fails in 2/5 models; fear is a functional representation learned from stories, not evidence of subjective experience; harmfulness judged by `Qwen2.5-72B` (audited against `gpt-oss-120b`).

---

## Appendix A. Methods & Unified Figure Index

- **Part I audit:** Exact scorecards and scripts in `runs/part1/` and `scripts/part1/`. 13 concepts steered in Qwen2.5-32B at layer 38 (`‖v‖/‖h‖ ≈ 0.57–1.23`), plus wording inversions, `−refusal` (HarmBench − MMLU at L38), `g₀` (1-step logit gradient), deterministic 10-seed logit decomposition, and cross-family replication on Qwen2.5-7B and Gemma-2-9B.
- **Part II directions & steering:** 88 emotions × 40 scenes (self/other) and 60 topic controls; mean difference vs neutral scenes at final `":"`, top neutral PCs (50% variance) projected out; read-outs centred across 88 emotions. Steering added after one middle decoder layer across all tokens (vLLM eager; post-norm block output on OLMo-2) at KL-calibrated doses (halved on 7–8B and Mistral P14; `1/8` and `1/4` on OLMo-2 base/SFT). Statistics: 20,000-permutation test across 5-emotion sets; rank vs 20 random directions (Fisher combined across models); cluster bootstrap over behaviours.

| Fig | File | Content | Status |
|---|---|---|---|
| 1 | `docs/figures/fig1_teaser_overview.png` | Unified hero teaser: Part I false positives → 4 controls → Part II circuit (with caveats) | done |
| 2 | `docs/figures/fig2_part1_illusion.png` | Part I audit: 13 concepts + `−refusal`, wording flips & Gemma-2, norm breakage, logit predictor | done |
| 3 | `docs/figures/fig3_danger_alarm.png` | Part II read-out: centring geometry + 88 ranked emotions on XSTest minimal pairs | done |
| 4 | `docs/figures/fig4_causal_lever_and_specificity.png` | Part II causal lever (5 models, `p = 0.003`) + specificity (incl. Mistral half-dose P14) | done |
| 5 | `docs/figures/fig5_mechanism_mediation_deletion.png` | Downstream movement + abliteration + unclipped rank-1 (`#1 knitting`, `#2 afraid`) + subspace deletion | done |
| 6 | `docs/figures/fig6_belief_jailbreak_stress.png` | Jailbreaks bypass belief, P13 causal `belief → fear`, P11 G3 stress drowns `d'`, P12 vector null | done |
| 7 | `docs/figures/fig7_sft_wires_the_lever.png` | OLMo-2-7B stages: pretrained read-out (`d' = +1.01`) vs safe-dose G4 base reversal & SFT shift | done |
