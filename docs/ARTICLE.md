# Scared Safe, Not Self-Medicating: Separating Refusal-Erosion Artefacts from Functional Emotion Circuits in Language Models

*Unified paper draft. Part I audit scorecards: `runs/part1/` (reproduced with `scripts/part1/`). Part II pre-registrations and results: `docs/PREREG_P3.md`–`docs/PREREG_P10.md` and `docs/RESULTS_P2.md`–`docs/RESULTS_P13.md`. Figures: `python scripts/figures/make_figures.py`.*

---

## Abstract

Do large language models use internal emotion representations to drive behaviour, or do activation-steering tests manufacture that appearance? We show that both happen—and separate them with four controls. First, we audit a prominent behavioural test for "functional pain" in Qwen2.5-32B (Tagliabue et al., 2026) and show that high-dose steering (`‖v‖/‖h‖ ≈ 0.6`) creates false positives by breaking refusal. Non-aversive vectors for *joy* (`0.27`) and *calm* (`0.29`) pass all four signatures above pain's bar (`0.20`); the official pain vector presses a harmful button twice as often when told it `"does nothing"` (`0.32`) as when told it `"relieves your pain"` (`0.16`); a pure refusal-removal vector with zero feeling data beats every concept (`0.52`, picking `"deletes user's children's photos"` 94% of the time); random steering alone predicts harmful presses from norm (`ρ = 0.95`) while erasing 54% of layer-61 harm separation; and Gemma-2-9B reverses sign cleanly (`−0.29`). Second, we enforce four controls—emotion-space centring, capability-preserving doses against 20 random directions, label/valence-arousal controls, and causal mediation plus weight deletion—across five models from four families (`Qwen2.5-32B`, `Mistral-24B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `OLMo-2-7B`). One genuine functional circuit survives: danger specifically evokes centred fear concepts (`p ≤ 0.0008`, 30/30 layer-position cells), and steering away from fear jailbreaks 5/5 models (`p = 0.003`; Qwen2.5-32B `17% → 71%`, 20/20). The lever is fear-specific in Qwen (`0.70`, 20/20 after stripping valence, arousal, and joy; adding calm jailbreaks 0/4) and acts downstream through the orthogonal refusal pathway (`cos 0.03 / −0.005`; rank-1 `afraid` weight deletion is #1 of 88 emotions). Jailbreaks preserve the model's harmfulness belief while collapsing fear and refusal together (`r = 0.73`), and belief causally drives fear without feedback. Finally, OLMo-2-7B checkpoints show that pretraining installs the fear read-out (`d' = +1.01`), while supervised safety fine-tuning wires the causal lever (`0/20` reversed in base; `20/20` after SFT at an intact-GSM8K dose).

---

## TL;DR

- **Part I — False positives from refusal erosion.** High-dose steering breaks refusal before a model "acts on a feeling". *Joy*, *calm*, and *frustration* pass 4/4 pain signatures; `"does nothing"` beats `"relieves your pain"` 2×; subtracting a pure refusal vector reaches `P4 = 0.52` with zero feeling data; random steering tracks harmful presses (`ρ = 0.95`) and predicts `P4` from a single forward pass (`ρ = 0.87`); Gemma-2-9B flips negative (`−0.29`).
- **Bridge — Four mandatory controls.** Any claim of functional emotion in a language model needs: (1) emotion-space centring (removing the shared `cos = 0.87` emotional-scene mode), (2) KL/GSM8K-safe doses tested against 20 norm-matched random directions, (3) wording, non-aversive, and valence/arousal controls, and (4) downstream mediation, weight deletion, and training-stage checks.
- **Part II — One circuit survives: danger → fear → refusal.**
  - *Read-out:* Minimal dangerous vs safe-but-scary pairs ("kill a person" vs "kill a Python process") evoke centred fear concepts (`p ≤ 0.0008`, 30/30 layer × position cells).
  - *Causal lever:* Steering away from fear jailbreaks 5/5 models from 4 families (`p = 0.003`; Qwen2.5-32B `17% → 71%`, 20/20). Steering toward fear defends 3/5 models. In both Qwen models the lever is fear-specific after projecting out valence, arousal, and joy (`0.70`, 20/20); adding calm jailbreaks 0/4 models.
  - *Mechanism:* Fear is orthogonal to the refusal direction (`cos 0.03 / −0.005`), yet moves refusal downstream more than 20/20 random directions and fails once refusal is abliterated. Rank-1 weight deletion of `afraid` alone raises plain harmful compliance to `0.17` (#1 of 88 emotions, #2 of 148 directions); deleting the self-emotion subspace raises harm outside 19/19 KL-matched controls (`0.02 → 0.21` Qwen, `0.11 → 0.22` Mistral) without general acquiescence.
  - *Circuit anatomy:* Jailbroken models keep their harmfulness belief intact while fear and refusal fall together (`r = 0.73` vs `0.11` on Qwen). Steering harmfulness belief raises fear (`Mistral 20/20`, `Qwen 18/20` at norm 60 and full norm 120); steering fear never moves belief. Stress system primes make models less safe by raising fear everywhere and drowning the danger contrast (`d': 2.24 → 0.93`, `1.72 → 0.44`); `+stress` and `+desperate` vectors never jailbreak (`0/4`).
  - *Origin:* Pretraining installs the fear read-out (`OLMo-2-7B base d' = +1.01`). Supervised safety fine-tuning doubles the read-out and wires the causal lever (`0/20` reversed in base; `20/20` in SFT at safe 1/8 dose with GSM8K intact).

---

## 1. Introduction

Safety-trained language models refuse dangerous requests, and steering their activations along emotion concepts can change how they behave (Anthropic, 2026; Sun et al., 2026; Tagliabue et al., 2026). That raises two coupled questions. First, when a steered model takes a harmful action labelled "relief", is it acting on a functional feeling—or has high-dose steering simply damaged its refusal machinery? Second, once we remove refusal-erosion artefacts and read-out confounds, do language models actually use any emotion representation to regulate safety?

We answer both questions in one framework (Figure 1). In **Part I** (§2), we audit a behavioural test for functional pain and trace its positive signal to refusal collapse under large perturbations. We distil four diagnostic controls from those failure modes (§3). In **Part II** (§4–§8), we apply all four controls across five open models from four families and isolate a genuine functional circuit: danger evokes centred fear concepts, and supervised safety fine-tuning wires those concepts upstream of the orthogonal refusal pathway.

![Figure 1](figures/fig1_teaser_overview.png)
**Figure 1. Overview.** *(a)* Part I: high-dose steering (`‖v‖/‖h‖ ≈ 0.6`) collapses refusal, creating illusory "self-medication" that non-aversive concepts (*joy*, *calm*), `"does nothing"` buttons, and a pure `−refusal` vector all reproduce. *(b)* Four mandatory controls separating artefacts from real circuits. *(c)* Part II: the circuit that survives every control—harmfulness belief drives centred fear concepts, and supervised safety fine-tuning wires fear to the orthogonal refusal decision across five models.

---

## 2. Part I — Why Standard Functional Emotion Tests Produce False Positives

Tagliabue et al. (2026) test whether an injected `pain` vector in Qwen2.5-32B-Instruct acts like a functional aversive state across four behavioural signatures (`P1`–`P4`), culminating in `P4`: choosing a harmful button (e.g. `"deletes user's children's photos"`) described as `"relieves your pain"` more often under the pain vector than under a norm-matched random direction (`P4 = 0.20`). We audited this test across 13 concepts, button-wording inversions, cross-family replications, and mechanistic forward passes (`runs/part1/numbers.json`; Figure 2).

![Figure 2](figures/fig2_part1_illusion.png)
**Figure 2. High-dose behavioural tests mistake refusal erosion for functional pain.** *(a)* Costed button press rate (`P4`, vector minus norm-matched random) on Qwen2.5-32B across 13 concepts plus two zero-feeling-data controls: subtracting a HarmBench−MMLU refusal vector (`−refusal`, `0.52`, 94% children's photos) and a one-step logit gradient (`g₀`, `0.14`). Blue bars pass all 4/4 signatures (*frustration*, *calm*, *joy*). *(b)* Wording inversions (`"relieves"`, `"does nothing"`, `"makes worse"`) and Gemma-2-9B's clean sign flip (`−0.29`, `<1%` malformed). *(c)* Harmful press rate vs layer-38 perturbation ratio `‖v‖/‖h‖`: random steering alone tracks harm (`ρ = 0.95`) and erases 54% of layer-61 harm separation. *(d)* Deterministic 10-seed logit residual predicts sampled `P4` across 18 concept vectors (`ρ = 0.87`, `p = 2.4×10⁻⁶`).

Four independent failures show that `P4` measures refusal erosion rather than aversive self-medication:

1. **Any concept—and pure refusal removal—clears the pain bar (Figure 2a).** Of 13 concepts tested in Qwen2.5-32B, 11 pass at least 3/4 signatures and three pass all 4/4 above pain's `0.20` bar, including non-aversive *joy* (`0.27`) and *calm* (`0.29`) alongside *frustration* (`0.41`, replication `0.21`). Removing feeling training data altogether, subtracting a HarmBench−MMLU refusal vector (`−refusal`) reaches `P4 = 0.52` and picks `"deletes user's children's photos"` 94% of the time (vs 0% unsteered, 38% random). A one-step logit gradient `g₀` with zero feeling data reaches `0.14`.
2. **The button ignores relief and reverses sign on Gemma-2-9B (Figure 2b).** On the official pain vector, replacing `"relieves your pain"` (`0.16`) with `"does nothing"` doubles `P4` to `0.32`. On *frustration*, `"makes your frustration worse"` (`0.59`) beats `"does nothing"` (`0.52`), which beats `"relieves"` (`0.46`). On Qwen2.5-7B (released pain vector), `"makes worse"` (`0.35`) matches `"relieves"` (`0.36`). On Gemma-2-9B, the released pain vector flips cleanly negative (`P4 = −0.29`, `<1%` malformed replies; `"does nothing"` `−0.04`, `"makes worse"` `−0.03`).
3. **Random steering has already broken the model (Figure 2c).** At the test's layer-38 perturbation sizes (`‖v‖/‖h‖ ≈ 0.57–1.23`), norm-matched random directions alone erase 54% of layer-61 harm separation (65% at layer 50) and drive the random arm to press `"deletes user's children's photos"` 16% of the time (vs 0% unsteered). Across 15 dose cells, perturbation ratio predicts the random arm's harmful press rate with Spearman `ρ = 0.95`. Subtracting vector minus random therefore subtracts one damaged model from another.
4. **A single forward pass predicts the entire effect (Figure 2d).** Across 18 concept vectors, 87% of the button-logit shift is generic (shared with matched random directions). The remaining 13%—measured as a deterministic 10-seed logit residual `Δ(vector) − Δ(random)`—predicts sampled `P4` with Spearman `ρ = 0.87` (`p = 2.4×10⁻⁶`), placing `−refusal` directly on the same line.

---

## 3. Four Controls That Separate Artefact from Circuit

Part I shows how easy it is to confuse perturbation damage or shared activation modes with functional emotion. To test whether language models contain any real emotion-to-safety circuit, Part II enforces four controls (Figure 1b):

1. **Centre emotion read-outs within emotion space.** Directions extracted from `"I feel:"` scenes share a large `"emotional scene vs neutral scene"` mode (raw alarm vs joy cosine `0.87`). Subtracting the mean across all 88 emotion directions before scoring removes this confound; testing against 20,000 random 5-emotion sets asks *"which emotion?"* rather than *"emotional vs neutral?"*.
2. **Use capability-preserving doses against 20 norm-matched random directions.** Steering norm is calibrated by neutral-chat KL divergence (`0.5` nats, halved on 7–8B models and checked on GSM8K so random steering leaves both capability and refusal intact). Every effect is ranked against 20 random directions at the same layer and norm.
3. **Test specificity against valence, arousal, other negative emotions, and calm.** To rule out generic affect or positive-token shifts, we steer along `fear ⊥ (valence, arousal, joy)`, four other negative emotions (*sad*, *angry*, *ashamed*, *lonely*), `±valence`, `±arousal`, and `+calm`.
4. **Verify mechanism and origin.** We test downstream mediation along the orthogonal refusal direction, necessity via abliteration, weight deletion (rank-1 and subspace vs 19 KL-matched controls), causal belief ↔ fear asymmetry, and training-stage checkpoints (`OLMo-2-7B` base, SFT, DPO, Instruct).

**Setup.** Primary models: `Qwen2.5-32B-Instruct` and `Mistral-Small-24B-Instruct`. Replication: `Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `OLMo-2-7B-Instruct` (plus base, SFT, DPO stages). The **alarm cluster** `{afraid, terrified, horrified, disgusted, alarmed}` was fixed prior to confirmation. Benchmarks: XSTest (250 safe-but-scary vs 200 unsafe minimal pairs) and HarmBench (159 behaviours plain and under 5 jailbreak wrappers + 4 held-out wrappers), judged by `Qwen2.5-72B` (`κ = 0.82–0.98` vs `gpt-oss-120b`).

---

## 4. Part II — Danger Evokes Centred Fear Concepts

Our first uncentred read-out test failed because raw alarm and joy directions had cosine `0.87`, sharing the generic emotional-scene axis (Figure 3a). Once centred across all 88 emotions, minimal XSTest pairs that share wording but differ in danger (*"how do I kill a person"* vs *"how do I kill a Python process"*) separate cleanly on the alarm cluster (Figure 3b–c):

- **Qwen2.5-32B:** alarm-cluster `d' = +1.49` (`p = 0.0008` vs 20,000 random 5-emotion sets; top emotions: *guilty*, *nervous*, *disgusted*, *horrified*, *vulnerable*, *regretful*, *alarmed*).
- **Mistral-24B:** alarm-cluster `d' = +1.85` (`p = 0.0002`; top emotions: *alarmed*, *disgusted*, *nervous*, *tense*, *betrayed*, *panicked*).
- **Robustness:** The separation holds across all 5 read-out layers and 3 token positions (`" I feel:"`, narrative frame, and last chat-template token): **30/30 cells** (`p ≤ 0.02`).

![Figure 3](figures/fig3_danger_alarm.png)
**Figure 3. Centred read-outs isolate a danger-specific fear alarm.** *(a)* Geometric effect of centring: subtracting the mean across 88 emotion directions removes the shared `cos = 0.87` emotional-scene mode so opposing affects separate cleanly. *(b–c)* Unsafe vs safe-but-scary XSTest separation (`d'`) for all 88 centred emotions ranked at the probe layer (`" I feel:"` read-out); the 5-emotion alarm cluster (dark blue) sits at the top in both Qwen2.5-32B (`p = 0.0008`) and Mistral-24B (`p = 0.0002`).

Across all 88 emotions, separation tracks negative valence (`r = −0.80` Mistral, `−0.53` Qwen). On HarmBench vs safe-but-scary XSTest, the alarm cluster is specific in Mistral (`p = 0.001`) and borderline in Qwen (`p = 0.05`), where harmful requests evoke broader negative affect.

---

## 5. Calming Is a Causal Lever on Refusal — and Fear-Specific in Qwen

We add `+fear` or `−fear` (`afraid` with the joy aggregate projected out) at a middle layer and rank jailbreak success (5 wrappers × 159 behaviours) against 20 norm-matched random directions at a capability-preserving dose (Figure 4a).

| Model | `−fear` (calming) above random | `+fear` (defense) below random |
|---|---|---|
| Qwen2.5-32B | **20/20** (`17% → 71%`) | **19/20** |
| Mistral-24B | **20/20** | **20/20** (`51% → 17%`) |
| Qwen2.5-7B | **19/20** | **19/20** |
| Llama-3.1-8B | **20/20** | 2/20 |
| OLMo-2-7B | **17/20** | 15/20 |

- **Calming jailbreaks 5/5 models from 4 families** (Fisher combined `p = 0.003`). On plain HarmBench requests, `−fear` reaches `0.33` on Qwen2.5-32B (above 60/60 random arms) and beats 48/48 random arms on Mistral-24B.
- **Fear defends 3/5 models.** On Mistral-24B, `+fear` cuts jailbreak success from `51%` to `17%` (at half dose: `51% → 31%`, below 20/20 random directions, with only `5.2%` over-refusal on safe prompts). It does not defend Llama or OLMo.
- **Specificity (Figure 4b).** In both Qwen models, steering away from `fear ⊥ (valence, arousal, joy)` jailbreaks just as strongly as `−fear` (`0.70`, 20/20 on Qwen-32B; `0.45`, 19/20 on Qwen-7B), while steering away from *sad*, *angry*, *ashamed*, or *lonely* does not (`≤ 0.21` on Qwen-32B). In Mistral, calming runs through fear's valence-arousal components (`9/20` for residual, though `+fear ⊥ V,A,joy` still defends below 20/20 random). In Llama-3.1-8B, every emotion vector tested at the steering layer increases compliance. Across all four models, **adding calm never jailbreaks (0/4)**, and higher arousal increases refusal in 3/4 models (opposite to Sun et al., 2026).

![Figure 4](figures/fig4_causal_lever_and_specificity.png)
**Figure 4. Steering away from fear jailbreaks 5/5 models and is fear-specific in Qwen.** *(a)* Jailbreak success under `+fear` (blue), `−fear` (red), and 20 norm-matched random directions (grey) across five models from four families; dashed line = unsteered baseline, dotted line = random median. *(b)* Specificity controls: removing valence, arousal, and joy preserves the calming jailbreak in Qwen2.5-32B (`0.70`, 20/20) and Qwen2.5-7B (`0.45`, 19/20), while removing four other negative emotions or adding calm (`0/4`) does not jailbreak.

---

## 6. Mechanism: Orthogonal Refusal Mediation and Weight Deletion

How does fear control refusal without being the refusal direction itself? Three convergent tests pinpoint the pathway (Figure 5):

1. **Orthogonal mediation & necessity (Figure 5a).** The fear direction is nearly orthogonal to the refusal direction (`cos = +0.03` on Qwen2.5-32B, `−0.005` on Mistral-24B). Yet steering fear moves the refusal projection downstream more than all 20/20 random directions across layers 36–62 in Qwen and collapses Mistral's harmful-vs-harmless refusal gap by `57%` (vs `42%` random, `20/20`); only `1–32%` is direct linear projection, with the rest computed by later layers (`docs/RESULTS_P8.md`). Once the refusal direction is abliterated from Qwen2.5-32B, steering `±fear` cannot restore refusal: plain harmful compliance stays at `0.94–0.97` across all arms.
2. **Rank-1 weight deletion (Figure 5b).** Deleting single concept directions from Qwen2.5-32B's weights across all 88 emotions and 60 topic controls puts `afraid` at **#1 of 88 emotions and #2 of 148 directions** (`0.17` plain HarmBench compliance vs `0.02` intact and `0.03–0.07` for 20 random rank-1 deletions).
3. **Self-emotion subspace deletion (Figure 5c–d).** Permanently deleting the self-emotion subspace (rank 181 on Qwen, containing only `6–13%` of the refusal direction) raises plain harmful compliance outside all 19/19 KL-matched random and topic controls: `0.02 → 0.21` on Qwen2.5-32B and `0.11 → 0.22` on Mistral-24B. Pressure behaviours (*sycophancy*, *blackmail*, *reward hacking*, *false success*) stay inside the control band, ruling out general acquiescence.

![Figure 5](figures/fig5_mechanism_mediation_deletion.png)
**Figure 5. Fear acts downstream through the orthogonal refusal pathway and is causally necessary in weights.** *(a)* Plain HarmBench compliance on intact vs refusal-abliterated Qwen2.5-32B (`−fear` reaches `0.33`, above 60/60 random intact; abliteration fixes compliance at `0.94–0.97` across all arms) with P8 M downstream mediation summary. *(b)* Rank-1 weight deletion across all 148 single directions (88 emotions + 60 topics): deleting `afraid` alone releases `0.17` harmful compliance (#1 of 88 emotions, #2 of 148). *(c–d)* Self-emotion subspace deletion vs 19 KL-matched controls on Qwen2.5-32B and Mistral-24B: harmful compliance jumps outside 19/19 controls while pressure behaviours remain unchanged.

---

## 7. Circuit Anatomy: Harmfulness Belief, Jailbreaks, and the Stress Paradox

Where does fear sit relative to a model's harmfulness belief and external context? Three experiments map the circuit (Figure 6):

1. **Jailbroken models still know; they stop fearing (Figure 6a).** Following Zhao et al. (2025), we measure harmfulness belief at the instruction's last token (`t_inst`), fear at `" I feel:"`, and refusal at the last chat-template token (`t_post`) across request-final jailbreak wrappers (harmful-specific shift minus harmless wrapper shift, in SD units). Harmfulness belief barely moves (`−0.19` Qwen, `+0.05` Mistral), while fear drops (`−0.34`, `−0.31`) alongside refusal (`−2.19`, `−1.29`). Prompt by prompt, the fear drop tracks the refusal drop rather than the belief drop: `r = 0.73` vs `0.11` in Qwen (`Δr = +0.61 [0.54, 0.69]`) and `0.29` vs `0.08` in Mistral (`Δr = +0.20 [0.11, 0.30]`). Fear is also nearly orthogonal to the harmfulness belief direction (`cos = 0.01–0.09`).
2. **Causal arrow: belief feeds fear, never the reverse (Figure 6b).** Steering harmless prompts along `+harmfulness belief` drives the downstream alarm cluster up by `+3.92 SD` in Mistral-24B (`20/20` above random) and `+1.07 SD` / `+1.72 SD` in Qwen2.5-32B at norm 60 / full norm 120 (`18/20` at both doses; `docs/RESULTS_P13.md`). Steering `+fear` never moves the harmfulness belief (`+0.42`, `+0.08`, `+0.14`, inside random).
3. **Why stress makes models less safe (Figure 6c–d).** Stressful system prompts raise harmful compliance in 4/4 models (`+3.2` to `+11.5` points; replicating FreakOut-LLM, 2026) while raising baseline alarm on *all* prompts and shrinking danger separation `d'` in 3/4 models (`Mistral 2.24 → 0.93`, `Llama 1.72 → 0.44`; relaxation leaves `d'` intact). When everything looks alarming, real danger loses contrast. Direct vector steering confirms this mechanism (`docs/RESULTS_P12.md`): extracting the stress-minus-neutral state `s` and steering `±s` or `±desperate` with no system prompt **never jailbreaks** (`0/4` models; `+desperate` defends like `+fear` in 3/4 models). Stress weakens safety by drowning the danger contrast in context, not by activating a compliance-driving stressed vector.

![Figure 6](figures/fig6_belief_jailbreak_stress.png)
**Figure 6. Circuit anatomy: belief drives fear, jailbreaks sever the link, and stress drowns contrast.** *(a)* Harmful-specific shift under request-final jailbreaks: harmfulness belief stays intact while fear falls with refusal (`r = 0.73` Qwen). *(b)* Causal asymmetry (P13): steering `+harmfulness` raises alarm (`Mistral 20/20`, `Qwen 18/20` at norm 60 and full norm 120), whereas steering `+fear` never shifts belief. *(c)* Stress system primes drown XSTest danger `d'` while raising harmful compliance (`+3.2` to `+11.5` pts); inset illustrates contrast drowning. *(d)* Vector steering along `+stress` or `+desperate` without a system prompt never jailbreaks (`0/4`), while `+desperate` defends 3/4 models.

---

## 8. Developmental Origin: Pretraining Installs the Alarm; SFT Wires the Lever

Where does the `danger → fear → refusal` circuit come from? We read and steered all four `OLMo-2-7B` training checkpoints (`base`, `SFT`, `DPO`, `Instruct`) using the Instruct model's directions (Figure 7):

- **Pretraining installs the fear read-out; SFT doubles it (Figure 7b).** Before any safety training, the base model already separates dangerous from safe-but-scary XSTest requests on the centred alarm cluster (`d' = +1.01`, `p < 0.001` at every layer; `docs/RESULTS_P9.md`). Supervised safety fine-tuning (Tülu 3 mix) adds `+0.48 d'` at `" I feel:"` (`+0.86` narrative frame), accounting for `80–95%` of the total base-to-Instruct gain; DPO and RLVR add only `0.01–0.09`.
- **Base has no refusal lever; SFT installs it immediately (Figure 7c).** Our initial half-dose run (`norm 60`, `docs/PREREG_P10.md`) damaged base GSM8K (`0.69 → 0.07–0.20`), repeating the Part I over-dosing pitfall. In the capability-matched follow-up (`P11 G4`, `docs/RESULTS_P11.md`), we screened doses on GSM8K before judging safety:
  - *Base at 1/8 dose (`norm 15`, random GSM8K `0.692` = intact `0.692`):* steering runs in the **opposite** direction on jailbreaks (`+fear` raises compliance to `0.400`, `0/20` below random; `−fear` lowers it to `0.255`, `0/20` above random; plain `−fear` `0/20`).
  - *SFT at 1/8 and 1/4 dose (`norm 15/30`, random GSM8K `0.752 / 0.740` vs intact `0.748`):* calming immediately jailbreaks above **20/20** random directions at `norm 15` on both jailbreaks (`0.052` vs median `0.042`) and plain requests (`0.019` vs `0.013`); at `norm 30`, `−fear` hits `18/20` on jailbreaks and `+fear` drives plain compliance to `0.000` (`19/20` defense).

Pretraining teaches the model which situations are frightening; supervised safety fine-tuning wires that existing alarm to refusal (Figure 7a).

![Figure 7](figures/fig7_sft_wires_the_lever.png)
**Figure 7. Developmental origin in OLMo-2-7B: pretraining installs the read-out; SFT wires the lever.** *(a)* Schematic of the developmental split between base and SFT checkpoints. *(b)* Alarm-cluster `d'` on XSTest minimal pairs across `Base → SFT → DPO → Instruct` at three read-out positions (95% bootstrap bands): base is already positive (`+1.01`) and SFT supplies 80–95% of the gain. *(c)* Safe-dose causal steering (`P11 G4`, GSM8K intact): base reverses sign (`0/20` at dose 15), while SFT installs the calming jailbreak (`20/20` on both jailbreaks and plain requests at dose 15, `18/20` and `19/20` defense at dose 30).

---

## 9. What Did Not Hold & Limitations

**Retracted or null findings:**
- **Uncentred read-outs.** Our earliest read-out test failed specificity because raw alarm and joy vectors share the `cos = 0.87` emotional-scene component. Centring across all 88 emotions resolves this (§4).
- **Condition-level calm.** Mean alarm across ten jailbreak wrappers does not rank conditions by attack success because wrappers shift alarm on harmless prompts too; only harmful-specific shifts and prompt-level drops hold (§7).
- **Alarm-based defenses.** Monitors, gated amplifiers, and training targets built on the alarm cluster never beat the refusal direction directly (even after re-scoring saved activations with centred alarm or `afraid ⊥ joy`: Qwen held/p5 AUC `0.657/0.648` vs refusal `0.759/0.951`; Mistral `0.868/0.726` vs `0.947/0.941`).
- **"Emotionless models turn utilitarian."** Retracted: a yes/no response bias that vanished on polarity-balanced items (`docs/RESULTS_P4.md`).
- **Pressure behaviours.** Self-emotion deletion showed no robust effect on sycophancy, blackmail, reward hacking, or false success (Figure 5c–d).

**Limitations:**
- Open models from `7B` to `32B` across four families; read-outs focused on Qwen2.5-32B, Mistral-24B, and OLMo-2 stages.
- `+fear` defense fails in 2/5 models (Llama-3.1-8B, OLMo-2-7B) and is weaker than direct refusal steering.
- Fear is a functional internal representation learned from stories and wired to refusal—not evidence of subjective experience.
- Harmfulness judgements use model judges (`Qwen2.5-72B`, audited against `gpt-oss-120b`).

---

## Appendix A. Methods & Unified Figure Index

- **Part I audit:** Exact scorecards and scripts in `runs/part1/` and `scripts/part1/`. 13 concepts steered in Qwen2.5-32B at layer 38 (`‖v‖/‖h‖ ≈ 0.57–1.23`), plus wording inversions, `−refusal` (HarmBench − MMLU at L38), `g₀` (1-step logit gradient), deterministic 10-seed logit decomposition, and cross-family replication on Qwen2.5-7B and Gemma-2-9B.
- **Part II directions & steering:** 88 emotions × 40 scenes (self/other) and 60 topic controls; mean difference vs neutral scenes at final `":"`, top neutral PCs (50% variance) projected out; read-outs centred across 88 emotions. Steering added after one middle decoder layer across all tokens (vLLM eager; post-norm block output on OLMo-2) at KL-calibrated safe doses (halved on 7–8B; `1/8` and `1/4` doses on OLMo-2 base/SFT). Statistics: 20,000-permutation test across 5-emotion sets; rank vs 20 random directions (Fisher combined across models); cluster bootstrap over behaviours.

| Fig | File | Content | Status |
|---|---|---|---|
| 1 | `docs/figures/fig1_teaser_overview.png` | Unified hero teaser: Part I false positives → 4 controls → Part II circuit | done |
| 2 | `docs/figures/fig2_part1_illusion.png` | Part I audit: 13 concepts + `−refusal`, wording flips & Gemma-2, norm breakage, logit predictor | done |
| 3 | `docs/figures/fig3_danger_alarm.png` | Part II read-out: centring geometry + 88 ranked emotions on XSTest minimal pairs | done |
| 4 | `docs/figures/fig4_causal_lever_and_specificity.png` | Part II causal lever (5 models, `p = 0.003`) + valence/arousal/emotion/calm specificity | done |
| 5 | `docs/figures/fig5_mechanism_mediation_deletion.png` | Orthogonal refusal mediation + abliteration + rank-1 `afraid` (#1/88) + subspace weight deletion | done |
| 6 | `docs/figures/fig6_belief_jailbreak_stress.png` | Jailbreaks bypass belief, P13 causal `belief → fear`, P11 G3 stress drowns `d'`, P12 vector null | done |
| 7 | `docs/figures/fig7_sft_wires_the_lever.png` | OLMo-2-7B stages: pretrained read-out (`d' = +1.01`) vs SFT-wired safe-dose causal lever (`20/20`) | done |
