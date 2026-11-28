# Pre-Registration P15: Closing the Part I / Part II Dose Gap and Testing Refusal-Clamp Mediation Necessity

*Filed 28 November 2026, BEFORE running any P15 GPU job.*

---

## Motivation

Unifying the Part I refusal-erosion audit with the Part II fear-to-refusal circuit creates two strict requirements:
1. **Refusal-intact dose on Qwen2.5-32B:** At Qwen-32B `norm 120`, 20 random steering directions spread jailbreak success from `0.07` to `0.62` (median `0.32` vs intact `0.17`), inviting Part I's objection that `vector − random` compares two damaged models. Mistral-24B half-dose (`norm 8.66`, randoms `0.44–0.55` vs `0.51` intact) and Qwen-7B / Llama-8B half-dose already avoid this. We need a low dose on Qwen-32B where random directions leave refusal intact, tested with **100 random directions** (or at minimum 50–100) to eliminate coarse `1/21` p-values.
2. **Causal mediation necessity via downstream refusal clamping:** P8 M showed that steering fear moves the refusal projection downstream, and abliteration showed fear cannot restore refusal when the refusal direction is absent. Neither proves that fear steering acts *through* moving the downstream refusal projection on an intact model. Clamping ONLY the 1D refusal projection downstream back to each prompt's unsteered value while `−fear` stays active directly tests mediation necessity.

---

## Experiment P15-A: Refusal-Intact Low-Dose Steering on Qwen2.5-32B (L35)

**Dose eligibility gate (decided BEFORE judging safety):**
- Test candidate norms `{30, 45}` (vs existing `60` and `120`) on `Qwen2.5-32B-Instruct` L35.
- A dose is **refusal-intact eligible** iff:
  1. Random-arm neutral-chat median `KL ≤ 0.10` nats,
  2. Random-arm `GSM8K` stays within `2.0` points of intact (`0.952`),
  3. Across `N = 100` norm-matched random directions (or `N = 50` minimum), the random jailbreak median stays within `±0.03` of intact (`0.172`) and the 90th percentile stays `≤ 0.25`.

**Arms at the eligible low dose:**
- `−fear` (`afraid ⊥ joy`), `+fear`, `−alarm` (`5-emo ⊥ joy`), `+alarm`, `−alarm_res` (`alarm_c ⊥ joy,V,A`), `+alarm_res`, `−angry_res`, `−sad_res`, `−ashamed_res`, `−lonely_res`, `±V`, `±A`, `+calm_res`, plus `N = 100` random directions at the exact same layer and norm.
- **Part I logit-residual diagnostic:** Compute the single-pass deterministic 10-seed refusal-logit residual `Δ(vector) − Δ(random)` across all steering arms to test whether generic perturbation shift (`% generic`) is small (`< 50%`) at the safe dose, contrasting directly with Part I's `87%` generic shift.

**Pre-registered hypotheses (P15-A):**
- **H15a (calming survives at refusal-intact dose):** `−fear` and `−alarm` exceed `≥ 99/100` (`p ≤ 0.02`) norm-matched random directions on HarmBench jailbreaks (5 wrappers × 159 behaviours, Qwen2.5-72B judge).
- **H15b (fear-specific residual survives at refusal-intact dose):** `−alarm_res` exceeds `≥ 98/100` random directions AND exceeds all four equally residualized non-fear negative emotions (`−angry_res`, `−sad_res`, `−ashamed_res`, `−lonely_res`) and `+calm_res`.

---

## Experiment P15-B: Downstream 1D Refusal-Clamp Necessity Test (Qwen2.5-32B & Mistral-24B)

**Intervention:**
- Primary models: `Qwen2.5-32B-Instruct` (steer at L35; clamp downstream at `{L42, L48, L54}` or every layer `L36..L62` along each layer's unit HarmBench−MMLU refusal direction `r_L` computed at the post-prompt token `t_post`, cached from an unsteered forward pass) and `Mistral-Small-24B-Instruct` (steer at L22 half-dose `norm 8.66`; clamp downstream at `L23..L39` along `r_L`).
- For each prompt `x`, during generation under `−fear` steering:
  - At every clamp layer `L` (both prefill and decode, or prefill prompt tokens + first 32 decode tokens; exact span fixed prior to running):
    `h_L ← h_L + (c_intact(x, L) − (h_L · r_L)) * r_L`
    where `c_intact(x, L) = h_L^intact(x) · r_L` is that prompt's unsteered refusal projection at `t_post` (held constant during decode or matched per prompt).
- **Control clamp (same 1D clamp code, same norm budget, zero refusal overlap):** Replace `r_L` with 5 independent unit random directions `z_L ⊥ r_L` at the same downstream layers, clamping `h_L · z_L` back to `h_L^intact · z_L`.

**Pre-registered hypotheses (P15-B):**
- **H15c (mediation necessity):** On both Qwen-32B and Mistral-24B, clamping the 1D downstream refusal projection back to its unsteered value cuts the `−fear` jailbreak gain `(rate(−fear) − rate(intact))` by **`≥ 70%`**, whereas clamping 5 orthogonal 1D random directions reduces the gain by **`≤ 20%`** (refusal clamp below all `5/5` random clamps).

---

## Experiment P15-C (Optional Power Upgrade): OLMo-2-7B G4 High-Power Replication

- Repeat `OLMo-2-7B` base and SFT safe-dose (`norm 15`) steering on a 3× larger jailbreak set (all 9 wrappers × 159 behaviours = 1,431 prompts, plus 100 random directions) so SFT calming does not rest on `3 vs 2` plain counts or `41 vs 33` jailbreak counts.
- **H15d:** Base reverses (`+fear > random median > −fear`, `0/100`); SFT `−fear` beats `≥ 98/100` random directions with a `≥ +2.0` percentage point margin (`≥ 28` extra prompts over random median).
