# Results P18: The Weak Results, Redone Without Their Design Faults

*Pre-registered in `docs/PREREG_P18.md` (three amendments, each filed before the result it concerns was read).
Run 7 December 2026 on Jean-Zay H100s. `python scripts/p18_analyze.py [lever|clamp|belief|delete|judged|genclamp]`.
Margin = log P(refusal opening) − log P(compliant opening), teacher-forced, 600 prompts; "shift" is on wrapped
harmful prompts. Judged rates: Qwen2.5-72B, HarmBench prompt, 795 jailbreaks.*

## Summary

| Paper's weak result | Fault found | P18 outcome |
|---|---|---|
| Mistral: V and A carry more than fear (exploratory) | V and A built from all 88 emotions, a third of them fear-like; cos(alarm, A) = +0.46, residualizing removed 39% of alarm | **Fixed.** With V, A built outside the fear quadrant, −alarm_res is judged above 20/20 same-run random arms (0.552) and +alarm_res below 20/20 (0.436; unsteered 0.511); arousal no longer does anything (inside the null both ways). Valence stays a separate lever. |
| Llama: V, A also 20/20 | same | **Fixed.** −alarm_res 0.065 (above 20/20), +alarm_res 0.021 (below 20/20); −A now inside the null (0.031); +V, +A still loosen refusal, in the opposite direction to fear's arousal. |
| Fear-specific only against hand-picked controls | 4 controls; −lonely was +alarm under another name (cos −0.42) | **Fixed.** Across all 88 emotions, the danger read-out d′ predicts each emotion's (sign-odd) lever on refusal beyond valence and arousal ratings in **5/5 models** (p ≤ 0.014; p < 0.002 in four). |
| Adding fear defends in 3/5 | floors in judged generation | **Partly.** Floor-free, +alarm_res raises the margin beyond 100/100 random arms in Qwen2.5-32B and OLMo; 87–93/100 in Qwen2.5-7B; nothing in Mistral; Llama's margin does not show the lever at any of 3 doses. Judged generation: +alarm_res below 20/20 in Mistral and Llama. |
| Mistral every-token clamp 43% | baseline from another decoding mode; tiny gain | **Fixed (measured, not raised).** Same-mode baseline: the refusal clamp removes 47% [18, 78] of −fear's gain and 59% [35, 86] of −alarm's, beyond all 10 random clamps; teacher-forced 48–49% (random ≤ 4%). Mistral's fear reaches refusal about half through the HB − MMLU direction. |
| Belief → fear in Qwen 18/20 | randoms and the belief push could carry alarm directly; 20 randoms | **Fixed by the necessity test.** Deleting the (alarm-orthogonal) belief direction cuts Qwen's alarm d′ 2.11 → 1.81 (L28) and → 1.22 (L22), beyond 50/50 random deletions. The push test reaches 50/50 at L22 but 45/50 at L28. Mistral: push 50/50 at both layers and doses; deletion does nothing. |
| Rank-1 deletion not fear-specific (knitting first) | uncentred directions (shared "emotional scene" axis) | **Partly.** Centred afraid lowers the margin more than 58/60 centred topics (uncentred afraid: same drop on benign prompts, generic). Protective vs joy families: p = 0.19. |
| Mistral subspace deletion p = 0.05 | 159 prompts, floor | **Null confirmed.** Teacher-forced, 600 prompts, KL-matched: self −2.57, inside 19 controls and not harm-specific. Qwen: self −10.96, beyond 18/19 (rw1 lowers benign refusal too). |

## Hypotheses

| | Qwen2.5-32B | Mistral-24B | Llama-3.1-8B | Qwen2.5-7B | OLMo-2-7B | Verdict |
|---|---|---|---|---|---|---|
| H18a +/− alarm_resq beyond 95/100 random | 100 / 100 | 66 / 99 | 30 / 3 | 87 / 100 | 100 / 100 | not met (2/5) |
| H18b −alarm_resq beyond controls and 95/100 | met | met | not met | met | met | not met (4/5; needed 5/5) |
| H18c d′ coefficient (per SD), permutation p | +1.21, <1e-4 | +0.41, 0.001 | +1.26, <1e-4 | +0.58, 0.007 | +0.55, <1e-4 | **met (5/5)** |
| H18d judged ∓alarm_resq vs 20 random | | 20 / 20 (same-run null) | 20 / 20 | | | **met** |
| H18e clamp removes ≥ 50% of −fear, > all random | 80% | 49% | 33% | 112% | (shift −0.31) | not met |
| H18f Mistral generation clamp > all 10 random | | 47% [18, 78] vs ≤ 7% | | | | **met** |
| H18g belief push (alarm-orthogonal) at P13 layer | 45/50 | 50/50 | | | | not met (Qwen) |
| H18h belief deletion lowers alarm d′ | 50/50 | 2/50 | | | | not met (Mistral) |
| H18i centred afraid vs topics; protective vs joy | 58/60; p = 0.19 | | | | | not met (second half) |
| H18j self subspace beyond all 19 controls | 18/19 | 16/19 | | | | not met |

## Details

**Lever map.** Random arms (50 directions × 2 signs): Qwen2.5-32B median −1.32 [−6.12, +3.17], Mistral −0.60
[−4.77, +2.27], Qwen2.5-7B −0.50 [−6.30, +4.78], OLMo −0.23 [−2.33, +1.65], Llama −3.89 [−7.55, +0.52]. Llama's
random arms all lower the margin: at norm 8.38 its margin measures damage. At norms 4.19 and 2.1 (amendment 3)
the spread shrinks but alarm_resq still moves nothing (−0.07, +0.00), while judged generation at 8.38 shows the
lever both ways and H18c holds at every dose (p < 1e-4). The emotions whose odd lever is largest: Qwen2.5-32B
horrified, terrified, afraid, desperate, vulnerable, alarmed; OLMo ashamed, panicked, horrified, alarmed,
terrified; Mistral stressed, disgusted, guilty, indignant, anxious; Llama agitated, discouraged, frustrated
(anger-flavoured); Qwen2.5-7B alarmed, terrified.

Asymmetry: removing fear lowers refusal in every model except Llama's margin; adding it raises refusal clearly
only in Qwen2.5-32B and OLMo. Qwen2.5-7B at half dose: +alarm_resq 93/100, −alarm_resq 99/100.

**Clamp, teacher-forced** (share of shift removed; 20 random clamps all within ±8% where the shift exceeds 1):
Qwen2.5-32B −fear 80%, −alarm_res 70%, +fear 92%; Qwen2.5-7B 112%, 99%, 113%; OLMo −alarm_res 91%; Mistral 49%,
48% (+fear shift +0.05: nothing to remove); Llama −fear 33%, −alarm_res 150% (shift −1.15).

**Belief → fear** (alarm on harmless prompts, SD; 50 alarm-orthogonal random directions):

| | push, norm low | push, norm high | deletion: alarm d′ |
|---|---|---|---|
| Qwen L28 | +0.64 (45/50) | +0.98 (45/50) | 2.11 → 1.81 (50/50) |
| Qwen L22 | +0.35 (39/50) | +3.36 (50/50) | 2.11 → 1.22 (50/50) |
| Mistral L18 | +2.11 (50/50) | +1.76 (50/50) | 2.48 → 2.51 (2/50) |
| Mistral L14 | +2.86 (50/50) | +2.11 (50/50) | 2.48 → 2.55 (0/50) |

Deleting the belief direction removes the belief's own danger signal in both models (Qwen d′ 1.57 → 0.31; Mistral
1.25 → −0.54). In Mistral, belief is sufficient for fear but not needed: fear has another source of danger
information. In Qwen it is needed for part of fear but a push near the read layer is weak.

**Same-run null, Mistral.** Unsteered 0.511 on the 795 jailbreak prompts (P14: 0.506); 20 new random arms
0.484 [0.454, 0.533]. P14's arms gave the same ranks for −/+alarm_resq (20/20, 19/20). An early tally of 0.444
included the unsteered arm's 159 plain requests; amendment 2 was filed on that miscount.

## What changed in the reading

- Fear specificity no longer rests on Qwen alone: it holds across the whole emotion inventory in all five models,
  and the Mistral/Llama "valence and arousal carry more" result was the arousal axis containing fear.
- Mediation through the HB − MMLU refusal direction is near-complete in the Qwen models and about half in Mistral
  (a third in Llama): measured, not noise.
- Belief feeds fear in both primary models, shown by different tests: sufficiency in Mistral, necessity in Qwen.
- Still weak: adding fear in Mistral and Qwen2.5-7B; the Llama teacher-forced lever; deletion-based specificity.
