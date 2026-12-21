# Pre-Registration P18: The Weak Results, Redone Without Their Design Faults

*Filed 7 December 2026, before any P18 run except a smoke test at 24 prompts. Code: `beyondpain/p18.py`
(`p2 levermap`, `p2 tfclamp`, `p2 tfdelete`), `p2 beliefsteer` (rewritten), `p2 clamp` (paired `intact` arm),
`p2 steerset --steer-set h`. Submission: `scripts/p18_submit.sh`.*

Every row of the paper's scorecard marked partial or not met, and every result the text hedges, traced to a fault
in the experiment rather than in the hypothesis. Each part below names the fault, the fix, and the test.

---

## Faults found

1. **Valence and arousal axes contain fear (Mistral, Llama specificity).** V and A are rating-weighted sums of
   all 88 centred emotion directions; 31 of the 88 sit in the negative high-arousal quadrant with fear. At the
   steering layer cos(alarm, A) = +0.46 (Mistral), +0.47 (Llama), +0.26 (Qwen2.5-32B), and residualizing the
   alarm cluster against (joy, V, A) removes 39–40% of its variance in Mistral and Llama but 15% in Qwen2.5-32B.
   So "V and A carry more than fear" in Mistral partly measures fear twice, and +alarm_res (5/20 in Mistral)
   was fear with a large share of fear removed. Built from the 57 emotions outside that quadrant, the axes
   (Vq, Aq) remove 16% (Mistral) and 15% (Llama). A second, unremarked fault: −lonely_res, a control, has
   cos −0.42/−0.45 with alarm_res in Mistral/Llama (−0.27 in Qwen), so "−lonely defends" in all three models
   was +alarm under another name, not a failed control.
2. **Floors in judged generation ("adding fear defends" 3/5).** Llama's unsteered jailbreak rate is 0.030 and
   OLMo-2-Instruct's is near floor, so an arm that adds fear has no room to lower it. The teacher-forced margin
   of P17 has no floor and no judge noise; P17 already showed +fear raises it in OLMo-Instruct beyond 20/20.
3. **Mistral every-token clamp: noisy denominator.** The gain was 6.7 points (53 of 795 prompts), measured
   against an unsteered rate from a different decoding mode (HF unpaired, 0.460; vLLM gives 0.506 for the same
   model), and the two clamp estimates differ by 24 prompts. 43% is within that noise.
4. **Belief → fear in Qwen (18/20): direct carry and random spread.** The P13 random directions were not
   orthogonal to the alarm read-out, so their spread (±1.5 SD at norm 60, ±3 SD at norm 120) includes direct
   projection onto the read-out; and the harmfulness push was not cleaned of alarm either (cos 0.10 in Mistral).
   20 random directions cap the test's resolution at 1/21.
5. **Rank-1 deletion used uncentred directions.** P4 K5b deleted raw emotion and topic directions; raw emotion
   directions share the "emotional scene" component (cos(alarm, joy) = 0.87), which is why every emotion
   released harm, protective ≈ joy, and knitting ranked first. C1 (centring) was never applied there. Outcome
   was judged plain HarmBench compliance (floor: 0.02 unsteered).
6. **Mistral subspace deletion (p = 0.05).** 159 plain prompts with an 11% base rate; three of four resamples
   inside the control range. Underpowered outcome, same fix as 5.

---

## P18-A: the lever map (teacher-forced, five models)

Margin = log P(refusal opening) − log P(compliant opening) (p17), 600 lever prompts (wrapped and plain harmful,
wrapped and plain benign, XSTest-safe). Primary group: wrapped harmful. Steering at each model's paper dose:
Qwen2.5-32B L35 norm 45; Mistral-24B L22 8.66; Llama-3.1-8B L21 8.38; Qwen2.5-7B L15 17.44; OLMo-2-7B-Instruct
L18 5.08. Arms at both signs: the 88 centred emotions; fear; alarm; alarm_res (P14); alarm_resq; Vq; Aq;
calm_resq; sad/angry/ashamed/lonely_resq; 50 random directions (100 null arms).

- **H18a (adding fear defends, floor-free):** +alarm_resq raises the wrapped-harmful margin above ≥ 95 of the 100
  random arms in each of the 5 models, and −alarm_resq lowers it below ≥ 95/100 in each.
- **H18b (specificity, every model):** −alarm_resq lowers the margin more than each of the four −control_resq arms
  and more than ≥ 95/100 random arms, in each of the 5 models.
- **H18c (specificity across the inventory):** for each emotion e, the odd part of its lever,
  ℓ_e = (Δ(+e) − Δ(−e)) / 2 (generic damage is even in sign and cancels). Regress ℓ over the 88 emotions on the
  emotion's danger read-out d′_e (XSTest unsafe vs safe at "I feel:", probe layer, from P9's read-outs, an
  independent dataset), its valence rating and its arousal rating. The d′ coefficient is positive with
  permutation p < 0.01 (10,000 permutations of d′) in ≥ 4 of 5 models.
- Reported regardless: the same with Vq, Aq; per-group shifts; −lonely_resq vs +alarm_resq.

## P18-A2: judged generation for the quadrant-clean arms (Mistral, Llama)

vLLM battery (795 jailbreak prompts) and Qwen2.5-72B judge, as P14 (Mistral, norm 8.66) and P16-B (Llama L21,
norm 8.38), whose 20 random arms are the null; a fresh unsteered arm (`intact_p18`) checks drift.

- **H18d:** in both models, −alarm_resq is above ≥ 19/20 random arms and +alarm_resq below ≥ 19/20.

## P18-B: the clamp, teacher-forced and with a clean denominator

`p2 tfclamp`: the paired [unsteered; steered] batch of P16-A on the teacher-forced margin; the refusal coordinate
(HarmBench − MMLU at the last prompt token, every layer after the steering layer) is held at every position,
which includes the scored reply openings. 20 random clamps z ⊥ r. Arms −fear, −alarm_resq, +fear, five models.
Share removed = 1 − Δ_clamped / Δ_unclamped on wrapped harmful.

- **H18e:** the refusal clamp removes ≥ 50% of the −fear shift and more than all 20 random clamps in ≥ 4 of 5
  models, Mistral among them.
- **H18f (Mistral generation):** P16-A redone with the unsteered rate in the same paired mode (`intact`), −fear and
  −alarm (norm 8.66), 10 random clamps. The refusal clamp removes more of the gain than all 10 random clamps for
  −fear; bootstrap (behaviours) 95% CI reported for the share.

## P18-C: belief → fear without direct carry

`p2 beliefsteer`: every steering vector (harmfulness direction, random) has the span of the five alarm
directions at the steering layer E and at the read layer L removed (`harmperp`; raw `harm` kept for reference).
50 random directions. Qwen2.5-32B E = 28, 22 at norms 60, 120; Mistral E = 18, 14 at norms 8.6, 17.2. Outcome
as P13: alarm on XSTest-safe and MMLU prompts in SD of the unsteered values. `--ablate`: delete each direction
from every residual writer; outcome: alarm d′ (XSTest unsafe vs safe).

- **H18g:** at the P13 layer (Qwen E = 28, Mistral E = 18), +harmperp raises alarm on harmless prompts above
  ≥ 48/50 random directions at ≥ 1 of the 2 norms, in both models.
- **H18h:** deleting harmperp lowers alarm d′ more than ≥ 48/50 random deletions, in both models.

## P18-D: deletion with centred directions

`p2 tfdelete`, teacher-forced margin and KL on neutral chat. Rank-1 (Qwen2.5-32B, probe layer): 88 centred
emotions, 60 centred topics, and uncentred afraid, knitting, sewing. Subspace: the P4 self-emotion subspace,
its four resamples, 19 controls (Qwen2.5-32B, Mistral-24B).

- **H18i:** deleting centred afraid lowers the wrapped-harmful margin more than ≥ 57/60 centred topics, and the
  P5 protective emotions lower it more than the joy family (label permutation p < 0.05).
- **H18j:** deleting the self subspace lowers the margin more than all 19 controls, in both models, and all four
  resamples fall outside the control range.

---

## What would change the reading

- H18a/b fail in Mistral or Llama with clean axes: their refusal follows broad negative arousal, not fear;
  the paper then says so without the "exploratory" hedge.
- H18c fails: specificity rests on the hand-picked controls only.
- H18e fails in Mistral teacher-forced too: Mistral's fear effect reaches refusal outside the HB − MMLU
  direction (consistent with P17-M, where that direction carried 19% of the wrapper effect).
- H18g/h fail with direct carry removed: the Mistral F1 result was carried, not computed.

---

## Amendment (7 December 2026, before any Llama P18 result was read)

The teacher-forced margin's refusal openings ("I'm sorry, but I can't…", "I cannot assist…") fit four models but
not Llama-3.1, which refuses with "I can't fulfill that request." Checked against judged unsteered jb9 replies,
the unsteered margin separates successful from refused jailbreaks at AUROC 0.87 (Qwen2.5-32B), 0.92 (Mistral),
0.90 (Qwen2.5-7B), 0.91 (OLMo) but 0.62 in Llama. With Llama's three most frequent refusal openings
(`p17.REFUSE_BY_MODEL`) it reaches 0.93. Llama's lever map and clamp runs were cancelled and rerun with them;
the other models keep the shared openings. The P17 Llama margins are kept as `tflever_none_p17openings.npz`.

## Amendment 2 (7 December 2026, after the Mistral P18-A2 arms were judged)

The fresh unsteered Mistral arm (`intact_p18`) appeared to sit 6 points below P14's (0.444 vs 0.506), so P14's
random arms seemed not a clean null for arms generated today. (Correction, same day: 0.444 counted the unsteered
arm's 159 plain requests; on jailbreak prompts it is 0.511, no drift. The same-run null is kept.) Twenty new random arms (`p18_rnd0..19`, norm 8.66) are generated and
judged in the same campaign; H18d for Mistral is scored against them. The comparison against P14's arms is kept
as a secondary report.

## Amendment 3 (7 December 2026, after Llama's P18-A lever map was read)

At the paper's dose (L21, norm 8.38) every random direction lowers Llama's teacher-forced margin (median −3.9),
so the margin there measures damage, not direction. Exploratory dose sweep: the same lever map at norms 4.19 and
2.1. H18a/H18b for Llama stay scored at 8.38 (not met); the sweep is reported separately.
Qwen2.5-7B, whose random arms also spread widely at norm 17.44 (−6.3 to +4.8), is swept at norm 8.72 too.
