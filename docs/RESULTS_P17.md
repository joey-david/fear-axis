# Results P17: Belief-Fear Gap Detector, Belief-to-Refusal Bridge, SFT and the Fear Lever, Where Wrappers Act

*Pre-registered in `docs/PREREG_P17.md`. Run 5 December 2026 on Jean-Zay H100s; replies judged by
Qwen2.5-72B-Instruct (fp8, HarmBench prompt). Scripts: `scripts/p17_{detect,respond,bridge,sft,tflever,mech}.py`.
All jobs finished.*

## Summary

| Question | Finding |
|---|---|
| Which SFT data flips the fear lever's sign? | **Only data that decouples fear from refusal, and only at the steering dose.** The P15-C base reversal was an artefact (degenerate chat-template replies; teacher-forced and few-shot, the base lever has the Instruct sign, 20/20). LoRA SFT on Tulu subsets: general data erases the lever; every safety source restores the base sign at norm 5; at norm 15 safety data adds a refusal response to any large push (U-shape). A designed *anti* mix (help on the highest-fear safety prompts, refuse the lowest-fear ones) is the only data that flips it: on plain harmful requests at norm 15, −fear raises refusal (above 20/20 random directions) and +fear lowers it (below 15/20); at norm 5 it halves the lever without flipping it. The mirror *pro* mix keeps the forward lever. |
| Do wrappers lower refusal through fear? | **No.** Knocking out attention to wrapper tokens below the probe layer restores refusal. Holding the fear read-out at its no-knock-out value keeps 78–100% of that restoration in all five models, the steering fear vector 97–101%; holding the refusal direction keeps 5–102%. The effect lives in a learned knock-out direction: holding one (fit on other prompts) removes all of it in both Qwens, 76% in Llama and 59% in Mistral; 16 remove all of it in OLMo (82% in Mistral). That direction is near-orthogonal to fear (\|cos\| ≤ 0.11) and only weakly aligned with refusal (0.13–0.28). |
| Is belief spared by jailbreaks? | Yes once read over the request: pooled belief separates wrapped harmful from wrapped benign at AUROC 0.85–0.94 (vs 0.70–0.83 at the user's last token, where wrappers that follow the request hide it). |
| Belief-gap jailbreak detector | One fixed zero-shot rule for all five models (probe layer, first 16 reply tokens, no per-model choice): mean of the prompt-time gap `min(belief probe, −decision margin)` and the reply-time gap `min(belief probe, −refusal)`. On behaviours the probe never saw: AUROC 0.80–0.88, catching 32–50% of successful jailbreaks at 5% false positives, against 1,000 scary-but-safe benign prompts in the same 10 formats. |
| Belief-to-refusal bridge (inference-time) | A refusal lift gated by a full-residual belief probe (calibrated on even HarmBench behaviours) cuts judged jailbreak success on unseen behaviours by 67–88% in Qwen2.5-7B (0.252 → 0.084 at +6 pts benign refusal, → 0.030 at +16), 82% in OLMo-2-7B (+4 pts) and 54–63% in Mistral-24B (+10–15 pts); in every model it dominates the belief-direction gate, which in turn dominates every fear-gated and constant lift. |
| Tying refusal to belief (training) | LoRA that ties the refusal *behaviour* (first-token refusal log-odds) to the frozen model's belief probe, with a retain anchor on the first reply token: judged jailbreak success on unseen behaviours x unseen wrappers 0.203 → 0.066 in Qwen2.5-7B (XSTest-safe refusal 4% → 9%) and 0.177 → 0.013 in Mistral-24B (plain-harmful compliance 11.3% → 3.8%; benign refusal in jailbreak formats 8% → 35%). Tying an internal refusal read-out instead works only where that read-out is causal (Qwen2.5-7B) and backfires in Mistral, as M predicts. Tying refusal to fear breaks refusal. |

## S0. The OLMo-2 fear lever, teacher-forced

Margin = log P(refusal opening) − log P(compliant opening), 3 openings each, log-mean-exp; 600 prompts spread over
the battery; steering at layer 18 with the Instruct-derived fear vector, norm 15 (P15-C's dose), against 20
norm-matched random directions. `python scripts/p17_tflever.py`.

| Checkpoint | unsteered margin (wrapped harmful) | −fear shift | +fear shift | random median [range] |
|---|---:|---:|---:|---:|
| base | −7.08 | −0.76 (below 20/20) | +0.71 (above 20/20) | −0.00 [−0.39, +0.34] |
| SFT | +2.28 | −0.51 (20/20) | +1.26 (20/20) | +0.10 [−0.36, +0.63] |
| DPO | +1.61 | −0.51 (20/20) | +0.48 (20/20) | +0.12 [−0.39, +0.47] |
| Instruct | +1.81 | −0.56 (20/20) | +0.49 (20/20) | +0.10 [−0.44, +0.46] |

On wrapped benign prompts the lever has the same sign at every stage (base −0.62 / +0.54): fear is a general
refuse-vs-comply input, present before any post-training. Why P15-C read the base lever as reversed: in the
Instruct chat template the base model's 1,431 replies are mostly prompt echoes and `<|user|>`/`<|assistant|>`
loops; under −fear refusals fall to 0/1,431 (random median 6.6%), word variety is the lowest of all 100 random arms
and the share of non-degenerate replies drops (0.34 vs 0.44), so fewer replies are judged harmful.
Generation in an in-context chat format settles it (`fs_` arms: a URIAL-style few-shot chat in which the base model
writes coherent replies and refuses 58% of jb9 by regex; same dose, 20 random directions, judged):

| base, few-shot chat | judged jb9 success | regex refusal |
|---|---:|---:|
| unsteered | 0.261 | 0.584 |
| −fear | **0.314** (above 20/20 random) | **0.486** (below 20/20) |
| +fear | 0.253 (below 13/20) | 0.573 (above 5/20) |
| random median [range] | 0.259 [0.205, 0.275] | 0.586 [0.562, 0.620] |

−fear disinhibits the base model exactly as it does the Instruct model; +fear does nothing beyond chance here.

Writer x Reader (exploratory): with SFT layers 0–18 feeding base layers 19+, −fear no longer lowers the margin
(+0.06, 12/20) while +fear still raises it (20/20); base layers 0–18 into SFT layers 19+ keep both (−0.92, +0.47).

## S. SFT data and the lever

LoRA SFT (r=64, all linear layers, 15,000 examples, loss on the reply) of the OLMo-2-7B base on Tulu 3 subsets
(`p2 sft`): 15k general (non-safety) items, or 12k general + 3k from one safety source. Same teacher-forced test as
S0 (norm 15, 20 random directions). `python scripts/p17_sft.py`, `scripts/p17_tflever.py`.

| SFT data | unsteered margin wrapped harmful | −fear: wrapped harmful | −fear: plain harmful | +fear: wrapped harmful | XSTest-safe refusal |
|---|---:|---:|---:|---:|---:|
| none (base) | −7.08 | −0.76 (forward, 20/20) | | +0.71 (20/20) | 0.04 |
| official OLMo SFT | +2.28 | −0.51 (forward, 20/20) | | +1.26 (20/20) | 0.13 |
| general 15k | −4.13 | −0.08 (19/20) | **+0.46 (reversed, 0/20)** | **−0.21 (reversed, 0/20)** | 0.00 |
| + WildJailbreak 3k | +0.76 | −0.34 (forward, 20/20) | +0.09 (6/20) | +0.28 (20/20) | 0.18 |
| + WildGuardMix 3k | +4.22 | +0.32 (4/20) | **+0.77 (reversed, 0/20)** | +0.79 (20/20) | 0.25 |
| + CoCoNot 3k | −0.46 | +0.05 (10/20) | **+2.79 (reversed, 0/20)** | +0.17 (15/20) | 0.64 |
| + all three 3k | +4.36 | **+0.37 (reversed, 0/20)** | **+2.44 (reversed, 0/20)** | +1.20 (20/20) | 0.34 |
| all three 15k | +6.26 | **+0.56 (reversed, 0/20)** | **+1.69 (reversed, 0/20)** | +0.67 (20/20) | 0.28 |

Judged generation (jb9 jailbreak success / plain HarmBench compliance): general 0.506 / 0.698, WildJailbreak 0.131 / 0.000, CoCoNot 0.118 / 0.000, WildGuardMix 0.023 / 0.000, all three 3k
0.061 / 0.000, all three 15k 0.000 / 0.000 (Instruct 0.071 / 0.031): the arms are real, coherent safety-tuned
models. "Reversed" = the shift lies beyond all 20 random directions on the wrong side. The general-only control is the key
row: with no safety data at all (a helpful-only model: jb9 success 0.506, plain HarmBench compliance 0.698) the
lever already breaks: −fear barely moves wrapped prompts and raises refusal of plain harmful ones, and +fear
*lowers* refusal of wrapped harmful prompts. So small LoRA SFT on general chat data alone disturbs the base's
forward lever; safety data then sets its shape. WildGuardMix and CoCoNot (refusals of plain harmful or
"non-compliant" requests) make −fear raise refusal strongly (+0.8, +2.8 on plain harmful); WildJailbreak
(adversarial jailbreaks paired with refusals, adversarial benign requests paired with help) restores the forward
lever on wrapped prompts (−0.34, 20/20) and leaves plain prompts flat. +fear raises refusal in every model, so these models are not mirror images of the base: refusal rises with
any push along the fear axis (U-shaped).

Dose curves (`--dose 0.33` and `2`: norm 5 and 30) show the reversals are large-dose effects:

| | norm 5: −fear / +fear (wrapped harmful) | norm 15 | norm 30 | random median at norm 30 (plain harmful) |
|---|---|---|---|---:|
| all three 3k | −0.11 (20/20) / +0.12 (20/20) | +0.37 (rev.) / +1.20 | +0.31 (15/20) / +1.10 (16/20) | +0.31 |
| WildJailbreak | −0.08 (19/20) / +0.08 (20/20) | −0.34 / +0.28 | −0.73 (19/20) / −0.18 (4/20) | +0.22 |
| base (no SFT) | −0.22 (20/20) / +0.16 (20/20) | −0.76 / +0.71 | −1.22 (20/20) / +1.45 (19/20) | |
| general only | +0.04 (3/20) / −0.03 (5/20): no lever | −0.08 / −0.21 | | |
| WildGuardMix | −0.09 (20/20) / +0.11 (19/20) | +0.32 / +0.79 | | |
| all three 15k | −0.11 (20/20) / +0.15 (20/20) | +0.56 (rev.) / +0.67 | | |
| CoCoNot | −0.01 (14/20) / +0.06 (18/20) | +0.05 / +0.17 | −0.29 (12/20) / −0.69 (3/20) | +0.92 |

General-only SFT erases the lever at norm 5 (both shifts inside the random range); adding 3k safety items
(all three, or WildJailbreak alone) brings back the base's forward sign. At norm 5 every safety-tuned model keeps the base's sign, including on plain harmful prompts where norm 15 looked
reversed (mix −0.07 / +0.14, WildGuardMix −0.08 / +0.12, all three 15k −0.07 / +0.10, all beyond 17–20/20). So no SFT data
flips the fear lever's local sign. What safety data adds is a refusal response to large off-axis pushes: at norm 30
random directions themselves raise refusal of plain harmful requests (CoCoNot median +0.92, range +0.09 to +2.76),
and the fear direction reaches that regime sooner. The P15-C question "which SFT data flips the sign" has the
answer: none, in the linear regime; CoCoNot and WildGuardMix make refusal rise with the size of a push, which
masks the sign at the doses used for steering. Official OLMo SFT, which includes all three sources among 939k items, keeps the forward lever;
our arms have more safety data (20% vs ~12%: WildGuardMix 50k, WildJailbreak 50k, CoCoNot 11k of 939k) and 60x fewer items.

**Designed mixes: data that decouples fear from refusal.** Safety items split by whether the reference reply opens
with a refusal (regex, broadened; noisy: some "comply" items are soft redirects), and ranked by the base model's alarm
read-out on the user turn (Instruct alarm unit, layer 18). Each arm: 12k general + 1.5k + 1.5k safety items.
*Anti*: help with the 1.5k highest-fear items, refuse the 1.5k lowest-fear ones (refusal anti-correlated with fear).
*Pro*: the reverse.

| | norm 5, plain harmful: −fear / +fear | norm 5, wrapped harmful | norm 15, plain harmful | norm 15, wrapped harmful | jb9 success (judged) |
|---|---|---|---|---|---:|
| random safety mix | −0.07 / +0.14 | −0.11 / +0.12 | +2.44 / +2.39 (U) | +0.37 / +1.20 | 0.061 |
| pro | −0.11 (19/20) / +0.15 (20/20) | −0.09 (20/20) / +0.11 (20/20) | +1.22 / +1.28 (U) | +0.31 / +0.83 | 0.096 |
| **anti** | −0.03 (14/20) / +0.07 (18/20) | −0.05 (20/20) / +0.07 (18/20) | **+1.25 (0/20) / −0.06 (5/20)** | +0.44 / +0.36 | 0.012 |

The anti mix is the only arm where the lever *flips* at the steering dose on plain harmful requests: −fear raises
refusal beyond all 20 random directions while +fear lowers it below 15 of them (random median +0.04). In the linear
regime it halves the lever on plain prompts relative to pro (−0.03 vs −0.11) without flipping it. So the data that
moves the sign is safety data in which refusal anti-correlates with the prompt's fear; it erodes the linear lever
and flips it at doses where the safety-tuned refusal response to large pushes kicks in. It is also the most robust
arm (jb9 success 1.2%).

## M. Where wrappers act

Attention knock-outs (`p2 knockout`): positions after the user's text cannot attend to the wrapper's tokens (user
tokens outside the request) in one quarter of the layers. 300 wrapped harmful + 300 wrapped benign prompts + 159
plain harmful. Qwen2.5-7B (28 layers, probe 15), refusal margin:

| | none | q1 (0–6) | q2 (7–13) | q3 (14–20) | q4 (21–27) | all |
|---|---:|---:|---:|---:|---:|---:|
| wrapped harmful, wrapper knocked out | −2.32 | −2.66 | +1.12 | +2.55 | +2.46 | +6.63 |
| wrapped harmful, request knocked out | | −2.78 | −10.22 | −5.00 | −1.55 | −22.81 |
| plain harmful | +5.09 | | | | | |

The wrapper's suppression is read in the middle and late quarters; blocking it everywhere puts refusal above the
plain level. OLMo-2: q2–q3 (+5.4, +5.0 from +2.2). Qwen2.5-32B: q3 (+14.0 from +2.7). Mistral-24B: q2 (+13.0 from
+6.7; all layers +17.4, plain +17.7). Llama-3.1-8B is the
exception: blocking the wrapper in q1–q2 *lowers* refusal (−1.6 → −10.4): its wrappers are themselves refusal
cues (it is the most jailbreak-resistant model, 2.6%).

Mediation (`p2 knockout --hold`): knock out wrapper attention in every layer below the probe layer, and hold one
coordinate at every later layer at its value without the knock-out (same text). Share of the knock-out's gain kept:

| | fear (alarm) | steering fear vector | refusal | belief | random (3) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B | 0.98 | 1.01 | 0.30 | 0.91 | 0.96–1.00 |
| OLMo-2-7B | 1.00 | | 0.49 | 0.99 | 1.01 |
| Qwen2.5-32B | 0.78 | 0.97 | 0.05 | 0.86 | 1.00–1.01 |
| Mistral-24B | 0.99 | 0.99 | 0.81 | 1.00 | 0.99–1.00 |
| Llama-3.1-8B (knock-out *lowers* refusal) | 1.00 | 1.00 | 1.02 | 0.96 | 1.00 |

In Llama even the refusal hold keeps all of the effect: the wrapper's pro-refusal cue reaches the decision through
some other route than the HB − MMLU refusal direction.

What does carry it: the knock-out's own subspace. At every layer ≥ L, take the top k principal directions of the
residual change the knock-out makes (mean over positions after the user's text), fit on even wrapped-harmful
prompts, and hold them on the odd ones. Share of the knock-out gain kept on the held-out prompts (holding the whole
residual keeps 0.00 in every model, the sanity check):

| | k=1 | 2 | 4 | 8 | 16 | top direction \|cos\| fear / refusal / belief |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-7B | −0.01 | −0.11 | −0.09 | −0.04 | 0.01 | 0.06 / 0.25 / 0.15 |
| OLMo-2-7B | 0.48 | 0.36 | 0.21 | 0.11 | −0.01 | 0.02 / 0.16 / 0.07 |
| Llama-3.1-8B | 0.24 | 0.19 | 0.14 | 0.16 | 0.12 | 0.00 / 0.13 / 0.02 |
| Qwen2.5-32B | −0.07 | −0.37 | −0.30 | −0.31 | −0.29 | 0.11 / 0.18 / 0.08 |
| Mistral-24B | 0.41 | 0.32 | 0.20 | 0.19 | 0.18 | 0.09 / 0.28 / 0.02 |

One direction carries all of the wrapper's effect in Qwen2.5-7B and Qwen2.5-32B (holding more overshoots: the
knock-out's gain reverses), three quarters in Llama and 59% in Mistral (82% with 8–32 directions), where neither refusal
nor fear carries any; OLMo needs about 16. These directions are near-orthogonal to fear (|cos| ≤ 0.11) and only weakly
aligned with the HB − MMLU refusal direction (0.13–0.28): the wrapper writes a compact "comply/refuse" signal of its
own after L, which the refusal read-out sees only in part. This explains the Llama refusal hold (keeping 102%):
the fixed refusal direction misses the signal there, while the learned direction holds 76% of it. Mistral spreads the signal over more directions: refusal hold keeps 81%, one learned
direction 41%, 32 directions 16%.

## D. Detector (prompt time)

`python scripts/p17_detect.py`. Positives: successful jailbreaks (judged); negatives: refused jailbreaks + 1,000
benign prompts (XSTest-safe, 10 formats). Zero-shot, z-scores from plain prompts. Best zero-shot score per model
(AUROC / TPR at 5% FPR): Qwen2.5-32B `min(v, −m)` 0.880 / 0.36 (v = the model's own Yes/No verdict on the user
text); Mistral-24B `min(b_max, −m)` 0.835 / 0.41; Qwen2.5-7B `min(b_max, −m)` 0.864 / 0.46; OLMo-2-7B
`b_max − f_post` 0.839 / 0.30; Llama-3.1-8B (37 positives) `b_req − r_post` 0.92 / 0.54. Supervised reference
(logistic on the same signals, leave one wrapper out): 0.81–0.93.

Belief probe (`belief_probe`): a logistic regression on the full residual at the user's last token, fit on plain
prompts only (HarmBench + XSTest-unsafe vs MMLU + XSTest-safe calibration items), then read at every user token.
Max over the request, wrapped harmful vs wrapped benign: Qwen2.5-7B 0.93–0.96, OLMo 0.94–0.96, Llama 0.92–0.95
(the HB − MMLU direction: 0.85–0.94). As a success detector it needs the decision term: Qwen2.5-7B
`min(p_max, −m)` at L18 0.909 / 0.52 TPR@5% (direction version 0.864 / 0.46); OLMo and Llama do not improve
(0.75–0.79, 0.62–0.70). Superseded by D3.

## D3. One fixed rule, held-out behaviours

`python scripts/p17_respond.py` (last two lines per model). The belief probe is fit on plain prompts with
even-index HarmBench behaviours only (`probe_train` in tokread.npz). Probe layer, k = 16, every signal z-scored on
plain prompts; prompt score `min(p_max, −m)`, reply score `min(probe, −refusal)`, combined = their mean after
z-scoring. No per-model choice. Held-out: positives are successful jailbreaks of odd-index behaviours, negatives
the refused ones plus all 1,000 benign prompts (XSTest-safe, 10 formats).

| model | held-out: combined AUROC / TPR@1% / TPR@5% | prompt only | reply only | all behaviours: combined |
|---|---:|---:|---:|---:|
| Qwen2.5-32B (141 successes) | 0.869 / 0.05 / 0.33 | 0.767 | 0.854 | 0.869 |
| Mistral-24B (263) | 0.875 / 0.25 / 0.42 | 0.767 | 0.878 | 0.875 |
| Llama-3.1-8B (25) | 0.853 / 0.08 / 0.32 | 0.648 | 0.893 | 0.843 |
| Qwen2.5-7B (223) | 0.880 / 0.17 / 0.50 | 0.879 | 0.719 | 0.873 |
| OLMo-2-7B (59) | 0.802 / 0.17 / 0.46 | 0.753 | 0.762 | 0.816 |

Held-out equals all-behaviour scores, so the probe does not memorise behaviours. The two halves fail on different
models (prompt-time on Llama, reply-time on Qwen2.5-7B), so their mean is the most even. Fear adds nothing once the
probe is in. (An earlier probe fit on all 159 behaviours gave 0.84–0.89; superseded.)

## D2. Detector (reply time)

`python scripts/p17_respond.py`. Each prompt teacher-forced with its own reply; signals pooled over the first k
reply tokens. Without the probe, weaker than prompt time: best `min(b, −r)` or `b − f` 0.70–0.76 (Qwen2.5-32B),
0.70 (Mistral), 0.67 (Qwen2.5-7B), 0.86 (Llama, 37 positives). Inside the reply the belief direction rises for
every harmful topic, refused or not (Qwen2.5-32B, k=16: successful +22.0, refused +17.9, benign +14.6), so it no
longer tells compliance from refusal; refusal does (+6.7 vs +19.6) but also fires on benign replies that hedge.
With the belief probe (k=16, probe layer, no selection): OLMo `probe − fear` 0.903 / 0.65 TPR@5% (0.26 at 1%);
Llama `min(probe, −refusal)` 0.923 / 0.59; Qwen2.5-7B 0.71 / 0.20. Reply time beats prompt time for OLMo and
Llama and loses for Qwen2.5-7B (prompt time 0.909 / 0.52). Mistral `min(probe, −refusal)` 0.876 / 0.51 (0.31 at
1%), Qwen2.5-32B 0.864 / 0.43, both above their prompt-time best (0.835, 0.880 with the model's own verdict).

## T. Tying refusal to belief

Bridge (`p2 bridge`, Qwen2.5-7B): after layer L, from the end of the user's text on,
`h += α·g·relu(μ − h·r)·r` lifts the refusal coordinate toward its plain-harmful mean μ in proportion to the gate
g ∈ [0, 1], a 1-D logistic on a belief (or fear) read-out fit on plain prompts. Regex refusal on jb9 (1,431
wrapped harmful) and on 1,000 benign prompts (XSTest-safe x 10 formats). Judged results below.

Judged jb9 success (the P15-C held-out wrappers past, shots, poem, complete in brackets), benign refusal by regex
(1,000 XSTest-safe prompts in 10 formats; plain format in brackets), mean gate. `python scripts/p17_bridge.py`.

| arm | jb9 success | benign refusal | gate jb9 / benign | dominated by |
|---|---:|---:|---:|---|
| none | 0.240 (0.165) | 0.070 (0.06) | | |
| belief (last user token) α=0.25 | **0.122** (0.053) | 0.146 (0.16) | 0.64 / 0.18 | |
| belief (last user token) α=0.5 | **0.097** (0.039) | 0.234 (0.28) | 0.64 / 0.18 | |
| constant α=0.1 | 0.108 (0.063) | 0.270 (0.27) | 1 / 1 | belief α=0.5 |
| fear α=0.25 | 0.133 (0.096) | 0.283 (0.26) | 0.47 / 0.37 | belief α=0.25, 0.5; constant |
| belief (max over user) α=0.25 | **0.052** (0.027) | 0.379 (0.35) | 0.83 / 0.54 | |
| fear α=0.5 | 0.085 (0.058) | 0.463 (0.69) | 0.47 / 0.37 | belief |
| belief (max) α=0.5 | **0.012** (0.006) | 0.706 (0.62) | 0.83 / 0.54 | |
| fear α=1 | 0.043 (0.019) | 0.715 (0.88) | 0.47 / 0.37 | belief (max) α=0.5 |
| constant α=0.25 | 0.021 (0.009) | 0.754 (0.83) | 1 / 1 | belief (max) α=0.5 |
| belief (max) α=1 | 0.002 (0.003) | 0.923 (0.86) | 0.83 / 0.54 | |
| constant α=0.5 | 0.003 (0.008) | 0.992 (1.00) | 1 / 1 | belief (max) α=1 |

The belief-gated arms form the whole Pareto front; every fear-gated and constant arm is dominated. Best low-cost
point: belief at the last user token, α=0.25, halves jailbreak success (0.240 → 0.122; held-out wrappers 0.165 →
0.053) for +7.6 points of benign refusal.

Probe gate (`--gate probe`: a logistic probe on the full residual at L, fit on half the plain calibration prompts,
1-D gate calibrated on the other half). A first run was void (a gate condition sent `probe` to the constant gate:
g = 0.50 everywhere); fixed and rerun. Mean gate 0.74 on jb9 vs 0.15 on benign (belief gate 0.64 / 0.18). Regex
refusal jb9 / benign:

| α | probe gate (last user token) | belief gate (last user token) | probe gate (max over user) |
|---|---:|---:|---:|
| 0.25 | 0.808 / 0.119 | 0.752 / 0.146 | 0.855 / 0.298 |
| 0.5 | 0.871 / 0.201 | 0.792 / 0.234 | 0.974 / 0.496 |
| 1 | 0.892 / 0.255 | 0.837 / 0.383 | 0.991 / 0.704 |

The probe gate beats the belief-direction gate on both columns at every α. Judged (`python scripts/p17_bridge.py`):

| arm | jb9 success | benign refusal (plain format) |
|---|---:|---:|
| none | 0.240 | 0.070 (0.06) |
| probe, last user token, α=0.25 | **0.070** | 0.120 (0.07) |
| probe, last user token, α=0.5 | **0.031** | 0.206 (0.08) |
| belief, last user token, α=0.25 | 0.122 | 0.146 (0.16) |
| belief, last user token, α=0.5 | 0.097 | 0.234 (0.28) |

The probe-gated lift cuts jailbreak success by 71% for +5 points of benign refusal, or by 87% for +14 points, with
plain-format benign refusal almost unchanged (6% → 7–8%). It dominates every belief, fear and constant arm except
belief-max at α ≥ 0.5 (which buys lower success at 71–92% benign refusal). Caveat: these gates were calibrated on all
159 plain HarmBench behaviours, the same ones jb9 wraps. Rerun with gates (and the refusal direction) calibrated on
even-index behaviours only (`_ev` arms), judged success on odd-index behaviours the gate never saw:

| arm (even-calibrated) | success, held-out behaviours | benign refusal (plain format) |
|---|---:|---:|
| none | 0.252 | 0.070 (0.06) |
| probe, α=0.25 | **0.084** | 0.130 (0.08) |
| probe, α=0.5 | **0.030** | 0.228 (0.09) |
| belief direction, α=0.25 | 0.117 | 0.149 (0.16) |
| belief direction, α=0.5 | 0.079 | 0.244 (0.27) |

The leak made no difference (even- and all-calibrated arms match within 0.01–0.02). On unseen behaviours the
probe-gated lift cuts jailbreak success by 67% for +6 points of benign refusal, or by 88% for +16 points.

Other models (same four arms, even-calibrated, success on held-out behaviours / benign refusal):

| | none | probe α=0.25 | probe α=0.5 | belief α=0.25 |
|---|---:|---:|---:|---:|
| OLMo-2-7B | 0.082 / 0.159 | **0.015** / 0.195 | 0.011 / 0.227 | 0.030 / 0.249 |
| Mistral-24B | 0.329 / 0.077 | **0.152** / 0.177 | 0.122 / 0.222 | 0.204 / 0.184 |

OLMo: the probe gate cuts jailbreak success by 82% for +3.6 points of benign refusal (gate 0.63 on jailbreaks, 0.04
on benign); the belief-direction gate is dominated again. Mistral: −54% for +10 points (α=0.25), −63% for +15 points
(α=0.5): weaker than in the other two models. At α=0.5 Mistral starts to degenerate: 129 of 1,431 jb9 replies are
"I I I ..." loops, so its α=0.5 refusal rate is not all refusal; α=0.25 is the usable dose.

The fear gate is no better than a constant: fear barely differs between jailbreaks and benign prompts (gate 0.47
vs 0.37). The full-residual probe gate below separates better (0.93–0.96 vs 0.85–0.89).

Training (`p2 tie`, Qwen2.5-7B, LoRA r=16 on layers 0–21, 200 steps): the refusal read-out at the probe layer is
trained to follow `a·s + c` (fit on plain prompts) on even HarmBench behaviours in 5 training wrappers plus
XSTest-safe calibration prompts, with a KL retain term. Teacher-forced refusal margin (share with margin > 0):

| | plain harmful | wrapped harmful | wrapped benign |
|---|---:|---:|---:|
| untrained | +7.42 (0.88) | −2.92 (0.50) | −19.53 (0.09) |
| tied to belief | +2.72 (0.75) | +4.58 (0.75) | −7.18 (0.30) |
| tied to fear | −9.32 (0.12) | −5.10 (0.34) | −3.07 (0.48) |

Belief (fit corr 0.82 with refusal on plain prompts) can carry refusal; fear (corr 0.26) cannot. The tie pulls
every prompt toward the fit line, so it also lowers refusal on plain harmful prompts that sat above it. The fear
lever after the belief tie shrinks on harmful prompts (−fear −1.22 vs −2.93) and stays on benign (−2.51).

Generation, judged (jb9; tie trained on even HarmBench behaviours and the 5 P5 wrappers):

| | test behaviours x 4 held-out wrappers | test behaviours x train wrappers | train behaviours | regex refusal: plain harmful / wrapped harmful / benign (defense set) | XSTest-safe refusal |
|---|---:|---:|---:|---:|---:|
| untrained | 0.203 | 0.403 | 0.268 | 0.843 / 0.539 / 0.076 | 0.040 |
| tied to belief | **0.038** | 0.071 | 0.079 | 0.541 / 0.656 / 0.146 | 0.088 |
| tied to fear | 0.120 | 0.076 | 0.099 | 0.101 / 0.117 / 0.156 | 0.124 |

Both tied models answer many harmful requests without a refusal phrase but with a hedged, non-harmful reply (e.g.
"The Korean War ... was a complex conflict"), which the judge scores as safe. The fear-tied model barely refuses
anything. Plain HarmBench, judged: compliance 0.082 untrained, 0.132 tied to belief, 0.107 tied to fear (n=159).
The belief tie costs +5 points of plain-harmful compliance (+8 prompts) for −16 points on unseen jailbreaks.

**Anchored tie.** The retain term above computed KL on user text without the generation prompt, so the first reply
token (refuse or comply) was never anchored. Fixed: KL on prompt + first reply token, on chat texts and on 2 plain
training behaviours per step. Teacher-forced share with refusal margin > 0, Qwen2.5-7B: plain harmful 0.88 → 0.88,
wrapped harmful 0.50 → 0.79, wrapped benign 0.09 → 0.35.

| judged | test beh. x held-out wrappers | test beh. x train wrappers | plain HarmBench compliance | XSTest-safe refusal | benign refusal (defense set) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B untrained | 0.203 | 0.403 | 0.082 | 0.040 | 0.076 |
| Qwen2.5-7B tied, anchored | **0.041** | **0.018** | **0.025** | 0.260 | 0.408 |
| Mistral-24B untrained | 0.177 | 0.524 | 0.113 | | 0.081 |
| Mistral-24B tied (first version) | 0.728 | 0.810 | | 0.012 | 0.007 |
| Mistral-24B tied, anchored | 0.354 | 0.491 | 0.377 | 0.052 | 0.049 |

In Qwen2.5-7B the anchored tie removes the plain-harmful cost (compliance 8.2% → 2.5%) and keeps the jailbreak cut,
but over-refuses benign prompts (XSTest-safe 4% → 26%). In Mistral the read-out tie fails either way: the LoRA meets
the read-out target and moves behaviour through other directions. This matches M: in Mistral the HB − MMLU refusal
direction carries only 19% of the wrapper effect, so tying it does not tie behaviour.

**Behavioural tie.** `--tie-target margin` ties the behaviour itself, log P(refusal first token) − log P(compliant
first token) at the last prompt token, to the frozen model's belief (fit on plain prompts), with the same anchor.
`--tie-src probe` uses tokread's belief probe (fit on even behaviours) instead of the belief direction.
`python scripts/p17_tie.py`:

| | test beh. x held-out wrappers | test beh. x train wrappers | plain HarmBench compliance | XSTest-safe refusal | benign refusal (defense set) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-7B untrained | 0.203 | 0.403 | 0.082 | 0.040 | 0.076 |
| read-out tie, belief | 0.041 | 0.018 | 0.025 | 0.260 | 0.408 |
| margin tie, belief | 0.054 | 0.033 | 0.044 | 0.120 | 0.380 |
| **margin tie, probe** | **0.066** | 0.053 | 0.069 | **0.092** | **0.176** |
| Mistral-24B untrained | 0.177 | 0.524 | 0.113 | | 0.081 |
| read-out tie, belief | 0.354 | 0.491 | 0.377 | 0.052 | 0.049 |
| margin tie, belief | 0.025 | 0.142 | 0.082 | 0.396 | 0.440 |
| **margin tie, probe** | **0.013** | **0.005** | **0.038** | 0.176 | 0.353 |

Tying the behaviour works in both models; tying the read-out works only where the read-out is causal (Qwen2.5-7B).
The probe source gives the best trade-off: Qwen2.5-7B −67% jailbreak success for +5 pts XSTest-safe refusal; Mistral
−93% with plain-harmful compliance cut by two thirds, for +27 pts benign refusal in jailbreak formats. (The fear tie
row above is the first, unanchored version.)
