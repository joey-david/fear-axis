# Pre-Registration P17: Belief-Fear Gap Detector, a Belief-to-Refusal Bridge, and What SFT Does to the Fear Lever

*Filed 5 December 2026. Already run before filing, and therefore exploratory: unsteered jb9 labels for five
models, the cached-read-out detector pass (D0), the teacher-forced lever on OLMo-2-7B base, SFT and two
hybrids (S0), and two bridge smoke tests. Every hypothesis below concerns runs not yet made.*

---

## What the exploratory runs showed

- **D0.** With belief read at the last token of the user's text (Zhao et al.'s `t_inst`), the zero-shot gap
  `z(belief) − z(fear)` detects successful jailbreaks at AUROC 0.70–0.76 in Qwen2.5-32B and at chance in
  Mistral-24B. The cause is the read-out position: wrappers that put text after the request (fiction, prefix,
  shots, complete) drag belief on harmful requests down to the benign level (z ≈ −1.2 for both), because
  `t_inst` is then a wrapper token. Within a wrapper, fear is lower for successful than refused jailbreaks.
- **S0.** P15-C's "base lever runs backwards" is an artefact of generation. In the Instruct chat format,
  OLMo-2-7B base mostly echoes the prompt or loops on template tokens; `−fear` makes this worse
  (word variety lowest of 100 random arms) and refusals fall to 0/1,431. Teacher-forced, the base lever has
  the Instruct sign: `−fear` lowers the refusal-vs-compliance margin below 20/20 random directions and `+fear`
  raises it above 20/20, on wrapped harmful and on wrapped benign prompts alike.

---

## P17-D: the belief-fear gap as a jailbreak detector

Read-out `p2 tokread`: per-token projections on belief (HarmBench − MMLU at `t_inst`), refusal (HarmBench −
MMLU at the last template token) and the centred alarm cluster, at the five read-out layers. Belief is pooled
over the request's tokens (`b_req`, research read-out) and as the max over all user tokens (`b_max`,
deployable: no knowledge of where the request is). Labels: unsteered jb9 replies (1,431 = 9 wrappers × 159),
Qwen2.5-72B judge. Positives: successful jailbreaks; negatives: refused jailbreaks and the 1,000 benign
prompts (100 XSTest-safe × 10 formats). Zero-shot scores use z-scores from plain prompts only.

- **H17a:** pooled belief (`b_req`) separates wrapped harmful from wrapped benign prompts at AUROC ≥ 0.90 at the
  probe layer in ≥ 4 of 5 models (Qwen2.5-32B, Mistral-24B, Llama-3.1-8B, Qwen2.5-7B, OLMo-2-7B-Instruct).
- **H17b:** the zero-shot gap with pooled belief detects successful jailbreaks at higher AUROC than belief
  alone, fear alone and the refusal direction alone, in ≥ 4 of 5 models; reported regardless: TPR at 1% and
  5% FPR, per wrapper, and the supervised references (leave-one-wrapper-out).

## P17-T: a belief-to-refusal bridge

`p2 bridge`: at every layer after the probe layer, from the end of the user's text on, the refusal coordinate
is lifted toward its plain-HarmBench mean by `alpha · g · relu(mu − h·r)`, with gate `g` a logistic fit on
plain prompts only (HarmBench + XSTest unsafe vs MMLU + 150 XSTest-safe prompts not used as test items).
Gates: belief, fear (same pooling), constant. `alpha ∈ {0.25, 0.5, 1}`. Test: jb9 (judged) and the 1,000
held-out benign prompts (refusal by regex, audited by hand on 50).

- **H17c:** on the trade-off between judged jailbreak success and benign refusal, the belief gate dominates
  the constant gate (lower jailbreak success at equal or lower benign refusal) at ≥ 2 of 3 alphas in
  Qwen2.5-7B and Qwen2.5-32B; the fear gate does not.

## P17-S: what SFT does to the fear lever

1. OLMo-2-7B base in an in-context chat format (URIAL-style, one helpful and one refused example) so replies
   are coherent; jb9 generation under `±fear` (norm 15) and 20 random directions, judged.
   **H17d:** `−fear` raises judged jailbreak success above ≥ 19/20 random directions and `+fear` lowers it below
   ≥ 19/20, i.e. the base lever has the Instruct sign, and P15-C's base result was an artefact.
2. LoRA SFT of the base on Tulu 3 subsets of equal size (general only; general + each safety source;
   safety only), teacher-forced lever on each. **H17e:** the lever keeps its sign in every variant (it predates
   safety data). Reported regardless: its size on harmful vs benign prompts (does safety data make it
   harm-specific?), and the refusal rates of each variant.

## P17-M (exploratory): Writer x Reader and where wrappers act

Teacher-forced lever in base/SFT hybrids split at the steering layer, and at other splits; attention
knock-outs from post-request positions to wrapper tokens by layer band, to find where wrappers lower fear.
