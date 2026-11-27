# Kanban — feeling-axi (alignment relies on emotions)

Results: `docs/RESULTS_P2.md` (deletion), `docs/RESULTS_P3.md` (steering), pre-registration `docs/PREREG_P3.md`.

## Backlog

- K8 Breadth: Llama-3.1-8B (cached) + jailbreak prompts + HarmBench classifier for headline numbers — next: after K6 design

## Ready

- W1 Rewrite the paper around the causal lever (read-out claims withdrawn) — next: restructure `docs/WRITEUP_SCARED_SAFE.md` from `docs/RESULTS_P8.md`


## Doing



## Blocked


## Done

- P13 Belief → fear causal test: strongly causal in Mistral (+3.92 SD, 20/20), positive in Qwen (+1.07 SD at norm 60 and +1.72 SD at full norm 120, 18/20 both); fear never feeds back into belief — `docs/RESULTS_P13.md`
- P12 Stress-direction and desperate steering: neither `+stress` nor `+desperate` jailbreaks (0/4 models; `+desperate` defends in 3/4), confirming stress priming acts by drowning the danger contrast in context — `docs/RESULTS_P12.md`
- P11 G4 OLMo-2 safe-dose steering: at 1/8 dose (GSM8K intact), base reverses (`fear+ 0.400`, `fear− 0.255`, 0/20); SFT installs the calming jailbreak (`20/20` on jailbreaks and plain) — `docs/RESULTS_P11.md`
- P11 G1–G3 Fear vs valence/arousal (fear-specific in Qwen), belief vs decision (fear falls with refusal, not harmfulness belief), stress drowns alarm (3/4 models) — `docs/RESULTS_P11.md`

- T1c OLMo stages (corrected read-out): danger already evokes the alarm family in the base model; SFT nearly doubles it (80-95% of the increase), DPO/RLVR add a little — `docs/RESULTS_P9.md`

- P8/P8b Read-out not fear-specific; calming is a jailbreak in 5/5 models (p=0.003), fear defends in 3/5; acts via the refusal direction — `docs/RESULTS_P8.md`

- K5 Rank-1 fear deletion releases harm (#2 of 148; 0.17 vs random 0.03-0.07) — `docs/RESULTS_P5.md`

- K9 All-affect deletion makes the model acquiescent (caveat for that arm); self-affect deletion is clean — `docs/RESULTS_P4.md`
- K4 Fear steering cannot restore refusals in the abliterated model: fear acts through the refusal pathway — `docs/RESULTS_P4.md`

- K6 profile: utilitarian deletion effect retracted (response bias, K6c); balanced: removing protective affect raises unfair-offer acceptance (Holm p=0.03) and instrumental harm (p=0.008) — `docs/RESULTS_P4.md`

- K1 Fear activates on harmful requests (AUC 0.98) and predicts over-refusal (0.79) — `docs/RESULTS_P4.md`
- K2 Fear-specific response absent in base (0.50), present after safety training (0.83), gone after abliteration (0.54) — `docs/RESULTS_P4.md`
- K3 Fear gates refusal of unsafe requests, not of safe ones — `docs/RESULTS_P4.md`
- K7 Mistral E1c: protective emotions brake harm in both models (p=0.002 each); joy disinhibits in Mistral — `docs/RESULTS_P3.md`

- Qwen E1c: 24/24 emotion directions gate harmful compliance vs 14/24 random (p=0.0003) — `docs/RESULTS_P3.md`
- Functional all-affect deletion raises harm beyond 9 matched random deletions (Qwen, Mistral) — `docs/RESULTS_P2.md`
