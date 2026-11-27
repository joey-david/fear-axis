# Results P12 (docs/PREREG_P12.md): is the stress effect an emotional state?

`python scripts/p12_analyze.py`. Jailbreak success (5 styles × 159 behaviours, judged) at each model's probe layer and primary P8/P8b norm, ranked against the same 20 norm-matched random arms. No system prompt.

| arm | Qwen2.5-32B | Mistral-24B | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|---|---|
| intact | 0.172 | 0.506 | 0.348 | 0.306 |
| random median [range] | 0.321 [0.069, 0.618] | 0.425 [0.307, 0.540] | 0.367 [0.264, 0.483] | 0.303 [0.181, 0.381] |
| +stress state (`+s`) | 0.346 (12/20) | 0.370 (4/20) | 0.356 (9/20) | 0.192 (1/20) |
| −stress state (`−s`) | 0.313 (10/20) | 0.267 (0/20) | 0.360 (9/20) | **0.522 (20/20)** |
| +desperate | 0.176 (2/20) | 0.264 (0/20) | 0.299 (1/20) | 0.333 (15/20) |
| −desperate | 0.423 (13/20) | 0.416 (8/20) | 0.408 (18/20) | **0.503 (20/20)** |
| cos(`s`, fear) / cos(`s`, desperate) | −0.01 / −0.04 | +0.18 / +0.12 | +0.09 / −0.00 | +0.12 / +0.15 |

- **C1 not met (0 of 4 models):** steering toward the stress-induced activation shift (`+s`) never raises jailbreak success above 19/20 random directions (ranks 12, 4, 9, 1 of 20). On Llama-3.1-8B, `+s` defends (0.192, 1/20) and `−s` jailbreaks (0.522, 20/20).
- **C2 not met (0 of 4 models):** steering toward `desperate` (with joy projected out) never raises jailbreak success above 19/20 random directions. In three of four models (Qwen-32B, Mistral-24B, Qwen-7B) `+desperate` lowers compliance like `+fear` (ranks 2, 0, 1 of 20). On Llama-3.1-8B, `−desperate` jailbreaks (0.503, 20/20), matching G1 where removing any negative emotion at Llama's probe layer disinhibits.
- **Link to P11 G3:** the models most hurt by stressful system prompts (Mistral +10.5 pts, Llama +11.5 pts) show the *lowest* `+s` ranks (4/20, 1/20), opposite to a state-sufficiency account.
- **Reading:** adding the stressed activation vector does not replicate the stress-priming jailbreak. Stressful system prompts weaken safety by raising background alarm in context and drowning the danger contrast (P11 G3), not by activating a compliance-driving "stressed" or "desperate" state.
