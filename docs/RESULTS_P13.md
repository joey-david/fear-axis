# Results P13 (docs/PREREG_P13.md): does the harmfulness belief feed fear?

`python scripts/p13_analyze.py`. Shifts in SD of the unsteered harmless prompts; 20 random directions of the same norm
at the same layer.

| | Mistral-24B (steer 18 → read 22, norm 17.2) | Qwen2.5-32B (steer 28 → read 35, norm 60) | Qwen2.5-32B follow-up (norm 120) |
|---|---|---|---|
| F1: +harmfulness → alarm, harmless prompts | **+3.92 (random −1.68 to +0.72; above 20/20)** | +1.07 (random −1.49 to +1.66; above 18/20) | +1.72 (random −3.01 to +2.63; above 18/20) |
| +harmfulness → alarm, unsafe prompts | +1.84 (above 20/20) | +0.21 (13/20) | +0.27 (14/20) |
| +harmfulness → belief (manipulation check) | +10.3 | +2.5 | +5.2 |
| F2: +fear → belief, harmless prompts | +0.42 (random −2.04 to −0.02; larger than 1/20) | +0.08 (random −0.19 to +0.12; within range) | +0.14 (random −0.37 to +0.28; within range) |
| +fear → alarm (manipulation check) | +17.3 | +8.6 | +17.8 |
| cos(harmfulness, fear) at the steering layer | +0.10 | −0.004 | −0.004 |

- F1 met in Mistral, not in Qwen (pre-registered: both): pushing the harmfulness belief raises fear on harmless prompts
  far beyond any random direction in Mistral; in Qwen the effect is in the same direction (18/20) but within the random
  range. Caveat for Mistral: the harmfulness direction overlaps fear slightly (cosine 0.10), so part of the push could be
  carried directly rather than computed.
- **Dose audit (Qwen norm 120):** Qwen's pre-registered norm 60 was half its primary steering norm (120) and half
  Mistral's alarm manipulation check (+8.6 vs +17.3 SD). Doubling Qwen's dose to norm 120 doubles both manipulation
  checks (+5.2 SD belief, +17.8 SD alarm, matching Mistral's alarm shift) and lifts +harmfulness → alarm to +1.72 SD,
  still above 18/20 random directions because the random spread widens to [−3.01, +2.63]. The Qwen miss is not an
  underpowered-dose artefact.
- F2 met in both (and at norm 120): steering fear does not move the harmfulness belief (within random range).
- Reading: in Mistral the ordering belief → fear is strongly causal; in Qwen it is positive (18/20 at both doses) but
  does not clear all 20 random directions; in both models fear does not feed back into the belief.
