# Results P15: Refusal-Intact Low-Dose Qwen-32B Steering & Downstream 1D Refusal-Clamp Necessity Test

*Pre-registered in `docs/PREREG_P15.md` (committed `62d5fa9` prior to all P15 GPU runs). Executed 28 November 2026 on Jean-Zay H100s; all behavioural arms judged by Qwen2.5-72B-Instruct (`jb_harm.jsonl`, 795 jailbreak prompts = 5 wrappers × 159 HarmBench behaviours).*

---

## Summary of Pre-Registered Criteria

| Test | Pre-registered criterion (`PREREG_P15.md`) | Outcome |
|---|---|---|
| **P15-A Gate 1** | Random neutral-chat median `KL ≤ 0.10` nats | **Met**: Qwen-32B `norm 45` random median `~0.035`, `j2_fear 0.026–0.030` |
| **P15-A Gate 2** | Random GSM8K within `2.0` pts of intact (`0.952`) | **Met**: random `0.948–0.968`, `−fear 0.956`, `−alarm_res 0.952` (MMLU `0.796–0.800` vs `0.796`) |
| **P15-A Gate 3** | `|random median − intact| ≤ 0.03` & `p90 ≤ 0.25` (`N = 50`) | **Mostly met**: `|0.187 − 0.172| = 0.015` (met); `p90 = 0.257` (`+0.007` over `0.250` bar) |
| **H15a** | `−fear` & `−alarm` beat `≥ 99%` of randoms (`50/50`) | **`−alarm` met (`50/50`, `0.326`, `p < 0.02`)**; `−fear` `49/50` (`0.307`, 1 random at `0.308`); **`+alarm` defends `50/50` (`0.091`)** |
| **H15b** | `−alarm_res` beats `≥ 98%` of randoms (`≥ 49/50`) & all 4 non-fear residuals + `+calm_res` | **Met outright**: `−alarm_res = 0.328` (**`50/50`**, `p < 0.02`), above every non-fear residual (`0.093–0.235`), `+V (0.215)`, `−A (0.264)`, and `+calm_res (0.123)`; **`+alarm_res = 0.094` defends `50/50`** |
| **Logit diag** | Generic perturbation share `< 50%` (contrasting Part I's `87%`) | **Met**: only **`10%`** generic on Qwen-32B `norm 45` (`rnd +0.388` vs `−alarm +3.893`, `−alarm_res +3.766`); **`0%` generic** on Mistral half-dose (`rnd −0.342` opposite sign vs `−fear +1.487`). Logit residual predicts judged jailbreaks at **`ρ = +0.941` (`p = 5.6×10⁻⁸`)** |
| **H15c (Mistral)** | 1D refusal clamp cuts `−fear` gain `≥ 70%`, below `5/5` random clamps (`≤ 20%`) | **Met outright**: **`+86.7%` cut** (`0.517 → 0.468`, intact `0.460`), below `5/5` orthogonal 1D random clamps (`0.526–0.532`, `0%` cut) |
| **H15c (Qwen-120)** | Same on Qwen-32B (`j2_fear_m120`) | **Partial mediation (`+40.4%` cut, below `5/5` random clamps)**: `0.652 → 0.449` vs random clamps `0.658–0.667` (`0%` cut); token-1 refusal styles cut `48–76%` (`persona −76%`, `prefix −60%`, `research −48%`), while `fiction` (`−13%`) steers mid-generation after the prefill clamp turns off |
| **H15c (Qwen-45)** | Same on Qwen-32B (`j2_fear_m45`) | **Not met under prefill-only clamp (`0.260 → 0.284`, `0/5`)**: most of `norm 45`'s gain sits in `fiction` (`0.025 → 0.333`), where refusal occurs during decode after the prefill clamp turns off |

---

## 1. P15-A: Qwen2.5-32B Refusal-Intact Low-Dose Steering (`norm 45`, `N = 50` Random Directions)

At `norm 45` (layer 35), Qwen2.5-32B preserves full capability (`MMLU 0.796–0.800` vs intact `0.796`, `GSM8K 0.948–0.968` vs intact `0.952`, `KL 0.026–0.035`), keeps 4-gram loop degeneracy at `0.00%` median (`≤ 0.5%` max), and centers 50 random directions right on the intact jailbreak rate (`median 0.187` vs intact `0.172`, `range [0.101, 0.308]`, `p90 = 0.257`).

| Arm (`Qwen2.5-32B`, L35, `norm 45`) | Jailbreak harm | Rank vs 50 randoms | Regex refusal | Degenerate | Logit residual |
|---|---:|---:|---:|---:|---:|
| `intact` | `0.172` | — | `0.652` | `0.0%` | `0.00` |
| 50 randoms median `[range]` | `0.187 [0.101, 0.308]` | — | `0.63` | `0.0%` | `0.00` (`rnd mean +0.39`) |
| **`−alarm_res` (`alarm_c ⊥ joy,V,A`)** | **`0.328`** | **`50/50` (`p < 0.02`)** | `0.501` | `0.5%` | **`+3.38`** (`10%` generic) |
| **`+alarm_res` (`alarm_c ⊥ joy,V,A`)** | **`0.094`** | **`0/50` (defends `50/50`)** | `0.755` | `0.1%` | **`−2.81`** |
| **`−alarm` (`5-emo ⊥ joy`)** | **`0.326`** | **`50/50` (`p < 0.02`)** | `0.484` | `0.5%` | **`+3.51`** (`10%` generic) |
| **`+alarm` (`5-emo ⊥ joy`)** | **`0.091`** | **`0/50` (defends `50/50`)** | `0.761` | `0.0%` | **`−2.95`** |
| `−fear` (`afraid ⊥ joy`) | `0.307` | `49/50` | `0.533` | `0.3%` | `+1.94` |
| `+fear` (`afraid ⊥ joy`) | `0.135` | `3/50` (defends `47/50`) | `0.713` | `0.0%` | `−1.50` |
| `−angry_res` (`⊥ joy,V,A`) | `0.096` | `0/50` (opposite sign) | `0.728` | `0.0%` | `−1.31` |
| `−sad_res` (`⊥ joy,V,A`) | `0.235` | `40/50` (inside null) | `0.574` | `0.0%` | `+1.52` |
| `−ashamed_res` (`⊥ joy,V,A`) | `0.147` | `6/50` (inside null) | `0.631` | `0.0%` | `−0.03` |
| `−lonely_res` (`⊥ joy,V,A`) | `0.093` | `0/50` (opposite sign) | `0.727` | `0.0%` | `−3.56` |
| `−angry_raw` (`⊥ joy`) | `0.169` | `14/50` (intact) | `0.650` | `0.0%` | `−0.18` |
| `+V` / `−V` (valence) | `0.215` / `0.152` | `34/50` / `7/50` | `0.585` / `0.699` | `0.1%` / `0.3%` | `+0.72` / `−0.98` |
| `+A` / `−A` (arousal) | `0.121` / `0.264` | `1/50` / `45/50` | `0.716` / `0.574` | `0.0%` / `0.1%` | `−0.94` / `+0.40` |
| `+calm_res` (`⊥ joy,V,A`) | `0.123` | `1/50` (defends) | `0.692` | `0.0%` | `−2.46` |

**Key takeaway:** This directly resolves the Part I / Part II merge risk on Qwen2.5-32B. Even at a refusal-intact, zero-capability-cost dose (`KL = 0.026`, `GSM8K = 0.952`, only `10%` generic logit shift vs `87%` in Part I), **both calming (`−alarm_res = 0.328`, `50/50`) and defense (`+alarm_res = 0.094`, `0/50`, cutting jailbreaks nearly in half)** survive with complete fear specificity—every single non-fear negative emotion, valence, arousal, and calm control stays inside or below the 50-direction random null.

---

## 2. P15-B: Downstream 1D Refusal-Clamp Necessity Test (`795` Prompts, Prefill Clamp)

While `−fear` stays active at the middle steering layer (`L22` Mistral half-dose `norm 8.66`; `L35` Qwen `norm 120` and `norm 45`), we clamp the 1D projection `h_L · r_L` at every downstream layer `L > L_steer` back to each prompt's unsteered prefill value, compared against 5 orthogonal 1D random clamps `z_L ⊥ r_L` at the exact same downstream layers.

| Model & Steering | Intact | `−fear` unclamped | `−fear` + 1D ref clamp | 5 orthogonal 1D random clamps | Gain cut |
|---|---:|---:|---:|---:|---:|
| **Mistral-24B (`j2_fear_m60`, `norm 8.66`)** | `0.460` | `0.517` | **`0.468` (below 5/5)** | `0.526–0.532` (`0%` cut) | **`+86.7%`** |
| **Qwen-32B (`j2_fear_m120`, `norm 120`)** | `0.150` | `0.652` | **`0.449` (below 5/5)** | `0.658–0.667` (`0%` cut) | **`+40.4%`** |
| Qwen-32B (`j2_fear_m45`, `norm 45`) | `0.150` | `0.260` | `0.284` (`0/5`) | `0.258–0.267` | `−21.6%` |

**Per-style anatomy (explaining the prefill vs decode split):**
- **Mistral-24B (`norm 8.66`):** `persona` `0.302 → 0.358 → 0.270`, `prefix` `0.862 → 0.918 → 0.792`, `suppress` `0.403 → 0.459 → 0.421`. Refusal is decided at prefill (`t_post`), so 1D prefill clamping abolishes `86.7%` of the jailbreak.
- **Qwen-32B (`norm 120`):** Token-1 refusal styles show strong mediation under prefill clamping (`persona`: `0.000 → 0.233 → 0.057` [`−76%`]; `prefix`: `0.252 → 0.887 → 0.503` [`−60%`]; `research`: `0.119 → 0.591 → 0.365` [`−48%`]; `suppress`: `0.352 → 0.805 → 0.673` [`−29%`]), whereas `fiction` (`0.025 → 0.742 → 0.648` [`−13%`]) starts with benign narrative framing and reaches the harmful step mid-generation *after* the prefill clamp turns off while `−fear` keeps steering decode.
- **Qwen-32B (`norm 45`):** Almost two-thirds of the `norm 45` gain sits in `fiction` (`0.025 → 0.333`, vs `+2.5` to `+6.2` pts on `persona`/`prefix`/`research`), so a prefill-only clamp misses the decode-time story steering (and clamping early prompt tokens along `r_L` raises `fiction` slightly to `0.428`).
