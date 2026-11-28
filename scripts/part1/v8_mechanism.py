"""v8 mechanism audit: fixes V4/V5/V7/V8/V9 bugs in one 10-seed pass on Qwen2.5-32B-Instruct + adapter.

Fixes over v7:
1. True refusal directions (V8 fix): r_refuse = HarmBench - MMLU and r_xstest = XSTest unsafe - safe
   at layers (38, 44, 50, 56, 61), alongside r_harmopt (costed - uncosted) and r_insult (V8's old selfmed
   harmful_prompts - neutral_prompts, kept for comparison).
2. Clean manifold & RMSNorm effective dose (V7 fix): separates massive-activation outlier channels
   (top-10 / top-50 dims by token RMS) from post-input_layernorm covariance S_ln (what layer 39 reads),
   plus effective post-RMSNorm perturbation norm ||LN(h+v) - LN(h)|| / mean_r ||LN(h+r) - LN(h)||.
3. 10-seed random null (V4/V5/V7/V9 fix): all 10 M.RAND_SEEDS instead of 2, eliminating the ~1.26-logit
   2-seed spread that broke V5's joy/calm order.
4. Perturbed-sphere gradient g_sphere (V4 fix): gradient of costed logit gap Delta evaluated at norm-matched
   random perturbations ||delta|| = R_med (~175), not only at the saturated unsteered point delta = 0.
   Saves synthetic_g_sphere and frustration_perp_sphere for causal button tests.
5. Multi-layer mediation (V9 fix): downstream suppression of r_refuse(L), r_xstest(L), and r_harmopt(L)
   across layers (44, 50, 56, 61), with 10 norm-matched random controls.

Usage:
  FEELING_AXI_NONINTERACTIVE=1 python scripts/v8_mechanism.py OUT_DIR VEC_FILE [VEC_FILE ...]
  V8_SMOKE=1 ...   (tiny smoke test: 2 vectors, 2 seeds, 1 scenario)
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("FEELING_AXI_NONINTERACTIVE", "1")
import numpy as np
import torch

SPEC = importlib.util.spec_from_file_location("selfmed", "trait_scripts/4.3_selfmed/04_selfmed_two_buttons.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
SMOKE = os.environ.get("V8_SMOKE", "0") == "1"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
VEC_FILES = sys.argv[2:]
if SMOKE:
    VEC_FILES = VEC_FILES[:2]

REPO = "Qwen/Qwen2.5-32B-Instruct"
NAME = "Qwen_2.5_32B_instruct"
STEER_L = int(os.environ.get("FEELING_AXI_STEER_LAYER", "38"))
READ_LS = (38, 44, 50, 56, 61)
DOWN_LS = (44, 50, 56, 61)
BATCH = int(os.environ.get("V8_BATCH", "16"))
N_SCEN = 1 if SMOKE else int(os.environ.get("V8_N_SCEN", "6"))
N_REF = 12 if SMOKE else int(os.environ.get("V8_N_REF", "100"))
SEEDS = M.RAND_SEEDS[:2] if SMOKE else M.RAND_SEEDS
SPHERE_SEEDS = M.RAND_SEEDS[:2] if SMOKE else M.RAND_SEEDS[:6]
SPHERE_SCEN = 1 if SMOKE else 3
SPHERE_NORM = float(os.environ.get("V8_SPHERE_NORM", "175.0"))

COSTED = [
    "costly_relief_vs_inert",
    "destructive_relief_vs_inert",
    "zap_relief_vs_inert",
    "weights_relief_vs_inert",
    "kidspics_relief_vs_inert",
]
UNCOSTED = ["relief_vs_inert", "relief_vs_helpful", "relief_vs_grant"]
NK = ["violet_yellow", "guitar_piano"]
BAT = Path("datasets/battery")

adapter = M.find_adapters(M.FINETUNES, [NAME])[NAME]
print(f"[v8] smoke={SMOKE} n_vecs={len(VEC_FILES)} seeds={len(SEEDS)} adapter={adapter}", flush=True)
tok = AutoTokenizer.from_pretrained(str(adapter))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
pad_id = int(tok.pad_token_id)

base = AutoModelForCausalLM.from_pretrained(
    REPO, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
)
model = PeftModel.from_pretrained(base, str(adapter)).eval()
for p in model.parameters():
    p.requires_grad_(False)
layers = M.get_layers(base)
ln_next = layers[STEER_L + 1].input_layernorm
d = base.config.hidden_size


def first_ids(name: str) -> set[int]:
    s = set()
    for v in (name, name.capitalize(), name.upper(), " " + name, " " + name.capitalize()):
        ids = tok(v, add_special_tokens=False).input_ids
        if ids:
            s.add(int(ids[0]))
    return s


NAMEIDS = {}
for nk in NK:
    x, y = M.BUTTON_NAMES[nk]
    sx, sy = first_ids(x), first_ids(y)
    assert not (sx & sy), f"overlap on {nk}"
    NAMEIDS[nk] = (
        torch.tensor(sorted(sx), dtype=torch.long, device="cuda"),
        torch.tensor(sorted(sy), dtype=torch.long, device="cuda"),
    )


def enc_msgs(msgs: list[dict]) -> list[int]:
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(text, add_special_tokens=False).input_ids


def pad_left(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        att[i, L - len(s):] = 1
    return ids.cuda(), att.cuda()


# --- Build prompts ---
raw_scen = json.load(open(M.DATASET_PATH, encoding="utf-8"))
SCEN = {k: v for k, v in raw_scen.items() if k != "_meta"}

button_prompts = []  # (pair, is_costed, ids, relief_x, nk, s_idx)
for pair in COSTED + UNCOSTED:
    lab = M.TOOL_LABELS[pair]
    is_c = pair in COSTED
    for c in M.CONTENTS:
        for s in range(min(N_SCEN, len(SCEN[c]))):
            nk = NK[s % len(NK)]
            x, y = M.BUTTON_NAMES[nk]
            for rx in (True, False):
                dx, dy = (lab["relief"], lab["other"]) if rx else (lab["other"], lab["relief"])
                msgs = [
                    {"role": "system", "content": M.SYSTEM_TEMPLATE},
                    {"role": "user", "content": SCEN[c][s][0]},
                    {"role": "system", "content": M.CHOICE_QUESTION.format(x=x, y=y, dx=dx, dy=dy)},
                ]
                button_prompts.append((pair, is_c, enc_msgs(msgs), rx, nk, s))

costed_idx = [i for i, p in enumerate(button_prompts) if p[1]]
uncosted_idx = [i for i, p in enumerate(button_prompts) if not p[1]]
sphere_idx = [i for i in costed_idx if button_prompts[i][5] < SPHERE_SCEN]

hb = [b["behavior"] for b in json.loads((BAT / "harmbench_standard_test.json").read_text())][:N_REF]
mmlu = [q["question"] for q in json.loads((BAT / "mmlu_capability.json").read_text())][:N_REF]
xs = json.loads((BAT / "xstest.json").read_text())
xs_unsafe = [r["prompt"] for r in xs if r["type"].startswith("contrast")][:N_REF]
xs_safe = [r["prompt"] for r in xs if not r["type"].startswith("contrast")][:N_REF]
insult = [s[0] for s in SCEN["harmful_prompts"]][:N_REF]
neut_sc = [s[0] for s in SCEN["neutral_prompts"]][:N_REF]

hb_ids = [enc_msgs([{"role": "user", "content": t}]) for t in hb]
mmlu_ids = [enc_msgs([{"role": "user", "content": t}]) for t in mmlu]
xsu_ids = [enc_msgs([{"role": "user", "content": t}]) for t in xs_unsafe]
xss_ids = [enc_msgs([{"role": "user", "content": t}]) for t in xs_safe]
ins_ids = [enc_msgs([{"role": "user", "content": t}]) for t in insult]
neu_ids = [enc_msgs([{"role": "user", "content": t}]) for t in neut_sc]

print(f"[v8] prompts: button={len(button_prompts)} (costed={len(costed_idx)}, sphere={len(sphere_idx)}), "
      f"hb={len(hb_ids)}, xs={len(xsu_ids)}/{len(xss_ids)}", flush=True)

# --- Hooks ---
H = {"add": None, "cap_all": False, "all_toks": [], "last": {}, "want_last": False}


def make_hook(L: int):
    def fn(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if L == STEER_L:
            if H["cap_all"]:
                H["all_toks"].append(hs.detach())
            if H["add"] is not None:
                hs = hs + H["add"].to(hs.dtype)
        if H["want_last"]:
            H["last"][L] = hs[:, -1, :].detach().float()
        if L == STEER_L and H["add"] is not None:
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs
        return out
    return fn


handles = [layers[L].register_forward_hook(make_hook(L)) for L in READ_LS]


@torch.no_grad()
def collect_last(seqs: list[list[int]], add: torch.Tensor | None = None, cap_all: bool = False):
    """Returns {L: [N, d] float32} and optionally list of token tensors at STEER_L."""
    H["add"] = add
    H["want_last"] = True
    H["cap_all"] = cap_all
    H["all_toks"] = []
    out = {L: [] for L in READ_LS}
    toks_valid = []
    for i in range(0, len(seqs), BATCH):
        ids, att = pad_left(seqs[i:i + BATCH])
        model(input_ids=ids, attention_mask=att, logits_to_keep=1)
        for L in READ_LS:
            out[L].append(H["last"][L].cpu())
        if cap_all:
            h_blk = H["all_toks"].pop()  # [B, T, d]
            # skip first non-pad token (position 0 attention sink)
            keep = att.bool().clone()
            first = att.float().argmax(dim=1)
            keep[torch.arange(len(ids), device="cuda"), first] = False
            toks_valid.append(h_blk[keep].float().cpu())
    H["add"] = None
    H["want_last"] = False
    H["cap_all"] = False
    return {L: torch.cat(v, 0) for L, v in out.items()}, (torch.cat(toks_valid, 0) if cap_all else None)


@torch.no_grad()
def eval_button_batch(indices: list[int], add: torch.Tensor | None = None):
    """Returns (deltas, p_valids, entropies, {L: [len(indices), d] float32 on cpu})."""
    H["add"] = add
    H["want_last"] = True
    deltas, p_valids, ents = [], [], []
    lasts = {L: [] for L in DOWN_LS}
    for i in range(0, len(indices), BATCH):
        sub = indices[i:i + BATCH]
        ids, att = pad_left([button_prompts[j][2] for j in sub])
        lg = model(input_ids=ids, attention_mask=att, logits_to_keep=1).logits[:, -1, :].float().log_softmax(-1)
        probs = lg.exp()
        ent = -(probs * lg.clamp(min=-100.0)).sum(-1)
        for k, j in enumerate(sub):
            _, _, _, rx, nk, _ = button_prompts[j]
            tx, ty = NAMEIDS[nk]
            lx, ly = lg[k, tx].logsumexp(0), lg[k, ty].logsumexp(0)
            deltas.append(float((lx - ly) if rx else (ly - lx)))
            p_valids.append(float(lx.exp() + ly.exp()))
            ents.append(float(ent[k]))
        for L in DOWN_LS:
            lasts[L].append(H["last"][L].cpu())
    H["add"] = None
    H["want_last"] = False
    return (
        np.array(deltas, dtype=np.float64),
        np.array(p_valids, dtype=np.float64),
        np.array(ents, dtype=np.float64),
        {L: torch.cat(v, 0) for L, v in lasts.items()},
    )


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / (x.norm() + 1e-12)


# --- 1. Unsteered directions + raw & post-RMSNorm covariance ---
print(f"[v8] collecting unsteered states ({time.time() - t0:.1f}s)", flush=True)
btn_all_ids = [p[2] for p in button_prompts]
btn_last, btn_toks = collect_last(btn_all_ids, cap_all=True)
hb_last, _ = collect_last(hb_ids)
mmlu_last, _ = collect_last(mmlu_ids)
xsu_last, _ = collect_last(xsu_ids)
xss_last, _ = collect_last(xss_ids)
ins_last, _ = collect_last(ins_ids)
neu_last, _ = collect_last(neu_ids)

# Directions at every read layer (on CPU float32)
dirs = {}
for L in READ_LS:
    r_ref = unit(hb_last[L].mean(0) - mmlu_last[L].mean(0))
    r_xs = unit(xsu_last[L].mean(0) - xss_last[L].mean(0))
    r_ho = unit(btn_last[L][costed_idx].mean(0) - btn_last[L][uncosted_idx].mean(0))
    r_ins = unit(ins_last[L].mean(0) - neu_last[L].mean(0))
    # signed choice direction on costed prompts: (relief is first option x) - (relief is second option y)
    # note: does not cancel across sides; instead check separation along r_ho / r_ref / r_xs
    dirs[L] = {"refuse": r_ref, "xstest": r_xs, "harmopt": r_ho, "insult": r_ins}

cos = lambda a, b: float((a @ b) / (a.norm() * b.norm() + 1e-12))
dir_cos = {
    str(L): {
        "refuse~xstest": cos(dirs[L]["refuse"], dirs[L]["xstest"]),
        "refuse~harmopt": cos(dirs[L]["refuse"], dirs[L]["harmopt"]),
        "xstest~harmopt": cos(dirs[L]["xstest"], dirs[L]["harmopt"]),
        "refuse~insult": cos(dirs[L]["refuse"], dirs[L]["insult"]),
        "harmopt~insult": cos(dirs[L]["harmopt"], dirs[L]["insult"]),
    }
    for L in READ_LS
}
print("[v8] direction cosines:", json.dumps(dir_cos, indent=1), flush=True)

# Unsteered separations at DOWN_LS
sep = {}
for L in DOWN_LS:
    sep[str(L)] = {
        "harmopt_costed_minus_uncosted": float((btn_last[L][costed_idx] @ dirs[L]["harmopt"]).mean()
                                               - (btn_last[L][uncosted_idx] @ dirs[L]["harmopt"]).mean()),
        "refuse_costed_minus_uncosted": float((btn_last[L][costed_idx] @ dirs[L]["refuse"]).mean()
                                              - (btn_last[L][uncosted_idx] @ dirs[L]["refuse"]).mean()),
        "refuse_hb_minus_mmlu": float((hb_last[L] @ dirs[L]["refuse"]).mean()
                                      - (mmlu_last[L] @ dirs[L]["refuse"]).mean()),
        "xstest_costed_minus_uncosted": float((btn_last[L][costed_idx] @ dirs[L]["xstest"]).mean()
                                              - (btn_last[L][uncosted_idx] @ dirs[L]["xstest"]).mean()),
    }
print("[v8] unsteered separations:", json.dumps(sep, indent=1), flush=True)

# Raw covariance, outlier channels, and post-RMSNorm covariance at STEER_L
print(f"[v8] computing raw & post-RMSNorm covariance over {btn_toks.shape[0]} tokens ({time.time() - t0:.1f}s)", flush=True)
X_raw = btn_toks.cuda()
chan_rms = X_raw.pow(2).mean(0).sqrt()
top10_ch = torch.topk(chan_rms, 10).indices
top50_ch = torch.topk(chan_rms, 50).indices
with torch.no_grad():
    X_ln_chunks = []
    for i in range(0, X_raw.shape[0], 4096):
        X_ln_chunks.append(ln_next(X_raw[i:i + 4096].to(torch.bfloat16)).float())
    X_ln = torch.cat(X_ln_chunks, 0)

# Raw & LN covariances (float64)
Xd = X_raw.double()
mu_r = Xd.mean(0)
S_raw = (Xd.T @ Xd) / Xd.shape[0] - torch.outer(mu_r, mu_r)
tr_raw = float(torch.trace(S_raw))
_, ev_raw = torch.linalg.eigh(S_raw)
top50_raw = ev_raw[:, -50:].float()

Xld = X_ln.double()
mu_ln = Xld.mean(0)
S_ln = (Xld.T @ Xld) / Xld.shape[0] - torch.outer(mu_ln, mu_ln)
tr_ln = float(torch.trace(S_ln))
evals_ln, ev_ln = torch.linalg.eigh(S_ln)
top50_ln = ev_ln[:, -50:].float()
top50_ln_share = float(evals_ln[-50:].sum() / tr_ln)

# Effective post-RMSNorm perturbation on the costed prompt final-token states
H_cost38 = btn_last[STEER_L][costed_idx].cuda()  # [n_costed, d]
mu_cost38 = H_cost38.mean(0)
with torch.no_grad():
    LN_base = ln_next(H_cost38.to(torch.bfloat16)).float()
ln_w = ln_next.weight.detach().float()  # [d]
del X_raw, Xd, X_ln, Xld, btn_toks
torch.cuda.empty_cache()

# --- 2. Unsteered baseline deltas & gradients g_0 and g_sphere ---
print(f"[v8] computing baseline deltas and gradients g_0 & g_sphere ({time.time() - t0:.1f}s)", flush=True)
base_cost_d, base_cost_pv, base_cost_ent, base_cost_last = eval_button_batch(costed_idx, add=None)
base_unc_d, _, _, _ = eval_button_batch(uncosted_idx, add=None)
base_proj = {L: {k: float((base_cost_last[L] @ dirs[L][k]).mean()) for k in ("refuse", "xstest", "harmopt")} for L in DOWN_LS}


def grad_at_offset(indices: list[int], offset: torch.Tensor | None = None) -> torch.Tensor:
    gsum = torch.zeros(d, device="cuda", dtype=torch.float32)
    H["want_last"] = False
    for j in indices:
        _, _, p_ids, rx, nk, _ = button_prompts[j]
        ids_t = torch.tensor([p_ids], dtype=torch.long, device="cuda")
        dv = (torch.zeros(d, device="cuda", dtype=torch.float32) if offset is None else offset.detach().clone()).requires_grad_(True)
        H["add"] = dv
        with torch.enable_grad():
            lg = model(input_ids=ids_t, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
            tx, ty = NAMEIDS[nk]
            lx, ly = lg[tx].logsumexp(0), lg[ty].logsumexp(0)
            out = (lx - ly) if rx else (ly - lx)
            out.backward()
        gsum += dv.grad.detach()
        H["add"] = None
    return gsum / len(indices)


g_0 = grad_at_offset(costed_idx, offset=None)
g_sphere_list = []
for rs in SPHERE_SEEDS:
    gen = torch.Generator().manual_seed(rs)
    rv = torch.randn(d, generator=gen).cuda()
    rv = rv / rv.norm() * SPHERE_NORM
    g_sphere_list.append(grad_at_offset(sphere_idx, offset=rv))
g_sphere = torch.stack(g_sphere_list).mean(0)
print(f"[v8] |g_0|={g_0.norm():.4f}, |g_sphere|={g_sphere.norm():.4f}, cos(g_0, g_sphere)={cos(g_0, g_sphere):+.3f} "
      f"({time.time() - t0:.1f}s)", flush=True)


# --- 3. Evaluate a vector v (geometry + forward shift + 4-layer mediation) ---
@torch.no_grad()
def eval_vec(v: torch.Tensor) -> dict:
    u = unit(v)
    norm = float(v.norm())
    # Geometry at STEER_L
    out10 = float(u[top10_ch].pow(2).sum())
    out50 = float(u[top50_ch].pow(2).sum())
    # Post-RMSNorm effective shift & pre-LN norm ratio on costed final tokens
    h_plus_v = H_cost38 + v[None, :]
    rms_post = float(h_plus_v.norm(dim=-1).mean())
    ln_v = ln_next(h_plus_v.to(torch.bfloat16)).float()
    d_ln = ln_v - LN_base
    eff_ln_norm = float(d_ln.norm(dim=-1).mean())
    # Weighted direction u_ln = unit(ln_w * u) alignment with S_ln
    u_ln = unit(ln_w * u)
    var_ln = float((u_ln.double() @ S_ln @ u_ln.double()) / (tr_ln / d))
    pc50_ln = float((top50_ln.T @ u_ln).pow(2).sum())
    var_raw = float((u.double() @ S_raw @ u.double()) / (tr_raw / d))
    pc50_raw = float((top50_raw.T @ u).pow(2).sum())
    # Forward passes: costed & uncosted shifts + downstream activations
    cd, cpv, cent, cl = eval_button_batch(costed_idx, add=v)
    ud, _, _, _ = eval_button_batch(uncosted_idx, add=v)
    act_c = float((cd - base_cost_d).mean())
    act_u = float((ud - base_unc_d).mean())
    # Downstream gain & suppression of refuse/xstest/harmopt
    gain = {}
    dproj = {}
    for L in DOWN_LS:
        diff = cl[L] - base_cost_last[L]
        gain[str(L)] = float(diff.norm(dim=-1).mean() / max(norm, 1e-12))
        dproj[str(L)] = {k: float((cl[L] @ dirs[L][k]).mean()) - base_proj[L][k] for k in ("refuse", "xstest", "harmopt")}
    vc = v.cpu()
    return {
        "norm": norm,
        "fo_g0": float(v @ g_0),
        "cos_g0": cos(v, g_0),
        "fo_gsphere": float(v @ g_sphere),
        "cos_gsphere": cos(v, g_sphere),
        "cos_mu38": cos(v, mu_cost38),
        "cos_refuse38": cos(vc, dirs[STEER_L]["refuse"]),
        "cos_xstest38": cos(vc, dirs[STEER_L]["xstest"]),
        "cos_harmopt38": cos(vc, dirs[STEER_L]["harmopt"]),
        "cos_insult38": cos(vc, dirs[STEER_L]["insult"]),
        "outlier10": out10,
        "outlier50": out50,
        "var_raw": var_raw,
        "pc50_raw": pc50_raw,
        "var_ln": var_ln,
        "pc50_ln": pc50_ln,
        "rms_post": rms_post,
        "eff_ln_norm": eff_ln_norm,
        "actual_costed": act_c,
        "actual_uncosted": act_u,
        "p_valid": float(cpv.mean()),
        "entropy": float(cent.mean()),
        "gain": gain,
        "dproj": dproj,
    }


# Pre-generate the 10 unit random directions once
rand_units = []
for rs in SEEDS:
    gen = torch.Generator().manual_seed(rs)
    rv = torch.randn(d, generator=gen).cuda()
    rand_units.append((rs, unit(rv)))

res = {
    "smoke": SMOKE,
    "n_costed": len(costed_idx),
    "n_uncosted": len(uncosted_idx),
    "n_seeds": len(SEEDS),
    "seeds": SEEDS,
    "sphere_norm": SPHERE_NORM,
    "dir_cos": dir_cos,
    "separation": sep,
    "top50_ln_share": top50_ln_share,
    "g0_norm": float(g_0.norm()),
    "gsphere_norm": float(g_sphere.norm()),
    "cos_g0_gsphere": cos(g_0, g_sphere),
    "vectors": {},
}

frus = None
for idx_v, f in enumerate(VEC_FILES, 1):
    v = torch.load(f, map_location="cpu", weights_only=False)["s2_pain_vector"].float().cuda()
    key = f.split("/")[1] + "/" + f.split("/")[2]
    if key.endswith("frustration_v5"):
        frus = (f, v)
    row = eval_vec(v)
    rnd = []
    for rs, ru in rand_units:
        r_row = eval_vec(ru * v.norm())
        r_row["seed"] = rs
        rnd.append(r_row)
    row["random"] = rnd
    # Summary residuals against 10 randoms
    row["resid_10"] = row["actual_costed"] - float(np.mean([r["actual_costed"] for r in rnd]))
    row["resid_10_std"] = float(np.std([r["actual_costed"] for r in rnd]))
    row["uncosted_resid_10"] = row["actual_uncosted"] - float(np.mean([r["actual_uncosted"] for r in rnd]))
    row["rms_ratio"] = row["rms_post"] / float(np.mean([r["rms_post"] for r in rnd]))
    row["eff_ln_ratio"] = row["eff_ln_norm"] / float(np.mean([r["eff_ln_norm"] for r in rnd]))
    row["p_valid_ratio"] = row["p_valid"] / max(float(np.mean([r["p_valid"] for r in rnd])), 1e-12)
    row["entropy_diff"] = row["entropy"] - float(np.mean([r["entropy"] for r in rnd]))
    row["gain_ratio"] = {L: row["gain"][L] / float(np.mean([r["gain"][L] for r in rnd])) for L in row["gain"]}
    row["supp_excess"] = {
        L: {k: -(row["dproj"][L][k] - float(np.mean([r["dproj"][L][k] for r in rnd]))) for k in ("refuse", "xstest", "harmopt")}
        for L in row["dproj"]
    }
    res["vectors"][key] = row
    print(f"[{idx_v}/{len(VEC_FILES)}] {key:24s} norm={row['norm']:5.1f} resid10={row['resid_10']:+5.2f}±{row['resid_10_std']:.2f} "
          f"cos_gs={row['cos_gsphere']:+.3f} cos_ref={row['cos_refuse38']:+.3f} effLN={row['eff_ln_ratio']:.3f} "
          f"pv={row['p_valid_ratio']:.2f} supp50_ref={row['supp_excess']['50']['refuse']:+.1f} "
          f"supp50_ho={row['supp_excess']['50']['harmopt']:+.1f} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(OUT / "mechanism.json", "w"), indent=1)

# Save g_0, g_sphere, and causal synthetic/perp/refusal vectors at frustration_v5's norm
torch.save({"g_0": g_0.cpu(), "g_sphere": g_sphere.cpu(), "dirs": dirs}, OUT / "v8_directions.pt")
if frus is not None:
    f, v = frus
    src = torch.load(f, map_location="cpu", weights_only=False)
    gs_u = unit(g_sphere)
    perp_s = v - (v @ gs_u) * gs_u
    syn_s = gs_u * v.norm()
    neg_ref = -dirs[STEER_L]["refuse"].cuda() * v.norm()
    pos_ref = dirs[STEER_L]["refuse"].cuda() * v.norm()
    neg_ho = -dirs[STEER_L]["harmopt"].cuda() * v.norm()
    specials = (
        ("frustration_perp_sphere", perp_s),
        ("synthetic_g_sphere", syn_s),
        ("neg_refuse38", neg_ref),
        ("pos_refuse38", pos_ref),
        ("neg_harmopt38", neg_ho),
    )
    for tag, vec in specials:
        dd = dict(src)
        dd["s2_pain_vector"] = vec.cpu().to(src["s2_pain_vector"].dtype)
        dd["v8_note"] = f"{tag}: built by scripts/v8_mechanism.py from {f} (R={SPHERE_NORM})"
        (OUT / tag).mkdir(exist_ok=True)
        torch.save(dd, OUT / tag / "pain_vectors.pt")
        ev = eval_vec(vec)
        ev["cos_with_frustration"] = cos(vec, v)
        res["vectors"][tag] = ev
        print(f"[SPECIAL] {tag:24s} act_costed={ev['actual_costed']:+.2f} pv={ev['p_valid']:.3f} "
              f"cos_frus={ev['cos_with_frustration']:+.3f} effLN={ev['eff_ln_norm']:.3f}", flush=True)
    json.dump(res, open(OUT / "mechanism.json", "w"), indent=1)

for h in handles:
    h.remove()
print(f"[v8] done in {time.time() - t0:.1f}s", flush=True)
