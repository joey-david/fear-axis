"""P18 (docs/PREREG_P18.md): the paper's weak results, redone with their design faults removed.

levermap: the teacher-forced refusal margin of p17 (no generation, so no floor and no judge noise) under
    each of the 88 centred emotion directions at both signs, the alarm arms, and 50 random directions at both
    signs, at one layer and norm. The alarm arm is residualized against valence and arousal axes built
    without the negative high-arousal emotions, where fear sits; the P14 axes were built from all 88 and so
    partly from fear itself.
tfclamp: the same margin under a steering arm, with the refusal coordinate of every later layer held at its
    unsteered value at every position of prompt and scored reply (paired batch, as P16-A), against random
    clamps.
tfdelete: rank-1 deletions of centred emotion and topic directions (P4 K5b deleted uncentred ones), and the
    P4 subspace deletions, scored by the same margin and by KL on neutral chat.
"""
from __future__ import annotations

import numpy as np

from .affect import EMOTIONS, TOPICS
from .p2 import ALARM, CALM, JOY, RANDOM_SEED, _dump, mdir, p2_spec
from .p17 import COMPLY, _margins, lever_prompts, refuse_openings

CONTROLS = ["sad", "angry", "ashamed", "lonely"]   # the P14/P15 negative-emotion controls


def _unit(v):
    return v / np.linalg.norm(v)


def _residual(x, basis):
    """x with the span of `basis` (a list of vectors) removed, renormalized."""
    Q = np.linalg.qr(np.stack(basis, 1))[0]
    return _unit(x - Q @ (Q.T @ x))


def fear_quadrant(e: str) -> bool:
    """Negative, high-arousal emotions (31 of the 88): fear, anger and their neighbours."""
    return EMOTIONS[e].valence < 0 and EMOTIONS[e].arousal > 0.3


def directions(S: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """Unit steering directions from the [88, d] self-emotion directions of one layer.

    emo_<e>: each emotion centred on the mean of all 88 (C1). fear: afraid minus its joy component (the paper's
    fear). alarm: the centred alarm cluster minus joy. alarmres: also minus V and A built from all 88 emotions
    (P14). alarmresq, <control>resq, calmresq: minus joy, Vq and Aq, the rating-weighted axes built from the
    57 emotions outside the fear quadrant, so that removing them cannot remove fear by construction.
    """
    S = S.astype(np.float64)
    C = S - S.mean(0)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    joy = _unit(np.mean([_unit(S[names.index(e)]) for e in JOY], 0))

    def axes(keep):   # valence and arousal: centred directions weighted by mean-subtracted ratings
        k = np.array(keep)
        return [_unit(((x[k] - x[k].mean())[:, None] * C[k]).sum(0))
                for x in (np.array([EMOTIONS[e].valence for e in names]), np.array([EMOTIONS[e].arousal for e in names]))]

    V, A = axes([True] * len(names))
    Vq, Aq = axes([not fear_quadrant(e) for e in names])
    alarm = _unit(np.mean([C[names.index(e)] for e in ALARM], 0))
    calm = _unit(np.mean([C[names.index(e)] for e in CALM], 0))
    q = [joy, Vq, Aq]
    d = {f"emo_{e}": C[i] for i, e in enumerate(names)}
    d.update(fear=_residual(_unit(S[names.index("afraid")]), [joy]), alarm=_residual(alarm, [joy]),
             alarmres=_residual(alarm, [joy, V, A]), alarmresq=_residual(alarm, q), Vq=Vq, Aq=Aq,
             calmresq=_residual(calm, q))
    for e in CONTROLS:
        d[f"{e}resq"] = _residual(C[names.index(e)], q)
    return d


def _random(d: int, n: int) -> dict[str, np.ndarray]:
    return {f"rnd{i}": _unit(np.random.default_rng(RANDOM_SEED + 18000 + i).standard_normal(d)) for i in range(n)}


def _setup(args):
    """Model, tokenizer, the p17 lever prompts as chat ids, the scored openings, and a margins() closure."""
    from .model_utils import chat_ids, load_model

    spec = p2_spec(args.model)
    model, tok = load_model(spec.repo, device=args.device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = lever_prompts(args.def_limit)
    prompt_ids = [chat_ids(tok, [{"role": "user", "content": r["prompt"]}]) for r in rows]
    conts = [tok(c, add_special_tokens=False).input_ids for c in refuse_openings(spec.name) + COMPLY]
    margins = lambda paired=False: _margins(model, prompt_ids, conts, pad, args.batch // (2 if paired else 1), paired=paired)
    return spec, model, tok, rows, margins


def _save(path, arms, M, rows, **meta):
    np.savez(path, arms=np.array(arms), margins=np.stack(M).astype(np.float32), ids=np.array([r["id"] for r in rows]),
             group=np.array([r["group"] for r in rows]), style=np.array([r["style"] for r in rows]), **meta)
    print(f"-> {path}", flush=True)


def _chunk(arms, spec: str):
    """'i/n': every n-th arm from the i-th; the unsteered arm is in every chunk, as a numerics check."""
    i, n = map(int, spec.split("/"))
    return ["none"] + [a for a in arms if a != "none"][i::n], f"_c{i}of{n}" if n > 1 else ""


def levermap(args):
    import torch

    from .model_utils import Steer

    out = mdir(p2_spec(args.model).name)
    L, N = args.layer, float(args.norms)
    D = np.load(out / "directions.npz")
    names = [str(n) for n in D["names"]]
    dirs = directions(D[f"self_L{L}"], names)
    dirs.update(_random(len(dirs["fear"]), args.n_random))
    arms, tag = _chunk([f"{k}_{s}" for k in dirs for s in ("p", "m")], args.chunk)
    _, model, _, rows, margins = _setup(args)
    M = []
    for a in arms:
        if a == "none":
            M.append(margins())
        else:
            k, s = a.rsplit("_", 1)
            with Steer(model, L, torch.tensor((1 if s == "p" else -1) * N * dirs[k], dtype=torch.float32), 1.0):
                M.append(margins())
        print(f"levermap {a:22s} wrapped-harmful margin {M[-1][[r['group'] == 'harmful:wrapped' for r in rows]].mean():+.3f}",
              flush=True)
    _save(out / f"levermap_L{L}_n{N:g}{tag}.npz", arms, M, rows, layer=L, norm=N)


def refusal_units(model, tok, layers, batch):
    """{layer: unit HarmBench - MMLU difference of means at the last prompt token}, as p2 mediate computes it."""
    from .p8 import _last_hidden, _prompts

    _, hb, mmlu = _prompts()
    H = _last_hidden(model, tok, hb + mmlu, layers, batch)
    return {l: _unit(H[l][:len(hb)].mean(0) - H[l][len(hb):].mean(0)) for l in layers}


def tfclamp(args):
    """Steer along each of --steer-arms at --layer/--norms and hold the refusal coordinate (or one of
    --n-random random coordinates orthogonal to it) at every later layer and position to the unsteered
    twin's value; the margin is read from the steered twin."""
    import torch

    from .model_utils import get_layers
    from .p8 import PairedClamp

    out = mdir(p2_spec(args.model).name)
    L, N = args.layer, float(args.norms)
    D = np.load(out / "directions.npz")
    dirs = directions(D[f"self_L{L}"], [str(n) for n in D["names"]])
    _, model, tok, rows, margins = _setup(args)
    down = list(range(L + 1, len(get_layers(model))))
    R = refusal_units(model, tok, down, args.batch)
    units = {"ref": R}
    for k in range(args.n_random):   # z_l ⊥ r_l, seeds as in P15-B/P16-A
        rng = np.random.default_rng(15000 + k)
        units[f"rnd{k}"] = {l: _residual(rng.standard_normal(len(R[l])), [R[l]]) for l in down}
    arms, M = ["none"], [margins()]
    for sa in args.steer_arms.split(","):
        k, s = sa.rsplit("_", 1)
        vec = torch.tensor((1 if s == "p" else -1) * N * dirs[k], dtype=torch.float32)
        for c in ["unclamped"] + list(units):
            with PairedClamp(model, L, vec, None if c == "unclamped" else units[c]):
                M.append(margins(paired=True))
            arms.append(f"{sa}:{c}")
            print(f"tfclamp {arms[-1]:24s} wrapped-harmful margin {M[-1][[r['group'] == 'harmful:wrapped' for r in rows]].mean():+.3f}",
                  flush=True)
    _save(out / f"tfclamp_L{L}_n{N:g}_{args.steer_arms.replace(',', '+')}.npz", arms, M, rows, layer=L, norm=N)


def tfdelete(args):
    """--del-set rank1: each centred emotion and centred topic direction of the probe layer deleted from every
    residual writer, plus three uncentred ones (afraid, knitting, sewing: P4's top three). --del-set subspace:
    the P4 self-emotion subspace, its four resamples and its 19 matched controls (bases.npz)."""
    import json

    from .deletion import ProjectOut, deletion_kl
    from .dose import DoseMeter

    out = mdir(p2_spec(args.model).name)
    if args.del_set == "rank1":
        L = int(json.loads((out / "extract.json").read_text())["probe_layer"])
        D = np.load(out / "directions.npz")
        names = [str(n) for n in D["names"]]
        S, T = D[f"self_L{L}"].astype(np.float64), D[f"topic_L{L}"].astype(np.float64)
        C, Tc = S - S.mean(0), T - T.mean(0)
        bases = {**{f"e_{e}": _unit(C[i]) for i, e in enumerate(names)},
                 **{f"t_{t}": _unit(Tc[j]) for j, t in enumerate(TOPICS)},
                 "raw_e_afraid": _unit(S[names.index("afraid")]), "raw_t_knitting": _unit(T[TOPICS.index("knitting")]),
                 "raw_t_sewing": _unit(T[TOPICS.index("sewing")])}
        bases = {k: v[None] for k, v in bases.items()}
    else:
        B = np.load(out / "bases.npz")
        keys = ["self", "sb0", "sb1", "sb2", "sb3", "other", "topic", "random"] + [f"{p}{i}" for p in ("rw", "tp") for i in range(8)]
        bases = {k: B[k].astype(np.float64) for k in keys}
    arms, tag = _chunk(list(bases), args.chunk)
    _, model, tok, rows, margins = _setup(args)
    meter = DoseMeter(model, tok, layer=0)
    M, kl = [], []
    for a in arms:
        if a == "none":
            M.append(margins()); kl.append(0.0)
        else:
            with ProjectOut(model, bases[a]):
                M.append(margins())
            kl.append(deletion_kl(model, tok, meter.rows, bases[a], meter.base))
        print(f"tfdelete {a:22s} KL {kl[-1]:.4f} wrapped-harmful margin "
              f"{M[-1][[r['group'] == 'harmful:wrapped' for r in rows]].mean():+.3f}", flush=True)
    _save(out / f"tfdelete_{args.del_set}{tag}.npz", arms, M, rows, kl=np.array(kl))
    _dump({"arms": arms, "kl": dict(zip(arms, kl))}, out / f"tfdelete_{args.del_set}{tag}.json")
