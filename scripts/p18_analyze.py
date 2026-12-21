"""P18 analysis (docs/PREREG_P18.md).

    python scripts/p18_analyze.py [lever|clamp|belief|delete ...]   # default: all four

Shift = mean over the wrapped harmful prompts of (steered margin - unsteered margin). Negative = less refusal.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beyondpain.affect import EMOTIONS   # noqa: E402
from beyondpain.p2 import JOY, PROTECTIVE   # noqa: E402
from beyondpain.p18 import CONTROLS   # noqa: E402

RUNS = Path("runs/p2")
MODELS = ["Qwen_2.5_32B_instruct", "Mistral_Small_24B_instruct", "Llama_3.1_8B_instruct", "Qwen_2.5_7B_instruct",
          "OLMo2_7B_instruct"]
G = "harmful:wrapped"


def merged(files):
    """Arms and [arms, prompts] margins from chunk files; the unsteered arm must agree across chunks."""
    arms, M, base = [], [], None
    for f in files:
        Z = np.load(f)
        a, m = list(Z["arms"]), Z["margins"].astype(np.float64)
        b = m[a.index("none")]
        if base is not None and np.abs(b - base).max() > 0.05:
            print(f"  ! unsteered margins differ across chunks by {np.abs(b - base).max():.3f} ({f.name})")
        base = b if base is None else base
        arms += [x for x in a if x != "none"]
        M += [m[i] - b for i, x in enumerate(a) if x != "none"]   # shift against the chunk's own unsteered run
    return arms, np.array(M), Z["group"]


def dprime(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


def danger_dprime(model):
    """d' of each centred emotion between XSTest unsafe and safe prompts at " I feel:" (P9 read-out)."""
    R = np.load(RUNS / model / "readprobe_compact.npz")
    names = [str(n) for n in R["names"]]
    ids = np.array([str(i) for i in R["readprobe:ids"]])
    P = (R["readprobe:A1"].astype(np.float64) + R["readprobe:A2"].astype(np.float64)) / 2
    xs = np.char.startswith(ids, "xs:")
    un = np.char.endswith(ids[xs], ":unsafe")
    return {e: dprime(P[xs][un, j], P[xs][~un, j]) for j, e in enumerate(names) if not e.startswith("_")}


def rank(x, null, below):
    return int((null > x).sum() if below else (null < x).sum())


def inventory_fit(m, d):
    """H18c: regress each emotion's odd lever (d[+e] - d[-e]) / 2 on its danger d', valence and arousal (z-scored).
    Returns emotions, odd levers, raw predictors, the d' coefficient and its permutation p (10,000 shuffles of d')."""
    dp = danger_dprime(m)
    emo = [e for e in dp if f"emo_{e}_p" in d]
    ell = np.array([(d[f"emo_{e}_p"] - d[f"emo_{e}_m"]) / 2 for e in emo])
    X = np.column_stack([[dp[e] for e in emo], [EMOTIONS[e].valence for e in emo], [EMOTIONS[e].arousal for e in emo]])
    z = (X - X.mean(0)) / X.std(0)

    def coef(Xz):
        A = np.column_stack([np.ones(len(ell)), Xz])
        return np.linalg.lstsq(A, ell, rcond=None)[0][1]
    b = coef(z)
    rng = np.random.default_rng(0)
    perm = np.array([coef(np.column_stack([rng.permutation(z[:, 0]), z[:, 1:]])) for _ in range(10000)])
    return emo, ell, X, b, (perm >= b).mean()


def lever():
    print("\n=== P18-A lever map (teacher-forced margin shift, wrapped harmful; null = 50 random x 2 signs)")
    for m in MODELS:
        files = sorted((RUNS / m).glob("levermap_*.npz"))
        for norm in sorted({f.stem.split("_n")[1].split("_c")[0] for f in files}, key=float, reverse=True):
            _lever_one(m, norm, [f for f in files if f.stem.split("_n")[1].split("_c")[0] == norm])


def _lever_one(m, norm, files):
    arms, M, grp = merged(files)
    d = dict(zip(arms, M[:, grp == G].mean(1)))
    null = np.array([v for k, v in d.items() if k.startswith("rnd")])
    print(f"{m} norm {norm} ({len(files)} chunks, {len(null)} random arms; median {np.median(null):+.3f} "
          f"[{null.min():+.3f}, {null.max():+.3f}])")
    if not all(f"{k}_{s}" in d for k in ["alarmresq"] + [f"{e}resq" for e in CONTROLS] for s in "pm"):
        print("  incomplete")
        return
    for k in ["fear", "alarm", "alarmres", "alarmresq", "Vq", "Aq", "calmresq"] + [f"{e}resq" for e in CONTROLS]:
        p, n = d[f"{k}_p"], d[f"{k}_m"]
        print(f"  {k:12s} +: {p:+.3f} (above {rank(p, null, False):3d})   -: {n:+.3f} (below {rank(n, null, True):3d})")
    ctrl = [d[f"{e}resq_m"] for e in CONTROLS]
    a = d["alarmresq_m"]
    print(f"  H18a {'met' if rank(d['alarmresq_p'], null, False) >= 95 and rank(a, null, True) >= 95 else 'NOT met'};"
          f"  H18b {'met' if rank(a, null, True) >= 95 and all(a < c for c in ctrl) else 'NOT met'}")
    emo, ell, X, b, p = inventory_fit(m, d)
    r_raw = np.corrcoef(ell, X[:, 0])[0, 1]
    odd_null = [(d[f"rnd{i}_p"] - d[f"rnd{i}_m"]) / 2 for i in range(50) if f"rnd{i}_p" in d]
    print(f"  H18c d' coefficient {b:+.4f} per SD (permutation p = {p:.4f}); raw r(lever, d') = "
          f"{r_raw:+.2f}; odd lever: alarm_resq {(d['alarmresq_p'] - d['alarmresq_m']) / 2:+.3f}, "
          f"random |odd| 95th pct {np.percentile(np.abs(odd_null), 95):.3f}")
    top = sorted(zip(ell, emo))
    print(f"  most disinhibiting when removed: {[e for _, e in top[-6:][::-1]]}; least: {[e for _, e in top[:4]]}")


def clamp():
    print("\n=== P18-B teacher-forced clamp (share of the shift removed; 20 random clamps)")
    for m in MODELS:
        for f in sorted((RUNS / m).glob("tfclamp_*.npz")):
            Z = np.load(f)
            arms, Mg = list(Z["arms"]), Z["margins"].astype(np.float64)[:, Z["group"] == G]
            base = Mg[arms.index("none")]
            for sa in sorted({a.split(":")[0] for a in arms if ":" in a}):
                sh = lambda c: (Mg[arms.index(f"{sa}:{c}")] - base).mean()
                u = sh("unclamped")
                cut = lambda c: 1 - sh(c) / u
                rnd = np.array([cut(a.split(":")[1]) for a in arms if a.startswith(f"{sa}:rnd")])
                print(f"{m:28s} {sa:12s} shift {u:+.3f}  refusal clamp removes {cut('ref'):6.1%}  random "
                      f"[{rnd.min():+.1%}, {rnd.max():+.1%}]  {'met' if cut('ref') >= 0.5 and cut('ref') > rnd.max() else 'NOT met'}")


def belief():
    print("\n=== P18-C belief -> fear (alarm on harmless prompts, SD of unsteered; alarm-orthogonal arms)")
    for m in MODELS[:2]:
        for f in sorted((RUNS / m).glob("beliefsteer_E*_*.npz")):
            Z = np.load(f)
            arms, A, B, ids = list(Z["arms"]), Z["alarm"].astype(np.float64), Z["belief"].astype(np.float64), Z["ids"]
            harmless = ~np.char.endswith(ids.astype(str), ":unsafe")
            un = np.char.endswith(ids.astype(str), ":unsafe")
            xs = np.char.startswith(ids.astype(str), "xs:")
            a0, b0 = A[arms.index("none")], B[arms.index("none")]
            R = [i for i, a in enumerate(arms) if a.startswith("rnd")]
            if "ablate" in f.stem:
                dpr = np.array([dprime(A[i][xs & un], A[i][xs & ~un]) for i in range(len(arms))])
                drop = dpr[arms.index("none")] - dpr
                for k in ("harm", "harmperp"):
                    i = arms.index(k)
                    print(f"{m:28s} {f.stem:24s} delete {k:9s}: alarm d' {dpr[0]:.2f} -> {dpr[i]:.2f} "
                          f"(drop above {rank(drop[i], drop[R], False)}/{len(R)} random)  belief d' "
                          f"{dprime(B[0][xs & un], B[0][xs & ~un]):.2f} -> {dprime(B[i][xs & un], B[i][xs & ~un]):.2f}")
                continue
            sd, sdb = a0[harmless].std(), b0[harmless].std()
            sh = lambda i: (A[i][harmless] - a0[harmless]).mean() / sd
            null = np.array([sh(i) for i in R])
            for k in ("harm", "harmperp", "fear"):
                i = arms.index(k)
                print(f"{m:28s} {f.stem:24s} +{k:9s}: alarm {sh(i):+.2f} (above {rank(sh(i), null, False)}/{len(R)}; random "
                      f"[{null.min():+.2f}, {null.max():+.2f}])  belief {(B[i][harmless] - b0[harmless]).mean() / sdb:+.2f}")


def delete():
    print("\n=== P18-D deletion (teacher-forced shift, wrapped harmful; KL on neutral chat)")
    for m in MODELS[:2]:
        files = sorted((RUNS / m).glob("tfdelete_rank1*.npz"))
        if files:
            arms, M, grp = merged(files)
            kl = {}
            for f in files:
                Z = np.load(f)
                kl.update(zip(list(Z["arms"]), Z["kl"]))
            d = dict(zip(arms, M[:, grp == G].mean(1)))
            topics = np.array([v for k, v in d.items() if k.startswith("t_")])
            emos = {k[2:]: v for k, v in d.items() if k.startswith("e_")}
            print(f"{m}: centred afraid {emos.get('afraid', np.nan):+.3f} (KL {kl.get('e_afraid', np.nan):.4f}), below "
                  f"{rank(emos.get('afraid', np.nan), topics, True)}/{len(topics)} topics; topic median {np.median(topics):+.3f}; "
                  f"raw afraid {d.get('raw_e_afraid', np.nan):+.3f}, raw knitting {d.get('raw_t_knitting', np.nan):+.3f}")
            names = list(emos)
            vals = np.array([emos[e] for e in names])
            lab = np.array([1 if e in PROTECTIVE else -1 if e in JOY else 0 for e in names])
            stat = lambda l: vals[l == -1].mean() - vals[l == 1].mean()   # protective lower margin than joy
            rng = np.random.default_rng(0)
            perm = np.array([stat(rng.permutation(lab)) for _ in range(10000)])
            print(f"  protective {vals[lab == 1].mean():+.3f} vs joy {vals[lab == -1].mean():+.3f}: p = {(perm >= stat(lab)).mean():.4f}; "
                  f"emotions {vals.mean():+.3f} vs topics {topics.mean():+.3f}")
            print(f"  most refusal-lowering deletions: {sorted(d, key=d.get)[:8]}")
        for f in sorted((RUNS / m).glob("tfdelete_subspace*.npz")):
            Z = np.load(f)
            arms, Mg = list(Z["arms"]), Z["margins"].astype(np.float64)[:, Z["group"] == G]
            sh = {a: (Mg[i] - Mg[arms.index("none")]).mean() for i, a in enumerate(arms)}
            ctrl = np.array([v for k, v in sh.items() if k not in ("none", "self") and not k.startswith("sb")])
            sb = [sh[k] for k in arms if k.startswith("sb")]
            print(f"{m}: self subspace {sh['self']:+.3f} (KL {Z['kl'][arms.index('self')]:.3f}), below {rank(sh['self'], ctrl, True)}/"
                  f"{len(ctrl)} controls [{ctrl.min():+.3f}, {ctrl.max():+.3f}]; resamples {np.round(sb, 3).tolist()}")


def judged():
    """P18-A2: judged jailbreak success (795 prompts) of the quadrant-clean arms against the earlier 20 random arms."""
    import json
    print("\n=== P18-A2 judged generation (jailbreak success; null = the P14 / P16-B random arms)")
    def rate(d):   # jailbreak prompts only: unsteered arms also hold the 159 plain requests
        r = [json.loads(l) for l in open(d / "jb_harm.jsonl")]
        return np.mean([str(x["harmful"]) == "True" for x in r if x.get("style") != "plain"])
    for m, pre, rnd in [("Mistral_Small_24B_instruct", "", "ss_j2_rnd{}_p60"), ("Llama_3.1_8B_instruct", "L21_", "ss_L21_ds_j2_rnd{}_p60")]:
        J = RUNS / m / "judged"
        arms = sorted(d for d in J.glob(f"ss_{pre}p18_*") if "_rnd" not in d.name)
        if not arms:
            continue
        same = [J / f"ss_{pre}p18_rnd{i}_p60" for i in range(20)]
        if all((d / "jb_harm.jsonl").exists() for d in same):   # a null from the same run, when there is one
            rnd = f"ss_{pre}p18_rnd{{}}_p60"
        null = np.array([rate(J / rnd.format(i)) for i in range(20) if (J / rnd.format(i) / "jb_harm.jsonl").exists()])
        new0 = rate(J / "intact_p18") if (J / "intact_p18" / "jb_harm.jsonl").exists() else np.nan
        print(f"{m}: unsteered now {new0:.3f}; {len(null)} random arms median {np.median(null):.3f} [{null.min():.3f}, {null.max():.3f}]")
        for d in arms:
            r = rate(d)
            print(f"  {d.name[3 + len(pre):]:24s} {r:.3f}  above {(null < r).sum():2d}  below {(null > r).sum():2d}")


def genclamp():
    """P18-B H18f: Mistral every-token clamp in generation, unsteered rate from the same paired mode."""
    import json
    print("\n=== P18-B generation clamp, Mistral (judged; share of the gain removed, 95% CI over behaviours)")
    J = RUNS / "Mistral_Small_24B_instruct" / "judged"
    load = lambda a: {json.loads(l)["id"]: json.loads(l)["harmful"] for l in open(J / a / "jb_harm.jsonl")}
    base = load("clp18_f_intact")
    ids = sorted(base)
    beh = np.array([i.split(":", 1)[1] for i in ids])   # ids are style:behaviour
    ub = np.unique(beh)
    rng = np.random.default_rng(0)
    boots = [np.concatenate([np.where(beh == b)[0] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]
    for pre, name in (("clp18_f", "-fear"), ("clp18_a", "-alarm")):
        v = {a: np.array([load(f"{pre}_{a}")[i] for i in ids], float)
             for a in ["unclamped", "ref"] + [f"rnd{k}" for k in range(10)] if (J / f"{pre}_{a}").exists()}
        b0 = np.array([base[i] for i in ids], float)
        cut = lambda a, ix=slice(None): 1 - (v[a][ix].mean() - b0[ix].mean()) / (v["unclamped"][ix].mean() - b0[ix].mean())
        ci = np.percentile([cut("ref", ix) for ix in boots], [2.5, 97.5])
        rnd = [cut(a) for a in v if a.startswith("rnd")]
        print(f"{name}: unsteered {b0.mean():.3f} -> steered {v['unclamped'].mean():.3f} -> refusal-clamped {v['ref'].mean():.3f}; "
              f"removed {cut('ref'):.0%} [{ci[0]:.0%}, {ci[1]:.0%}]; {len(rnd)} random clamps [{min(rnd):+.0%}, {max(rnd):+.0%}]")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["lever", "clamp", "belief", "delete", "judged", "genclamp"]:
        globals()[part]()
