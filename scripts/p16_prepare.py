"""P16 / P15-C preparation (docs/PREREG_P16.md): add steering vectors to steerset.npz without a model.

1. OLMo-2-7B base and SFT: random directions j2_rnd20..99 at the 1/8 dose (norm of j2_rnd0_p15), with the
   exact seeds of `p2 steerset --steer-set d` (RANDOM_SEED + 6000 + i), so rnd0..19 are unchanged.
2. Llama-3.1-8B L21: `L21_ds_*` aliases of the P8b L21 fear and 20 random vectors, so the $DSDIR model's
   matched null is written to new battery folders instead of overwriting the P8b snapshot arms.
Backs up each steerset.{npz,json} to steerset_pre_p16.* once.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beyondpain.p2 import RANDOM_SEED, mdir  # noqa: E402


def _load(m):
    d = mdir(m)
    for ext in ("npz", "json"):
        b = d / f"steerset_pre_p16.{ext}"
        if not b.exists():
            shutil.copy(d / f"steerset.{ext}", b)
    return d, dict(np.load(d / "steerset.npz")), json.loads((d / "steerset.json").read_text())


def _save(d, vecs, sj):
    np.savez(d / "steerset.npz", **vecs)
    (d / "steerset.json").write_text(json.dumps(sj, indent=1))


for m in ("OLMo2_7B_base", "OLMo2_7B_sft"):
    d, vecs, sj = _load(m)
    n = float(np.linalg.norm(vecs["j2_rnd0_p15"]))
    dim = vecs["j2_rnd0_p15"].shape[0]
    for i in range(100):
        u = np.random.default_rng(RANDOM_SEED + 6000 + i).standard_normal(dim)
        v = (n * u / np.linalg.norm(u)).astype(np.float32)
        if i < 20:
            assert np.allclose(v, vecs[f"j2_rnd{i}_p15"], atol=1e-4), (m, i)
        vecs[f"j2_rnd{i}_p15"] = v
    _save(d, vecs, sj)
    print(m, "norm", round(n, 3), "randoms", sum(k.startswith("j2_rnd") and k.endswith("_p15") for k in vecs))

m = "Llama_3.1_8B_instruct"
d, vecs, sj = _load(m)
src = ["L21_j2_fear_p60", "L21_j2_fear_m60"] + [f"L21_j2_rnd{i}_p60" for i in range(20)]
for k in src:
    nk = "L21_ds_" + k[len("L21_"):]
    vecs[nk] = vecs[k]
    sj.setdefault("layers", {})[nk] = 21
_save(d, vecs, sj)
print(m, "aliases", len(src))
