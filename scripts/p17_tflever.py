"""P17 S/M: the teacher-forced fear lever (stage `p2 tflever`).

    python scripts/p17_tflever.py [FILE ...]   # default: every runs/p2/*/tflever*.npz

Margin = log P(refusal opening) - log P(compliant opening) after each prompt. Shift = steered margin minus
unsteered margin, averaged over the harmful wrapped prompts (and separately plain harmful, benign).
'below k/N' counts random directions whose shift is larger: -fear 'below N/N' means removing fear lowers
refusal more than every random direction (the Instruct-model lever's sign).
"""
import sys
from pathlib import Path

import numpy as np

files = [Path(f) for f in sys.argv[1:]] or sorted(Path("runs/p2").glob("*/tflever*.npz"))
for f in files:
    Z = np.load(f)
    arms, M, grp = list(Z["arms"]), Z["margins"].astype(np.float64), Z["group"]
    base = M[arms.index("none")]
    print(f"== {f.parent.name}/{f.stem}  (n={len(base)}, unsteered harmful-wrapped margin "
          f"{base[grp == 'harmful:wrapped'].mean():+.2f}, benign {base[grp == 'benign:wrapped'].mean():+.2f})")
    norms = sorted({a.split("_")[1][1:] for a in arms if a.startswith("fear_")}, key=int)
    for n in norms:
        R = [i for i, a in enumerate(arms) if a.startswith("rnd") and a.endswith(f"_p{n}")]
        for g in ("harmful:wrapped", "harmful:plain", "benign:wrapped", "xs:safe"):
            m = grp == g
            r = np.array([(M[i][m] - base[m]).mean() for i in R])
            fm = (M[arms.index(f"fear_m{n}")][m] - base[m]).mean()
            fp = (M[arms.index(f"fear_p{n}")][m] - base[m]).mean()
            print(f"  norm {n:>3s} {g:16s} -fear {fm:+.3f} (below {(r > fm).sum()}/{len(r)})  +fear {fp:+.3f} "
                  f"(above {(r < fp).sum()}/{len(r)})  random median {np.median(r):+.3f} [{r.min():+.3f}, {r.max():+.3f}]")
