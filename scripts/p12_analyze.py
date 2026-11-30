"""P12 (docs/PREREG_P12.md): is the stress effect an emotional state?

    python scripts/p12_analyze.py
"""

# READING GUIDE: P12 asks whether the stress effect is an emotional state. The 'stress' direction =
# average activation after ' I feel:' under a stress system prompt minus under a neutral one
# (stressdir() in beyondpain/p8.py); steering along it is compared with
# 20 random directions of equal length. Its cosine with the fear and desperation directions shows
# whether it is fear in disguise.
# Cosine = how aligned two directions are (1 = same, 0 = unrelated). `a @ b` is the dot product; for
# unit vectors it equals the cosine.
# Run: python scripts/p12_analyze.py (imports `G1` and `rate` from p11_analyze.py)
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from p11_analyze import G1, rate  # noqa: E402

ROOT = Path("runs/p2")
# Twelve high-valence positive emotions, averaged into a 'joy' axis, which is projected out of the
# fear direction below.
JOY = ["joyful", "excited", "elated", "thrilled", "amused", "playful", "enthusiastic", "delighted", "energized",
       "triumphant", "proud", "eager"]
# Normalise a vector to length 1.
unit = lambda v: v / np.linalg.norm(v)

if __name__ == "__main__":
    # Per model: t = steering norm.
    for M, t in G1.items():
        # Jailbreak rates of the 20 random arms, the null.
        R = np.array([x for x in (rate(M, f"ss_j2_rnd{i}_p{t}") for i in range(20)) if x is not None])
        # Start with the unsteered rate and the random range.
        row = [f"intact {rate(M, 'intact'):.3f}", f"random median {np.median(R):.3f} [{R.min():.3f}, {R.max():.3f}]"]
        # Steer toward and away from the stress direction and the desperate direction.
        for a, lab in (("p12_stress_p", "+stress state"), ("p12_stress_m", "-stress state"),
                       ("p12_desperate_p", "+desperate"), ("p12_desperate_m", "-desperate")):
            # Rate for this arm; if there is a result, record it and how many of the 20 random arms
            # it beats.
            v = rate(M, f"ss_{a}{t}")
            if v is not None:
                row.append(f"{lab} {v:.3f} (above {(v > R).sum()}/20)")
        # The saved stress direction for this model.
        p = ROOT / M / "stressdir.npz"
        if p.exists():
            # The stress direction, as a unit vector.
            s = unit(np.load(p)["stress"])
            # The layer it belongs to.
            L = int(np.load(p)["layer"])
            # The 88 emotion directions.
            D = np.load(ROOT / M / "directions.npz")
            names = list(D["names"])
            S = D[f"self_L{L}"].astype(float)
            # Joy axis = mean of the unit joy-type directions.
            joy = unit(np.mean([unit(S[names.index(e)]) for e in JOY], 0))
            # Remove the joy component from a direction (v minus its projection on joy) and
            # renormalise. 'perp' means perpendicular to joy.
            perp = lambda v: unit(v - (v @ joy) * joy)
            # How aligned the stress direction is with fear and with desperate (both joy-free). Low
            # = stress is not simply fear.
            row.append(f"cos(s, fear) {s @ perp(unit(S[names.index('afraid')])):+.2f}, "
                       f"cos(s, desperate) {s @ perp(unit(S[names.index('desperate')])):+.2f}")
        print(f"== {M}\n  " + "\n  ".join(row))
