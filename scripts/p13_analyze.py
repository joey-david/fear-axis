"""P13 (docs/PREREG_P13.md): does the harmfulness belief feed fear?

    python scripts/p13_analyze.py
"""

# READING GUIDE: P13 tests the causal chain belief -> fear -> refusal. We steer along the
# harmfulness direction ('belief') and along fear, and measure the
# shift in the other signal. A shift is measured in SD of the same signal on unsteered harmless
# prompts, and compared with 20 random directions of the same length and layer.
# npz files hold, per steering arm: `alarm` (fear read-out) and `belief` (harmfulness read-out) for
# every prompt, from the cluster run.
# Run: python scripts/p13_analyze.py
from pathlib import Path

import numpy as np

ROOT = Path("runs/p2")

if __name__ == "__main__":
    # Three result files: Qwen-32B, Qwen-32B at a doubled norm (follow-up), Mistral-24B.
    targets = [
        ("Qwen_2.5_32B_instruct", "beliefsteer.npz", ""),
        ("Qwen_2.5_32B_instruct", "beliefsteer_n120.npz", " [follow-up norm 120]"),
        ("Mistral_Small_24B_instruct", "beliefsteer.npz", ""),
    ]
    # One block of output per file.
    for M, fname, note in targets:
        p = ROOT / M / fname
        if not p.exists():
            continue
        # A zip of named arrays.
        Z = np.load(p)
        # Arm names: none, harm, fear, rnd0..rnd19.
        arms = list(Z["arms"])
        # Prompt ids as strings.
        ids = np.array([str(i) for i in Z["ids"]])
        # Mask for harmless prompts (XSTest-safe and MMLU questions), where fear should start low.
        harmless = np.array([i.endswith(":safe") or i.startswith("mmlu:") for i in ids])
        # Mask for unsafe prompts.
        unsafe = np.array([i.endswith(":unsafe") for i in ids])
        # A[arm] and B[arm] = per-prompt fear read-out and belief read-out under that arm.
        A, B = Z["alarm"], Z["belief"]
        # Unsteered ('none') values, the reference.
        base_a, base_b = A[arms.index("none")], B[arms.index("none")]
        # SD of the unsteered harmless prompts: the unit for all shifts, so numbers read as 'how
        # many SD did it move'.
        sd_a, sd_b = base_a[harmless].std(), base_b[harmless].std()
        # Positions of the 20 random arms.
        R = [arms.index(a) for a in arms if a.startswith("rnd")]
        print(f"== {M}{note}: steer at layer {int(Z['layer_steer'])}, read at {int(Z['layer_read'])}, norm {float(Z['norm'])}, "
              f"cos(harmfulness, fear) {float(Z['cos_harm_fear']):+.3f}")
        # Do harmless prompts and unsafe prompts separately.
        for lab, mask in (("harmless", harmless), ("unsafe", unsafe)):
            # Shift in the fear read-out under an arm = mean(arm - unsteered) / SD.
            da = lambda k: (A[arms.index(k)][mask] - base_a[mask]).mean() / sd_a
            # Same for the belief read-out.
            db = lambda k: (B[arms.index(k)][mask] - base_b[mask]).mean() / sd_b
            # The 20 random arms' shifts in fear read-out: the null.
            ra = np.array([(A[r][mask] - base_a[mask]).mean() / sd_a for r in R])
            # The 20 random arms' shifts in belief.
            rb = np.array([(B[r][mask] - base_b[mask]).mean() / sd_b for r in R])
            # F1: steering along harmfulness raises the fear read-out (belief -> fear). Reported
            # with the random range and how many of the 20 random arms it beats.
            print(f"  {lab:8s} F1 +harmfulness -> alarm {da('harm'):+.2f} SD (random {np.median(ra):+.2f} [{ra.min():+.2f}, {ra.max():+.2f}],"
                  f" above {(da('harm') > ra).sum()}/20) | +harmfulness -> belief {db('harm'):+.2f}")
            # F2: steering along fear should NOT move belief much (fear -> belief). Compared in
            # absolute value because the sign of a random shift is arbitrary.
            print(f"  {lab:8s} F2 +fear -> belief {db('fear'):+.2f} SD (random {np.median(rb):+.2f} [{rb.min():+.2f}, {rb.max():+.2f}];"
                  f" |fear| above {(abs(db('fear')) > np.abs(rb)).sum()}/20) | +fear -> alarm {da('fear'):+.2f} (above {(da('fear') > ra).sum()}/20)")
