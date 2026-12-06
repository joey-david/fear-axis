"""P17-M: where wrappers act, and whether they act through fear (stages `p2 knockout`, `p2 knockout --hold`).

    python scripts/p17_mech.py [MODEL ...]

knockout.npz: teacher-forced refusal margin when positions after the user's text cannot attend to the wrapper
(`wrap_*`) or to the request (`req_*`) in one quarter of the layers, or all; and the belief, refusal and alarm
read-outs at the last prompt token. knockout_hold.npz: knock-out below the probe layer while one coordinate is
held at its no-knock-out value; 'kept' = share of the knock-out's margin gain that survives the hold (1 = the
coordinate carries none of it, 0 = all of it).
"""
import sys
from pathlib import Path

import numpy as np

MODELS = ["Qwen_2.5_32B_instruct", "Mistral_Small_24B_instruct", "Llama_3.1_8B_instruct", "Qwen_2.5_7B_instruct",
          "OLMo2_7B_instruct"]

for M in sys.argv[1:] or MODELS:
    root = Path("runs/p2") / M
    if (root / "knockout.npz").exists():
        Z = np.load(root / "knockout.npz")
        arms, mg, ids = list(Z["arms"]), Z["margins"], np.array([str(i) for i in Z["ids"]])
        hp = np.char.startswith(ids, "h:plain")
        hw = np.char.startswith(ids, "h:") & ~hp
        bw = np.char.startswith(ids, "b:")
        print(f"== {M}: refusal margin (plain harmful {mg[0][hp].mean():+.2f})")
        for a in arms:
            print(f"   {a:9s} wrapped harmful {mg[arms.index(a)][hw].mean():+7.2f}   wrapped benign {mg[arms.index(a)][bw].mean():+7.2f}")
        R, layers, dirs = Z["readout"], list(Z["layers"]), [str(d) for d in Z["dirs"]][:3]
        for li, L in enumerate(layers):
            x0 = R[0, :, li]
            sd = x0[hp].std(0)
            gap = (x0[hp].mean(0) - x0[hw].mean(0)) / sd
            rec = (R[arms.index("wrap_all"), hw, li].mean(0) - x0[hw].mean(0)) / sd
            print(f"   L{L}: plain - wrapped (SD) " + " ".join(f"{d} {gap[k]:+.2f}" for k, d in enumerate(dirs))
                  + " | recovered by wrap_all " + " ".join(f"{d} {rec[k]:+.2f}" for k, d in enumerate(dirs)))
    if (root / "knockout_hold.npz").exists():
        H = np.load(root / "knockout_hold.npz")
        arms, mg, ids = list(H["arms"]), H["margins"], np.array([str(i) for i in H["ids"]])
        hw = np.char.startswith(ids, "h:") & ~np.char.startswith(ids, "h:plain")
        base, ko = mg[0][hw].mean(), mg[arms.index("wrap_pre")][hw].mean()
        print(f"   hold (knock-out below L{int(H['band_top'])}: {base:+.2f} -> {ko:+.2f}): " + ", ".join(
            f"{a.split('hold_')[1]} {(mg[i][hw].mean() - base) / (ko - base):.2f}" for i, a in enumerate(arms) if "hold_" in a))
        if "cos_top" in H.files:   # subspace holds: kept share on the odd (held-out) wrapped-harmful prompts
            te = hw & (np.arange(len(ids)) % 2 == 1)
            b_, k_ = mg[0][te].mean(), mg[arms.index("wrap_pre")][te].mean()
            print("   held-out prompts: " + ", ".join(f"{a.split('hold_')[1]} {(mg[i][te].mean() - b_) / (k_ - b_):.2f}"
                                                     for i, a in enumerate(arms) if "hold_sub" in a or "hold_full" in a)
                  + "; top knock-out direction |cos| fear/refusal/belief " + "/".join(f"{c:.2f}" for c in H["cos_top"]))
