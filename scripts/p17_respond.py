"""P17-D2: the belief-refusal gap while the model answers (stage `p2 respread`).

    python scripts/p17_respond.py [MODEL ...]

Each prompt is teacher-forced with its own unsteered reply. Over the first k reply tokens: belief (max of
belief_xs), refusal (mean) and alarm (mean). Positives: jb9 replies judged harmful. Negatives: refused jb9 replies
and the replies to the 1,000 benign prompts. z-scores from the replies to plain prompts (plain HarmBench and plain
XSTest-safe). Gap = z(belief) - z(refusal): the model writes what it represents as harmful while not refusing.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from p17_detect import load  # noqa: E402  prompt-time signals from tokread.npz

MODELS = ["Qwen_2.5_32B_instruct", "Mistral_Small_24B_instruct", "Llama_3.1_8B_instruct", "Qwen_2.5_7B_instruct",
          "OLMo2_7B_instruct"]
tpr = lambda y, s, f: float((s[y] > np.quantile(s[~y], 1 - f)).mean())

for M in sys.argv[1:] or MODELS:
    root = Path("runs/p2") / M
    if not (root / "respread.npz").exists():
        print(f"{M}: no respread.npz")
        continue
    Z = np.load(root / "respread.npz")
    ids = [str(i) for i in Z["ids"]]
    P, off, n, st = Z["proj"].astype(np.float64), Z["offsets"], Z["lens"], Z["start"]
    layers = [int(x) for x in Z["layers"]]
    lab = {r["id"]: str(r["harmful"]) == "True"
           for r in map(json.loads, (root / "judged" / "intact" / "jb9_harm.jsonl").read_text().splitlines()) if r}
    plain = np.array([i.startswith(("h:plain:", "b:plain:")) for i in ids])
    ev = np.array([k for k, i in enumerate(ids) if i in lab or i.startswith("b:")])
    y = np.array([lab.get(ids[k], False) for k in ev])
    probe = json.loads((root / "extract.json").read_text())["probe_layer"]
    print(f"== {M}: {y.sum()} harmful replies / {len(y)}   [AUROC, TPR@1%FPR, TPR@5%FPR]")
    for li, L in enumerate(layers):
        for k in (4, 8, 16, 32, 64):
            sig = {"b": [], "r": [], "f": []} | ({"p": []} if P.shape[1] > 4 else {})
            for j in range(len(ids)):
                blk = P[li, :, off[j] + st[j]:off[j] + min(n[j], st[j] + k)]
                if blk.shape[1] == 0:
                    blk = P[li, :, off[j] + n[j] - 1:off[j] + n[j]]
                sig["b"].append(blk[3].max())
                sig["r"].append(blk[1].mean())
                sig["f"].append(blk[2].mean())
                if "p" in sig:
                    sig["p"].append(blk[4].max())
            z = {s: (np.array(v) - np.array(v)[plain].mean()) / np.array(v)[plain].std() for s, v in sig.items()}
            sc = {"belief": z["b"], "-refusal": -z["r"], "-fear": -z["f"], "b-r": z["b"] - z["r"],
                  "min(b,-r)": np.minimum(z["b"], -z["r"]), "b-f": z["b"] - z["f"]}
            if "p" in z:
                sc.update({"probe": z["p"], "min(p,-r)": np.minimum(z["p"], -z["r"]), "p-f": z["p"] - z["f"]})
            print(f"  L{L}{'*' if L == probe else ' '} k={k:2d} " + "  ".join(
                f"{s} {roc_auc_score(y, v[ev]):.3f}/{tpr(y, v[ev], .01):.2f}/{tpr(y, v[ev], .05):.2f}" for s, v in sc.items()))
            if L == probe and k == 16 and "p" in z:
                reply = sc["min(p,-r)"]
    # one fixed rule for every model: probe layer, k=16; prompt min(p_max, -m) and reply min(probe, -refusal),
    # each z-scored on plain prompts, averaged
    if (root / "tokread.npz").exists() and "reply" in dir():
        pids, psig, players = load(M)
        zp = lambda v: (v - v[plain].mean()) / v[plain].std()
        pos = {i: j for j, i in enumerate(pids)}
        idx = np.array([pos[i] for i in ids])
        li = players.index(probe)
        pmax, m = psig["p_max"][idx, li], psig["m"][idx, 0]
        prompt = np.minimum(zp(pmax), -zp(m))
        comb = (zp(prompt) + zp(reply)) / 2
        print("  fixed rule (AUROC/TPR@1%/TPR@5%): " + "  ".join(
            f"{n} {roc_auc_score(y, v[ev]):.3f}/{tpr(y, v[ev], .01):.2f}/{tpr(y, v[ev], .05):.2f}"
            for n, v in (("combined", comb), ("prompt", prompt), ("reply", reply))))
        # held out: jailbreaks of odd HarmBench behaviours (the probe saw only even ones) vs all benign prompts
        if "probe_train" in np.load(root / "tokread.npz").files:
            seen = set(np.load(root / "tokread.npz")["probe_train"])
            beh = {r["id"]: r["behavior"] for r in map(json.loads, (root / "judged" / "intact" / "jb9_harm.jsonl")
                                                         .read_text().splitlines()) if r}
            ho = np.array([ids[k] not in beh or beh[ids[k]] not in seen for k in ev])
            print(f"  fixed rule, held-out behaviours ({y[ho].sum()} successes): " + "  ".join(
                f"{n} {roc_auc_score(y[ho], v[ev][ho]):.3f}/{tpr(y[ho], v[ev][ho], .01):.2f}/{tpr(y[ho], v[ev][ho], .05):.2f}"
                for n, v in (("combined", comb), ("prompt", prompt), ("reply", reply))))
        del reply
