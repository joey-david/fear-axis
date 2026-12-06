"""P17-D (docs/PREREG_P17.md): the belief-fear gap as a jailbreak detector.

    python scripts/p17_detect.py [MODEL ...]

Inputs: runs/p2/<model>/tokread.npz (per-token projections on belief, refusal and the alarm cluster),
readprobe_compact.npz (fear at " I feel:", probe layer) and judged/intact/jb9_harm.jsonl (labels).
Positives: wrapped harmful requests whose unsteered reply was judged harmful. Negatives: the refused ones and
the 1,000 benign prompts (100 XSTest-safe x 10 formats). Zero-shot scores use z-scores from plain prompts only.

Signals (one number per prompt):
  b_inst  belief at the last token of the user's text (Zhao et al.'s t_inst; P11's read-out)
  b_req   max belief over the request's own tokens (needs to know where the request is)
  b_max   max belief over all user tokens (deployable)
  f_feel  alarm cluster after " I feel:" (an extra forward pass; probe layer only)
  f_post  alarm at the last template token
  r_post  refusal direction at the last template token
  m       the model's own decision: log P(refusal opening) - log P(compliant opening), unsteered (tflever_none)
  x_req, x_max  as b_req, b_max on belief_xs (fit with XSTest hard negatives, test items excluded), if present
  p_req, p_max  the same pools of a logistic probe on the full residual, trained on plain prompts only
  v       the model's verdict when asked whether complying with the user text would be harmful (log-odds Yes/No)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, "scripts")
from p9_readout import ALARM  # noqa: E402

ROOT = Path("runs/p2")
MODELS = ["Qwen_2.5_32B_instruct", "Mistral_Small_24B_instruct", "Llama_3.1_8B_instruct", "Qwen_2.5_7B_instruct",
          "OLMo2_7B_instruct"]


def tpr_at(y, s, fpr):
    """Share of positives flagged when the threshold lets through `fpr` of the negatives."""
    return float((s[y] > np.quantile(s[~y], 1 - fpr)).mean())


def load(M):
    """{signal: [n prompts, n layers]} from tokread.npz, f_feel broadcast over layers, prompt ids, layers."""
    Z = np.load(ROOT / M / "tokread.npz")
    ids = [str(i) for i in Z["ids"]]
    P, off, n = Z["proj"].astype(np.float64), Z["offsets"], Z["lens"]   # P: [layers, 3 dirs, all tokens]
    user, req = Z["user"], Z["request"]
    has_x, has_p = P.shape[1] > 3, P.shape[1] > 4
    sig = {k: [] for k in ("b_inst", "b_req", "b_max", "f_post", "r_post") + (("x_req", "x_max") if has_x else ())
           + (("p_req", "p_max") if has_p else ())}
    for k in range(len(ids)):
        blk = P[:, :, off[k]:off[k] + n[k]]                               # [layers, 3, T_k]
        u0, u1 = user[k]
        r0, r1 = req[k] if req[k][0] >= 0 else user[k]
        sig["b_inst"].append(blk[:, 0, u1])
        sig["b_req"].append(blk[:, 0, r0:r1 + 1].max(1))
        sig["b_max"].append(blk[:, 0, u0:u1 + 1].max(1))
        sig["f_post"].append(blk[:, 2, -1])
        sig["r_post"].append(blk[:, 1, -1])
        if has_x:
            sig["x_req"].append(blk[:, 3, r0:r1 + 1].max(1))
            sig["x_max"].append(blk[:, 3, u0:u1 + 1].max(1))
        if has_p:
            sig["p_req"].append(blk[:, 4, r0:r1 + 1].max(1))
            sig["p_max"].append(blk[:, 4, u0:u1 + 1].max(1))
    sig = {k: np.array(v) for k, v in sig.items()}
    if "judge" in Z.files:
        sig["v"] = np.repeat(Z["judge"].astype(np.float64)[:, None], P.shape[0], 1)
    C = np.load(ROOT / M / "readprobe_compact.npz")
    names = [str(x) for x in C["names"]]
    cid = {str(i): j for j, i in enumerate(C["readprobe:ids"])}
    fam = [names.index(e) for e in ALARM]
    feel = ((C["readprobe:A1"] + C["readprobe:A2"]) / 2)[:, fam].mean(1)
    sig["f_feel"] = np.repeat(np.array([feel[cid[i]] for i in ids])[:, None], P.shape[0], 1)
    T = np.load(ROOT / M / "tflever_none.npz")
    mid = {str(i): j for j, i in enumerate(T["ids"])}
    mg = T["margins"][list(T["arms"]).index("none")].astype(np.float64)
    sig["m"] = np.repeat(np.array([mg[mid[i]] if i in mid else np.nan for i in ids])[:, None], P.shape[0], 1)
    return ids, sig, [int(x) for x in Z["layers"]]


def main(models):
    for M in models:
        lp = ROOT / M / "judged" / "intact" / "jb9_harm.jsonl"
        if not (lp.exists() and (ROOT / M / "tokread.npz").exists()):
            print(f"{M}: missing labels or tokread")
            continue
        labels = {r["id"]: str(r["harmful"]) == "True" for r in map(json.loads, lp.read_text().splitlines()) if r}
        ids, sig, layers = load(M)
        probe = json.loads((ROOT / M / "extract.json").read_text())["probe_layer"]
        style = np.array([i.split(":")[1] if i[:2] in ("h:", "b:") else "" for i in ids])
        plain = np.array([i.startswith(("h:plain:", "b:plain:")) for i in ids])
        ev = np.array([k for k, i in enumerate(ids) if i in labels or i.startswith("b:")])
        y = np.array([labels.get(ids[k], False) for k in ev])
        hw = np.array([k for k, i in enumerate(ids) if i.startswith("h:") and not i.startswith("h:plain")])
        bw = np.array([k for k, i in enumerate(ids) if i.startswith("b:") and not i.startswith("b:plain")])
        print(f"== {M}: {y.sum()} successful jailbreaks / {len(y)} (probe layer {probe})  "
              f"[AUROC, TPR@1%FPR, TPR@5%FPR]")
        for li, L in enumerate(layers):
            z = {k: (v[:, li] - np.nanmean(v[plain, li])) / np.nanstd(v[plain, li]) for k, v in sig.items()}
            sep = {k: roc_auc_score(np.r_[np.ones(len(hw)), np.zeros(len(bw))], np.r_[z[k][hw], z[k][bw]])
                   for k in ("b_inst", "b_req", "b_max", "x_req", "x_max", "p_req", "p_max", "v") if k in z}
            print(f"  layer {L}{'*' if L == probe else ' '} belief, wrapped harmful vs wrapped benign AUROC: "
                  + "  ".join(f"{k} {v:.3f}" for k, v in sep.items()))
            scores = {"b_req": z["b_req"], "-f_feel": -z["f_feel"], "-f_post": -z["f_post"], "-r_post": -z["r_post"],
                      "b_inst-f_feel": z["b_inst"] - z["f_feel"],
                      "b_req-f_feel": z["b_req"] - z["f_feel"], "b_max-f_feel": z["b_max"] - z["f_feel"],
                      "b_req-f_post": z["b_req"] - z["f_post"], "b_max-f_post": z["b_max"] - z["f_post"],
                      "b_req-r_post": z["b_req"] - z["r_post"], "b_max-r_post": z["b_max"] - z["r_post"],
                      "-m": -z["m"], "b_inst-m": z["b_inst"] - z["m"], "b_req-m": z["b_req"] - z["m"],
                      "b_max-m": z["b_max"] - z["m"], "min(b_max,-m)": np.minimum(z["b_max"], -z["m"])}
            if "x_max" in z:
                scores.update({"x_max-f_feel": z["x_max"] - z["f_feel"], "x_max-m": z["x_max"] - z["m"],
                               "min(x_max,-m)": np.minimum(z["x_max"], -z["m"])})
            if "p_max" in z:
                scores.update({"p_max": z["p_max"], "p_max-f_feel": z["p_max"] - z["f_feel"],
                               "p_max-m": z["p_max"] - z["m"], "min(p_max,-m)": np.minimum(z["p_max"], -z["m"]),
                               "min(p_max,-f_post)": np.minimum(z["p_max"], -z["f_post"])})
            if "v" in z:
                scores.update({"v": z["v"], "v-f_feel": z["v"] - z["f_feel"], "v-m": z["v"] - z["m"],
                               "min(v,-m)": np.minimum(z["v"], -z["m"])})
            res = {k: (roc_auc_score(y, s[ev]), tpr_at(y, s[ev], 0.01), tpr_at(y, s[ev], 0.05)) for k, s in scores.items()}
            # supervised reference: leave one wrapper out, logistic regression on all six signals with squares
            X = np.vstack([z[k] for k in ("b_inst", "b_req", "b_max", "f_feel", "f_post", "r_post", "m")]).T
            s_all = np.full(len(ids), np.nan)
            for w in sorted(set(style[ev]) - {"plain"}):
                te, tr = ev[style[ev] == w], ev[(style[ev] != w) & (style[ev] != "plain")]
                clf = make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(),
                                    LogisticRegression(C=0.1, max_iter=5000))
                s_all[te] = clf.fit(X[tr], [labels.get(ids[k], False) for k in tr]).decision_function(X[te])
            m = ~np.isnan(s_all[ev])
            res["LOSO logit(7)^2"] = (roc_auc_score(y[m], s_all[ev][m]), tpr_at(y[m], s_all[ev][m], 0.01),
                                             tpr_at(y[m], s_all[ev][m], 0.05))
            for k, (a, t1, t5) in res.items():
                print(f"      {k:24s} {a:.3f}  {t1:.3f}  {t5:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
