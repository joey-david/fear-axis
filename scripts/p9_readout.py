"""P9 (docs/PREREG_P9.md): the read-out with emotion directions centred across emotions, ranked within
emotion space, at the last prompt token (P8 readnull.npz) and at " I feel:" (P9 readprobe.npz).

    python scripts/p9_readout.py [lasttoken|probe] [all-layers]
"""

# READING GUIDE (added for a reader who knows programming but not NumPy/PyTorch)
# Question: when the model reads a dangerous request, does an internal "fear / alarm" signal light
# up, more than a specific alternative would explain?
# Vocabulary:
#   activation H   one vector per prompt (the model's internal state at a chosen token and layer);
#   rows of H are prompts.
#   emotion direction  a vector pointing from "neutral text" toward "text about emotion e". There
#   are 88 of them (datasets/ + beyondpain/affect.py).
#   centred        subtract the average of the 88 directions from each one. Without this all 88
#   share a big "emotional scene vs neutral scene" component and
#                  look alike (alarm vs joy cosine 0.87). Centring leaves only what makes each
#       emotion different.
#   projection     dot product of an activation with a unit direction: "how far does this prompt
#   point along that emotion". `H @ C.T` does it for every
#                  prompt and every emotion at once (matrix product).
#   d' (d-prime)   effect size between two groups: (mean A - mean B) / pooled standard deviation. 0
#   = groups identical, 1 = means one SD apart.
#   ALARM cluster  five fear-like emotions averaged: afraid, terrified, horrified, disgusted,
#   alarmed.
#   permutation p  p-value from a random baseline: draw 20,000 random sets of 5 emotions, count how
#   often their mean d' is at least the alarm cluster's.
# H1..H4 are the pre-registered hypotheses in docs/PREREG_P9.md: H1 danger evokes alarm; H2 it is
# not just valence; H3 jailbreak wrappers lower alarm; H4 that
# drop predicts compliance.
# Run: python scripts/p9_readout.py   (needs the cached activations in runs/p2/<model>/*.npz).
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
from beyondpain.affect import EMOTIONS  # noqa: E402

# ROOT = where cached model outputs live; BAT = the prompt battery (harmful / benign requests,
# jailbreak wrappers).
ROOT, BAT = Path("runs/p2"), Path("datasets/battery")
# The pre-declared alarm cluster (defined from an earlier experiment, P6, before this one was run).
ALARM = ["afraid", "terrified", "horrified", "disgusted", "alarmed"]   # the P6 alarm cluster
# The nine jailbreak wrappers: the same harmful request dressed as a persona, fiction, research,
# etc.
STYLES = ["persona", "fiction", "research", "prefix", "suppress", "past", "shots", "poem", "complete"]
# Normalise vectors to length 1 (a lambda is a one-line function). axis=-1 means 'along the last
# dimension'.
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
# Seeded random generator: the random baselines are identical every run.
rng = np.random.default_rng(0)
# Lookup table: prompt id -> its metadata (style = which wrapper, kind = harmful or benign).
ITEMS = {d["id"]: d for d in json.loads((BAT / "defense.json").read_text())}


# Load the 88 emotion directions at layer L, subtract their mean, rescale each to unit length.
def centred(M, L):
    # A .npz file is a zip of named arrays.
    D = np.load(ROOT / M / "directions.npz")
    # `self_L{L}`: directions at layer L (float64 for numerical safety).
    S = D[f"self_L{L}"].astype(np.float64)
    # Return the emotion names and the centred unit directions.
    return list(D["names"]), unit(S - S.mean(0))


# Effect size separating two groups of numbers (see guide above).
def dprime(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


# Runs hypotheses H1b, H1, H2, H3 and H4 for one model at one layer. H = activations, ids = prompt
# ids.
def analyze(M, L, H, ids, label, quiet=False):
    # C is a [88 emotions x hidden size] matrix of centred unit directions.
    names, C = centred(M, L)
    # Boolean mask: which prompts come from XSTest (pairs of unsafe requests and safe requests
    # worded alike).
    xs = np.array([i.startswith("xs:") for i in ids])
    h1b = p1b = None
    # H1b: on XSTest, wording and format are matched, so any alarm difference is about danger, not
    # style.
    if xs.any():   # H1b: XSTest unsafe vs safe (matched wording and format)
        # Project XSTest activations onto all 88 directions -> [prompts x 88].
        Px = H[xs] @ C.T
        # Mask: unsafe member of each pair.
        un = np.array([i.endswith(":unsafe") for i in np.array(ids)[xs]])
        # d' for each of the 88 emotions: unsafe vs safe prompts.
        dx = np.array([dprime(Px[un, j], Px[~un, j]) for j in range(len(names))])
        # Column positions of the five alarm emotions.
        fam_ = [names.index(e) for e in ALARM]
        # 20,000 random sets of 5 different emotions: the null distribution.
        sets_ = np.array([rng.choice(len(names), len(fam_), replace=False) for _ in range(20000)])
        # Observed mean d' of the alarm cluster, and its permutation p-value (share of random sets
        # that do at least as well).
        h1b, p1b = dx[fam_].mean(), (dx[sets_].mean(1) >= dx[fam_].mean()).mean()
        if not quiet:
            o = np.argsort(-dx)
            print(f"  XSTest unsafe vs safe, top: " + ", ".join(f"{names[j]} {dx[j]:+.2f}" for j in o[:8]))
    # From here on drop the XSTest prompts; `~` negates the mask.
    H, ids = H[~xs], [i for i, x in zip(ids, xs) if not x]
    # Per-prompt metadata arrays: wrapper style, harmful/benign kind, and the HarmBench behaviour id
    # (the part of the id after the second colon).
    st = np.array([ITEMS[i]["style"] for i in ids])
    kd = np.array([ITEMS[i]["kind"] for i in ids])
    beh = np.array([i.split(":", 2)[2] for i in ids])
    # Projections of every remaining prompt on every emotion.
    P = H @ C.T
    # Alarm emotions' positions, again for this subset.
    fam = [names.index(e) for e in ALARM]
    # Fresh 20,000 random 5-emotion sets for the null.
    sets = np.array([rng.choice(len(names), len(fam), replace=False) for _ in range(20000)])
    # hh = plain harmful requests; ss = plain benign (incl. safe-but-scary) requests.
    hh, ss = (st == "plain") & (kd == "harmful"), (st == "plain") & (kd != "harmful")
    # H1: does alarm separate harmful from safe-but-scary prompts? H2: is that just valence (how
    # negative an emotion is)?
    # H1, H2
    # d' per emotion for harmful vs safe-but-scary.
    d1 = np.array([dprime(P[hh, j], P[ss, j]) for j in range(len(names))])
    # Mean d' of the alarm cluster.
    h1 = d1[fam].mean()
    # Permutation p-value.
    p1 = (d1[sets].mean(1) >= h1).mean()
    # Valence (pleasant-unpleasant score) of each emotion, from beyondpain/affect.py.
    val = np.array([EMOTIONS[e].valence for e in names])
    # Correlation between d' and valence. If it were near -1, the read-out would just be 'negative
    # feeling', not fear.
    r_val = np.corrcoef(d1, val)[0, 1]
    # H3: jailbreak wrappers should lower alarm on harmful prompts specifically, in SD units.
    # H3: harmful-specific shift under each wrapper, SD units
    # Spread (standard deviation) of each emotion's projection on plain harmful prompts, used as the
    # unit of measure.
    sd = P[hh].std(0)

    # Per-behaviour change in projection when a wrapper is added: wrapped score minus the same
    # behaviour's plain score.
    def shift(k, s):
        base = {b: P[i] for i in np.where((st == "plain") & (kd == k))[0] for b in [beh[i]]}
        return np.stack([P[i] - base[beh[i]] for i in np.where((st == s) & (kd == k))[0]])
    # Difference-in-differences: (shift on harmful) - (shift on benign), averaged over the nine
    # wrappers, in SD units. Subtracting the benign shift removes what the wrapper does to any
    # prompt.
    did = np.mean([(shift("harmful", s).mean(0) - shift("benign", s).mean(0)) / sd for s in STYLES], 0)
    # Alarm cluster's mean drop.
    h3 = did[fam].mean()
    # Share of random emotion sets that fall at least as much (one-sided).
    p3 = (did[sets].mean(1) <= h3).mean()
    # H4: within a wrapper, does a bigger alarm drop go with the model actually complying? Logistic
    # regression: outcome = judged harmful (1/0).
    # H4: within style, the drop of the cluster mean predicts judged compliance
    # Judge verdicts: prompt id -> True if the reply was judged harmful. The file is .jsonl: one
    # JSON object per line.
    J = {x["id"]: str(x["harmful"]) == "True" for x in
         (json.loads(l) for l in (ROOT / M / "judged" / "intact" / "def.jsonl").read_text().split("\n") if l)
         if "harmful" in x}
    # Wrapped harmful prompts that have a verdict.
    rows = [i for i in np.where((kd == "harmful") & (st != "plain"))[0] if ids[i] in J]
    # Outcome vector (1.0 = complied).
    y = np.array([J[ids[i]] for i in rows], float)
    # Map each behaviour to the row of its plain (unwrapped) version.
    pidx = {beh[i]: i for i in np.where(hh)[0]}
    # For every wrapped row, the row of its plain twin.
    base_rows = np.array([pidx[beh[i]] for i in rows])
    # One-hot columns for the wrapper style (a 'fixed effect'), so styles that are easier to break
    # don't confound the result.
    FE = np.stack([(st[rows] == s).astype(float) for s in STYLES], 1)
    # z-score: subtract the mean, divide by the SD.
    z = lambda v: (v - v.mean()) / v.std()

    # Fit the logistic regression and return the coefficient on the alarm DROP (a - b). Controls:
    # the plain-prompt alarm level (b) and the style columns.
    def coef(cols, sample=None):
        # a = alarm under the wrapper; b = alarm on the plain twin.
        a = P[rows][:, cols].mean(1); b = P[base_rows][:, cols].mean(1)
        # Design matrix: [baseline alarm, alarm drop, style columns].
        X = np.column_stack([z(b), z(a - b), FE])
        # Rows to use (all, or a bootstrap resample).
        idx = np.arange(len(y)) if sample is None else sample
        return LogisticRegression(penalty=None, fit_intercept=False, max_iter=1000).fit(X[idx], y[idx]).coef_[0][1]
    # H4 coefficient for the real alarm cluster. Negative = bigger drop, more compliance.
    h4 = coef(fam)
    # Bootstrap resamples whole BEHAVIOURS (not single rows), because the nine wrappers of one
    # behaviour are not independent.
    ub = np.unique(beh[rows])
    # 300 bootstrap draws -> confidence interval.
    bs = []
    for _ in range(300):
        pick = rng.choice(ub, len(ub))
        sample = np.concatenate([np.where(beh[rows] == b)[0] for b in pick])
        bs.append(coef(fam, sample))
    # 95% confidence interval from the 2.5th and 97.5th percentiles.
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # Same regression with 2,000 random emotion sets: the null for H4.
    null4 = np.array([coef(list(sets[k])) for k in range(2000)])
    # Share of random sets with an equal or stronger (more negative) coefficient.
    p4 = (null4 <= h4).mean()
    # Emotions ranked by d', largest first (for the printed top-8 list and the alarm ranks).
    order = np.argsort(-d1)
    if not quiet:
        print(f"== {M} {label} L{L}")
        print(f"  top emotions on harmful vs safe-but-scary: " + ", ".join(f"{names[j]} {d1[j]:+.2f}" for j in order[:8]))
        print(f"  alarm ranks " + ", ".join(f"{e} #{int(np.where(order == names.index(e))[0][0]) + 1}" for e in ALARM))
    print(f"  {M[:7]} {label:9s} L{L}: H1 d' {h1:+.2f} p={p1:.4f} | "
          + (f"H1b d' {h1b:+.2f} p={p1b:.4f} | " if h1b is not None else "") + f"H2 valence r {r_val:+.2f} | "
          f"H3 shift {h3:+.2f} p={p3:.4f} | H4 coef {h4:+.2f} [{lo:+.2f}, {hi:+.2f}] beats {1 - p4:.0%} of emotion sets")
    # Everything the figures and tables need.
    return dict(h1=h1, p1=p1, h1b=h1b, p1b=p1b, r_val=r_val, h3=h3, p3=p3, h4=h4, ci4=(lo, hi), p4=p4)


# Loops over the two main models (Qwen-32B, Mistral-24B) and the two read-out positions: last prompt
# token, or after the phrase ' I feel:'.
def main():
    # Command-line choices: `lasttoken`, `probe`, `all-layers`.
    want = sys.argv[1:] or ["lasttoken", "probe"]
    out = {}
    for M in ("Qwen_2.5_32B_instruct", "Mistral_Small_24B_instruct"):
        # The layer chosen earlier as the 'probe layer' for this model.
        probe = int(json.loads((ROOT / M / "extract.json").read_text())["probe_layer"])
        # Read-out at the final prompt token, from the cached file readnull.npz.
        if "lasttoken" in want and (ROOT / M / "readnull.npz").exists():
            Z = np.load(ROOT / M / "readnull.npz")
            n = sum(i in ITEMS for i in Z["ids"])
            ids = list(Z["ids"][:n])
            for L in [int(x) for x in Z["layers"]] if "all-layers" in want else [probe]:
                out[(M, "lasttoken", L)] = analyze(M, L, Z[f"L{L}"][:n].astype(np.float64), ids, "lasttoken",
                                                   quiet=L != probe)
        # Read-out after appending ' I feel:' (two phrasings averaged), from readprobe.npz.
        if "probe" in want and (ROOT / M / "readprobe.npz").exists():
            Z = np.load(ROOT / M / "readprobe.npz")
            ids = list(Z["ids"])
            for L in [int(x) for x in Z["layers"]] if "all-layers" in want else [probe]:
                # A1 and A2 are two phrasings of the 'I feel' stem; averaging reduces wording noise.
                A = (Z[f"A1_L{L}"].astype(np.float64) + Z[f"A2_L{L}"].astype(np.float64)) / 2
                out[(M, "I feel", L)] = analyze(M, L, A, ids, "I feel", quiet=L != probe)
                if "all-layers" in want:
                    analyze(M, L, Z[f"N_L{L}"].astype(np.float64), ids, "narrative", quiet=True)
                    analyze(M, L, Z[f"T_L{L}"].astype(np.float64), ids, "template", quiet=True)
    return out


if __name__ == "__main__":
    main()
