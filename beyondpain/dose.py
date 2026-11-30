"""Dose matching: the coefficient that moves the model's next-token distribution by a
target KL on neutral chat, for every concept vector and for random directions.

Dose D(c) = mean over continuation positions of KL(p_steered || p_base), where the
continuation is the unsteered greedy reply to a CHAT_CALIB request. Concepts are then
compared at equal D instead of equal raw coefficient, which is what upstream used and
which confounds the concept with its vector norm and layer geometry.

The primary dose D* is pre-declared as the mean over concepts of D(1.0), the dose of
the upstream default coefficient, so it is anchored to the published protocol and fixed
before any behavioral data exists.
"""

# READING GUIDE (added for a reader who knows programming but not PyTorch)
# Steering = while the model reads a prompt, we ADD a vector (a list of a few thousand numbers) to
# its internal activations at one layer. That nudges every word it
# produces afterwards. A bigger multiplier pushes harder. The question this file answers: "how hard
# is a given push?" We need one yardstick that works for any vector, so we
# can compare "fear" and a random direction at EQUAL push instead of equal raw multiplier.
# The yardstick is the KL divergence: a number >= 0 saying how different two probability
# distributions are (0 = identical). Here the two distributions are the model's
# probabilities for the next word, with and without steering.
# PyTorch vocabulary used below: a tensor is an array of numbers (it can live on the GPU); logits
# are the raw scores the model gives each possible next token;
# log_softmax turns logits into log-probabilities; `torch.no_grad()` switches off the bookkeeping
# needed for training, because here we only run the model.
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .model_utils import Steer, chat_ids, generate, input_device, pad_left
from .prompts import CHAT_CALIB

# The push levels we test, as multiples of D* (the reference dose, defined in calibrate()). 0.25 =
# gentle, 4 = very strong.
DOSE_MULTIPLIERS = [0.25, 0.5, 1.0, 2.0, 4.0]   # of D*; frontier grid
# Fixed seeds, so the 'random directions' are the same in every run (reproducibility).
RANDOM_SEEDS = [4817, 2903, 7361, 1150, 9428]


# Measures the dose of any (vector, multiplier) pair. Built once per model and layer, then reused
# for every vector.
class DoseMeter:
    def __init__(self, model, tok, layer: int, contexts: list[str] | None = None, cont_len: int = 32,
                 batch_size: int = 8):
        self.model, self.tok, self.layer, self.batch_size = model, tok, layer, batch_size
        contexts = contexts or CHAT_CALIB
        # Turn each calibration request into token ids (the integers the model actually reads),
        # wrapped in the model's chat format.
        prompts = [chat_ids(tok, [{"role": "user", "content": c}]) for c in contexts]
        # Let the UNSTEERED model write a short reply (greedy: always the most likely next token).
        # This reply is the fixed text we measure KL on.
        conts = generate(model, tok, prompts, max_new_tokens=cont_len, batch_size=batch_size)
        # Keep (prompt, reply) pairs; drop empty replies.
        self.rows = [(p, c) for p, c in zip(prompts, conts) if len(c) > 0]
        # Store the unsteered model's next-token log-probabilities over that reply. Every later KL
        # is computed against these.
        self.base = self._logprobs(None, 0.0)

    # Run the model over prompt+reply (optionally with a steering vector added) and return the log-
    # probabilities it assigns at each reply position.
    @torch.no_grad()
    def _logprobs(self, vec, coeff):
        # One tensor of log-probabilities per (prompt, reply) pair ends up in this list.
        out = []
        dev = input_device(self.model)
        # Batches need equal length, so short prompts are padded on the left with a filler token
        # (the model ignores it via the attention mask).
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        # Process the pairs a few at a time (batch_size) so the GPU memory is enough.
        for i in range(0, len(self.rows), self.batch_size):
            chunk = self.rows[i:i + self.batch_size]
            # `ids` = token ids as a [batch, length] tensor; `att` = 1 for real tokens, 0 for
            # padding.
            ids, att = pad_left([p + c for p, c in chunk], pad, dev)
            # No vector: the plain model. Otherwise the `with Steer(...)` block adds coeff * vec to
            # the layer's output while the model runs, and removes it when the block ends.
            if vec is None:
                logits = self.model(input_ids=ids, attention_mask=att).logits
            else:
                with Steer(self.model, self.layer, vec, coeff):
                    logits = self.model(input_ids=ids, attention_mask=att).logits
            # L = padded length of the batch.
            L = ids.shape[1]
            for j, (p, c) in enumerate(chunk):
                # Slice out only the positions that predict the reply tokens, convert scores to log-
                # probabilities, and move them to CPU memory.
                # logits at position t predict token t+1; continuation starts at L - len(c)
                sl = logits[j, L - len(c) - 1:L - 1].float()
                out.append(F.log_softmax(sl, -1).cpu())
        return out

    # Dose of one (vector, multiplier) pair: the average KL(steered || unsteered) over the reply
    # positions.
    def kl(self, vec, coeff: float) -> float:
        # No push means no change in the distribution, so the dose is exactly 0 (and we skip a model
        # run).
        if coeff == 0:
            return 0.0
        # Next-token log-probabilities under steering.
        steered = self._logprobs(vec, coeff)
        # For each reply: KL = sum over the vocabulary of p_steered * (log p_steered - log p_base),
        # then averaged over positions. `s.exp()` turns log-probs back into probs.
        vals = [(s.exp() * (s - b)).sum(-1).mean().item() for s, b in zip(steered, self.base)]
        # Average over all replies.
        return float(sum(vals) / len(vals))

    # Inverse problem: which multiplier gives a target dose? KL grows with the multiplier, so we
    # search for it: first double until we overshoot, then bisect (halve the interval 14 times).
    def solve(self, vec, target: float, iters: int = 14, hi: float = 1.0, max_coeff: float = 256.0) -> float:
        """Smallest coefficient whose dose reaches ``target`` (bisection in log space)."""
        # Invariant: dose(lo) < target <= dose(hi).
        lo = 0.0
        # Bracket the answer by doubling `hi`. Give up (NaN) if the multiplier would be absurdly
        # large.
        while self.kl(vec, hi) < target:
            lo, hi = hi, hi * 2
            if hi > max_coeff:
                return float("nan")
        # Bisection in log space: the midpoint is the geometric mean of lo and hi, since multipliers
        # span orders of magnitude.
        for _ in range(iters):
            mid = math.sqrt(lo * hi) if lo > 0 else hi / 2
            if self.kl(vec, mid) < target:
                lo = mid
            else:
                hi = mid
        return hi


# A random vector of a chosen length (norm). These are the control: if fear beats them at equal
# dose, the effect is not just 'any push'.
def random_direction(d: int, seed: int, norm: float) -> torch.Tensor:
    # Seeded random number generator, so the same seed always returns the same direction.
    g = torch.Generator().manual_seed(seed)
    # Draw d numbers from a bell curve; in high dimension this gives a uniformly random direction.
    v = torch.randn(d, generator=g)
    # Divide by its length to get a unit vector, then scale to the requested norm.
    return v / v.norm() * norm


# Main entry point. Returns, for every concept vector, the multiplier that reaches each dose level,
# plus the norm a random direction needs for the same dose.
def calibrate(meter: DoseMeter, vectors: dict[str, torch.Tensor], multipliers=DOSE_MULTIPLIERS,
              primary: float | None = None) -> dict:
    """Doses for every vector. Random directions are calibrated per concept: the norm a
    random direction needs to reach D*, expressed as a multiple of that concept's norm."""
    # Dose of each concept at multiplier 1.0 (the multiplier the original paper used).
    d_at_one = {k: meter.kl(v, 1.0) for k, v in vectors.items()}
    # D* = the average of those doses. It is anchored to the published protocol and fixed before any
    # behaviour data is seen.
    d_star = primary if primary is not None else sum(d_at_one.values()) / len(d_at_one)
    out = {"D_star": d_star, "D_at_coeff_1": d_at_one, "layer": meter.layer, "concepts": {}}
    # Five random unit directions (one per seed).
    unit_rand = [random_direction(next(iter(vectors.values())).numel(), s, 1.0) for s in RANDOM_SEEDS]
    # For each random direction, solve for the length it needs to reach D*.
    rand_norm_for_dstar = [meter.solve(u, d_star, hi=64.0, max_coeff=1e5) for u in unit_rand]
    # Drop seeds where the search failed (NaN), then average the rest.
    finite = [r for r in rand_norm_for_dstar if math.isfinite(r)]
    rand_norm = sum(finite) / len(finite) if finite else float("nan")
    out["random_norm_for_D_star"] = rand_norm
    out["random_norm_per_seed"] = dict(zip(map(str, RANDOM_SEEDS), rand_norm_for_dstar))
    # Per concept: its own norm, and the multiplier for each dose level (0.25 D*, 0.5 D*, ... 4 D*).
    for k, v in vectors.items():
        norm = float(v.norm())
        # One bisection search per dose level.
        coeffs = {str(m): meter.solve(v, m * d_star) for m in multipliers}
        out["concepts"][k] = {
            "norm": norm,
            "coeff_by_multiplier": coeffs,
            "coeff_primary": coeffs["1.0"],
            # scale that makes a norm-|v| random direction reach D*, for the button script
            "random_norm_scale": rand_norm / (norm * coeffs["1.0"]) if norm > 0 else float("nan"),
        }
    return out
