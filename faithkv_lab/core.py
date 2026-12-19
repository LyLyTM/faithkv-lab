"""Toy simulation of faithfulness collapse in cross-model KV sharing (FaithKV).

Model
-----
A small on-device *donor* model has already read a long private history and
shares its KV cache with a stronger *edge* model instead of sending the raw
text (FaithKV, arXiv:2612.28330).  The donor and the edge model live in
different representation bases, so donor KV must be *translated* into the
edge model's KV space before the edge model can attend over it.  The paper's
diagnosis: naive cross-model KV sharing degenerates into a content-insensitive
"soft prompt" -- answers look plausible (the edge model's prior does the work)
but swapping the donor history barely changes the output.  That is
*faithfulness collapse*, and raw accuracy cannot see it; only a counterfactual
donor-swap delta can.

Toy world: hidden states live in R^d.  History tokens are mostly *noise*:
they live near a low-rank topic subspace (shared topic component plus
per-token topic-subspace variation plus a little isotropic jitter).  Buried in
the history is a *needle* fact token, h = ks * key[entity] + vs * code[answer]
(+ a little topic), whose key/value directions lie mostly *outside* the topic
subspace and are rare in any calibration set.  The edge model asks for the
entity, attends over (translated) KV, and decodes the answer from the
attention output against a codebook, with a skewed answer prior added to the
decode logits -- so a collapsed cache still scores the prior's accuracy.

Translators are ridge regressions from donor KV to edge KV fitted on
calibration tokens.  Because calibration variance is dominated by the topic
subspace, MSE-optimal ridge shrinks exactly the rare needle directions:
translated-KV MSE looks fine while the needle's attention logit gap and value
signal are scaled toward zero, attention goes uniform over noise, and the
output becomes the prior guess.  Variants probe the paper's remedies and
neighbours:

- ``native``        edge model's own KV (upper bound)
- ``direct``        donor KV padded into edge space, no translation
- ``softprompt``    one content-independent mean KV vector (collapse limit)
- ``ridge``         plain MSE ridge translator
- ``ridge_norm``    ridge + per-token norm restoration to native K/V norms
- ``anchored``      ridge + remove top native-PC (topic) component + norm restore
- ``contrastive``   ridge with rare/novel calibration tokens upweighted
                    (donor-contrastive analogue: fit the *differences*)
- ``oracle``        population least-squares translator W_e pinv(W_d)

Upload is sparse and low-bit: only m of N tokens are sent, chosen donor-side
by novelty / norm / recency / a query sketch handshake / oracle, quantized to
b bits per coordinate.  Byte cost is m * 2 * donor_dim * b / 8.

Metrics: answer accuracy, counterfactual *flip rate* (swap the needle's
answer in the donor history; does the output follow?), attention mass on the
needle, and translated-KV MSE split by noise vs needle tokens.  A two-hop
variant chains two needle retrievals, so collapse compounds multiplicatively.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------

@dataclass
class World:
    seed: int = 0
    d: int = 24
    donor_dim: int = 16
    n_answers: int = 8
    n_entities: int = 16
    topic_rank: int = 8
    prior_skew: float = 0.55          # pi_a proportional to exp(-skew * rank)
    align_theta: float = 0.0         # donor basis rotation toward edge basis

    rng: np.random.Generator = field(init=False)
    Wk_e: np.ndarray = field(init=False)
    Wv_e: np.ndarray = field(init=False)
    Wk_d: np.ndarray = field(init=False)
    Wv_d: np.ndarray = field(init=False)
    keys: np.ndarray = field(init=False)      # (n_entities, d) unit
    codes: np.ndarray = field(init=False)     # (n_answers, d) unit
    topic_basis: np.ndarray = field(init=False)  # (d, topic_rank) orthonormal
    prior: np.ndarray = field(init=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.rng = rng
        d, m = self.d, self.donor_dim

        def rand_map(rows):
            return rng.standard_normal((rows, d)) / math.sqrt(d)

        self.Wk_e = rand_map(d)
        self.Wv_e = rand_map(d)
        # Donor maps: random basis, optionally rotated toward the edge basis
        # (theta=0 -> unrelated bases; larger theta -> donor rows blend into
        # the corresponding edge rows, i.e. the models happen to align).
        for name, We in (("Wk_d", self.Wk_e), ("Wv_d", self.Wv_e)):
            Wd = rand_map(m)
            if self.align_theta > 0:
                blend = math.sin(min(self.align_theta, math.pi / 2))
                Wd = math.sqrt(1 - blend ** 2) * Wd + blend * We[:m]
            setattr(self, name, Wd)

        def unit_rows(n):
            X = rng.standard_normal((n, d))
            return X / np.linalg.norm(X, axis=1, keepdims=True)

        self.keys = unit_rows(self.n_entities)
        self.codes = unit_rows(self.n_answers)
        Q, _ = np.linalg.qr(rng.standard_normal((d, self.topic_rank)))
        self.topic_basis = Q
        w = np.exp(-self.prior_skew * np.arange(self.n_answers))
        self.prior = w / w.sum()

    # -- token generation ---------------------------------------------------
    def noise_tokens(self, rng, n, topic, topic_scale=1.0, jitter=0.15):
        """n noise hidden states around a shared topic vector."""
        U = self.topic_basis
        Z = rng.standard_normal((n, self.topic_rank)) * topic_scale
        return topic[None, :] + Z @ U.T + jitter * rng.standard_normal((n, self.d))

    def topic_vector(self, rng, scale=1.0):
        return scale * (self.topic_basis @ rng.standard_normal(self.topic_rank))

    def needle_token(self, entity, answer, ks=3.0, vs=3.0, topic=None,
                     topic_frac=0.3, quiet=0.0):
        """Fact token; ``quiet`` shrinks its key/value signal (hard needle)."""
        h = (1.0 - quiet) * (ks * self.keys[entity] + vs * self.codes[answer])
        if topic is not None:
            h = h + topic_frac * topic
        return h

    def history(self, rng, n_tokens, entity, answer, ks=3.0, vs=3.0,
                quiet=0.0, topic_scale=1.0, jitter=0.15, extra_needles=()):
        """Return (H, needle_idx). extra_needles: (entity, answer) pairs whose
        key/code are given as raw vectors via entity=-1 convention handled by
        caller through ``raw_needles`` instead; kept simple here."""
        topic = self.topic_vector(rng)
        H = self.noise_tokens(rng, n_tokens, topic, topic_scale, jitter)
        idx = int(rng.integers(0, n_tokens))
        H[idx] = self.needle_token(entity, answer, ks, vs, topic, quiet=quiet)
        return H, idx, topic

    # -- KV projections -----------------------------------------------------
    def edge_kv(self, H):
        return H @ self.Wk_e.T, H @ self.Wv_e.T

    def donor_kv(self, H):
        return H @ self.Wk_d.T, H @ self.Wv_d.T

    def query(self, entity, ks=3.0, qscale=1.0):
        return qscale * (self.Wk_e @ (ks * self.keys[entity]))

    def decode_codebook(self):
        """Answer codebook in edge V space."""
        return self.codes @ self.Wv_e.T


# --------------------------------------------------------------------------
# Translators donor KV -> edge KV
# --------------------------------------------------------------------------

@dataclass
class Translator:
    mode: str = "ridge"
    Tk: np.ndarray | None = None
    Tv: np.ndarray | None = None
    k_norm: float = 1.0     # native mean K norm (handshake statistic)
    v_norm: float = 1.0
    topic_pc: np.ndarray | None = None   # (d, r) top native K PCs
    mean_k: np.ndarray | None = None
    mean_v: np.ndarray | None = None

    def apply(self, Kd, Vd):
        if self.mode == "softprompt":
            K = np.repeat(self.mean_k[None, :], len(Kd), axis=0)
            V = np.repeat(self.mean_v[None, :], len(Vd), axis=0)
            return K, V
        if self.mode == "direct":
            d = self.mean_k.shape[0]
            K = np.zeros((len(Kd), d)); K[:, :Kd.shape[1]] = Kd[:, :d]
            V = np.zeros((len(Vd), d)); V[:, :Vd.shape[1]] = Vd[:, :d]
            return K, V
        K = Kd @ self.Tk
        V = Vd @ self.Tv
        if self.mode == "anchored" and self.topic_pc is not None:
            K = K - (K @ self.topic_pc) @ self.topic_pc.T
        if self.mode in ("ridge_norm", "anchored", "contrastive_norm"):
            K = _rescale_rows(K, self.k_norm)
            V = _rescale_rows(V, self.v_norm)
        return K, V


def _rescale_rows(X, target):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X * (target / np.maximum(n, 1e-12))


def _ridge(X, Y, lam, w=None):
    n = len(X)
    if w is None:
        w = np.ones(n)
    Xw = X * np.sqrt(w)[:, None]
    Yw = Y * np.sqrt(w)[:, None]
    A = Xw.T @ Xw / n + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, Xw.T @ Yw / n)


def fit_translator(world: World, mode="ridge", n_cal=4000, lam=0.3,
                   needle_frac=0.01, contrast_w=30.0, seed=1234,
                   topic_scale=1.0, jitter=0.15, cal_topic_shift=0.0):
    """Fit a translator on calibration tokens (mostly noise, rare needles)."""
    rng = np.random.default_rng(seed)
    # calibration topics, optionally shifted off the eval topic subspace
    topics = np.stack([world.topic_vector(rng) for _ in range(64)])
    if cal_topic_shift > 0:
        shift = rng.standard_normal(topics.shape)
        shift -= (shift @ world.topic_basis) @ world.topic_basis.T
        topics = topics + cal_topic_shift * shift
    per = max(1, n_cal // 64)
    Hs = [world.noise_tokens(rng, per, topics[i], topic_scale, jitter)
          for i in range(64)]
    H = np.vstack(Hs)
    n_needle = int(round(needle_frac * len(H)))
    if n_needle > 0:
        idx = rng.choice(len(H), n_needle, replace=False)
        for j in idx:
            e = int(rng.integers(0, world.n_entities))
            a = int(rng.integers(0, world.n_answers))
            H[j] = world.needle_token(e, a, topic=topics[j % 64])
    Kd, Vd = world.donor_kv(H)
    Ke, Ve = world.edge_kv(H)

    tr = Translator(mode=mode)
    tr.k_norm = float(np.mean(np.linalg.norm(Ke, axis=1)))
    tr.v_norm = float(np.mean(np.linalg.norm(Ve, axis=1)))
    tr.mean_k = Ke.mean(axis=0)
    tr.mean_v = Ve.mean(axis=0)
    if mode in ("direct", "softprompt"):
        return tr
    if mode == "oracle":
        tr.Tk = np.linalg.pinv(world.Wk_d.T) @ world.Wk_e.T
        tr.Tv = np.linalg.pinv(world.Wv_d.T) @ world.Wv_e.T
        return tr
    w = None
    if mode in ("contrastive", "contrastive_norm"):
        # Upweight calibration tokens that look like facts: large residual
        # outside the topic-subspace bulk in donor space, i.e. fit the
        # differences a donor swap would make, not the bulk.
        nov = residual_novelty(Kd, world.topic_rank)
        nov = nov / (np.median(nov) + 1e-12)
        w = 1.0 + contrast_w * np.maximum(nov - 1.0, 0.0) ** 2
    tr.Tk = _ridge(Kd, Ke, lam, w)
    tr.Tv = _ridge(Vd, Ve, lam, w)
    if mode == "anchored":
        C = np.cov(Ke.T)
        evals, evecs = np.linalg.eigh(C)
        r = world.topic_rank
        tr.topic_pc = evecs[:, -r:]
    return tr


# --------------------------------------------------------------------------
# Upload selection + quantization
# --------------------------------------------------------------------------

def residual_novelty(X, rank):
    """Norm of X's component outside its top-``rank`` principal subspace."""
    Xc = X - X.mean(axis=0)
    if rank <= 0:
        return np.linalg.norm(Xc, axis=1)
    C = np.cov(Xc.T)
    _, evecs = np.linalg.eigh(C)
    U = evecs[:, -rank:]
    R = Xc - (Xc @ U) @ U.T
    return np.linalg.norm(R, axis=1)


def select_tokens(world, H, Kd, m, strategy="novelty", rng=None,
                  entity=None, needle_idx=None):
    n = len(H)
    if m >= n:
        return np.arange(n)
    if strategy == "random":
        return np.sort(rng.choice(n, m, replace=False))
    if strategy == "recent":
        return np.arange(n - m, n)
    if strategy == "oracle":
        rest = [i for i in range(n) if i != needle_idx]
        fill = rng.choice(rest, m - 1, replace=False)
        return np.sort(np.append(fill, needle_idx))
    if strategy == "novelty":
        score = np.linalg.norm(Kd - Kd.mean(axis=0), axis=1)
    elif strategy == "residual":
        score = residual_novelty(Kd, world.topic_rank)
    elif strategy == "norm":
        score = np.linalg.norm(Kd, axis=1)
    elif strategy == "query":
        # asymmetric handshake: edge sends a query sketch in donor space
        q_d = world.Wk_d @ world.keys[entity]
        score = Kd @ q_d
    else:
        raise ValueError(strategy)
    return np.sort(np.argpartition(-score, m)[:m])


def quantize(X, bits, lo=None, hi=None):
    if bits is None or bits >= 32:
        return X.copy()
    if lo is None:
        lo = X.min(axis=0)
        hi = X.max(axis=0)
    levels = 2 ** bits - 1
    scale = np.maximum(hi - lo, 1e-12) / levels
    q = np.round((X - lo) / scale)
    return lo + np.clip(q, 0, levels) * scale


def upload_bytes(m, donor_dim, bits):
    return m * 2 * donor_dim * bits / 8.0


# --------------------------------------------------------------------------
# Retrieval / evaluation
# --------------------------------------------------------------------------

def attend(K, V, q, temp=1.0):
    logits = (K @ q) / temp
    logits = logits - logits.max()
    w = np.exp(logits)
    w /= w.sum()
    return w @ V, w


def decode(world, out, prior_strength=1.0, tau_dec=1.0):
    logits = (world.decode_codebook() @ out) / tau_dec \
        + prior_strength * np.log(world.prior)
    return int(np.argmax(logits))


def _episode_kv(world, translator, H, upload_m=None, bits=None,
                strategy="novelty", rng=None, entity=None, needle_idx=None):
    Kd, Vd = world.donor_kv(H)
    if upload_m is not None and upload_m < len(H):
        sel = select_tokens(world, H, Kd, upload_m, strategy, rng,
                            entity, needle_idx)
        Kd, Vd = Kd[sel], Vd[sel]
    else:
        sel = np.arange(len(H))
    if bits is not None:
        Kd = quantize(Kd, bits)
        Vd = quantize(Vd, bits)
    if translator is None:      # native edge KV of the selected tokens
        K, V = world.edge_kv(H[sel])
    else:
        K, V = translator.apply(Kd, Vd)
    return K, V, sel


def evaluate(world, translator, episodes=200, n_tokens=256, seed=7,
             upload_m=None, bits=None, strategy="novelty", quiet=0.0,
             prior_strength=1.0, temp=1.0, qscale=1.0, topic_scale=1.0,
             jitter=0.15, ks=3.0, vs=3.0):
    """Accuracy + counterfactual flip rate over fresh histories.

    Flip: rebuild the same history with the needle's answer swapped to a'
    (same position/topic/noise) and check the output follows to a'.
    """
    rng = np.random.default_rng(seed)
    acc = flip = mass = kept = stay = 0.0
    for _ in range(episodes):
        entity = int(rng.integers(0, world.n_entities))
        answer = int(rng.choice(world.n_answers, p=world.prior))
        H, idx, topic = world.history(rng, n_tokens, entity, answer,
                                      ks, vs, quiet, topic_scale, jitter)
        q = world.query(entity, ks, qscale)
        K, V, sel = _episode_kv(world, translator, H, upload_m, bits,
                                strategy, rng, entity, idx)
        out, w = attend(K, V, q, temp)
        acc += decode(world, out, prior_strength) == answer
        pos = np.where(sel == idx)[0]
        kept += len(pos) > 0
        mass += float(w[pos[0]]) if len(pos) else 0.0
        # counterfactual donor swap
        p = world.prior.copy(); p[answer] = 0.0; p /= p.sum()
        answer2 = int(rng.choice(world.n_answers, p=p))
        H2 = H.copy()
        H2[idx] = world.needle_token(entity, answer2, ks, vs, topic,
                                     quiet=quiet)
        K2, V2, _ = _episode_kv(world, translator, H2, upload_m, bits,
                                strategy, rng, entity, idx)
        out2, _ = attend(K2, V2, q, temp)
        pred2 = decode(world, out2, prior_strength)
        flip += pred2 == answer2
        stay += pred2 == answer
    n = float(episodes)
    return {"acc": acc / n, "flip": flip / n, "delta": (acc - stay) / n,
            "mass": mass / n,
            "kept": kept / n}


def evaluate_two_hop(world, translator, episodes=200, n_tokens=256, seed=11,
                     prior_strength=1.0, temp=1.0, ks=3.0, vs=3.0,
                     topic_scale=1.0, jitter=0.15):
    """Needle1: entity -> intermediate code j. Needle2: code j -> answer.
    Both needles buried in one history; retrieval chains through the
    decoded intermediate."""
    rng = np.random.default_rng(seed)
    acc = flip = hop1 = 0.0
    # intermediate codebook in V space and as key vectors: reuse codes
    for _ in range(episodes):
        entity = int(rng.integers(0, world.n_entities))
        inter = int(rng.integers(0, world.n_answers))
        answer = int(rng.choice(world.n_answers, p=world.prior))
        topic = world.topic_vector(rng)
        H = world.noise_tokens(rng, n_tokens, topic, topic_scale, jitter)
        i1, i2 = rng.choice(n_tokens, 2, replace=False)
        H[i1] = (ks * world.keys[entity] + vs * world.codes[inter]
                 + 0.3 * topic)
        H[i2] = (ks * world.codes[inter] + vs * world.codes[answer]
                 + 0.3 * topic)
        Kd, Vd = world.donor_kv(H)
        if translator is None:
            K, V = world.edge_kv(H)
        else:
            K, V = translator.apply(Kd, Vd)
        out1, _ = attend(K, V, world.query(entity, ks), temp)
        j = decode(world, out1, prior_strength=0.0)
        hop1 += j == inter
        q2 = world.Wk_e @ (ks * world.codes[j])
        out2, _ = attend(K, V, q2, temp)
        acc += decode(world, out2, prior_strength) == answer
        # swap final answer
        p = world.prior.copy(); p[answer] = 0.0; p /= p.sum()
        answer2 = int(rng.choice(world.n_answers, p=p))
        H2 = H.copy()
        H2[i2] = (ks * world.codes[inter] + vs * world.codes[answer2]
                  + 0.3 * topic)
        Kd2, Vd2 = world.donor_kv(H2)
        if translator is None:
            K2, V2 = world.edge_kv(H2)
        else:
            K2, V2 = translator.apply(Kd2, Vd2)
        out1b, _ = attend(K2, V2, world.query(entity, ks), temp)
        jb = decode(world, out1b, prior_strength=0.0)
        out2b, _ = attend(K2, V2, world.Wk_e @ (ks * world.codes[jb]), temp)
        flip += decode(world, out2b, prior_strength) == answer2
    n = float(episodes)
    return {"acc": acc / n, "flip": flip / n, "hop1": hop1 / n}


def translator_mse(world, translator, n=4000, seed=99, topic_scale=1.0,
                   jitter=0.15):
    """Translated-KV MSE on fresh noise vs needle tokens (relative)."""
    rng = np.random.default_rng(seed)
    topic = world.topic_vector(rng)
    Hn = world.noise_tokens(rng, n, topic, topic_scale, jitter)
    Hf = np.stack([world.needle_token(int(rng.integers(0, world.n_entities)),
                                      int(rng.integers(0, world.n_answers)),
                                      topic=topic)
                   for _ in range(n)])
    out = {}
    for name, H in (("noise", Hn), ("needle", Hf)):
        Kd, Vd = world.donor_kv(H)
        Ke, Ve = world.edge_kv(H)
        K, V = translator.apply(Kd, Vd)
        num = np.mean((K - Ke) ** 2) + np.mean((V - Ve) ** 2)
        den = np.mean(Ke ** 2) + np.mean(Ve ** 2)
        out[name] = float(num / den)
    return out


def exhaustive_subset(world, n_tokens=18, m=4, episodes=60, seed=5,
                      ks=3.0, vs=3.0):
    """Small-N oracle: best upload subset (native KV) vs residual greedy."""
    rng = np.random.default_rng(seed)
    best_acc = greedy_acc = 0.0
    for _ in range(episodes):
        entity = int(rng.integers(0, world.n_entities))
        answer = int(rng.choice(world.n_answers, p=world.prior))
        H, idx, _ = world.history(rng, n_tokens, entity, answer, ks, vs)
        K, V = world.edge_kv(H)
        q = world.query(entity, ks)
        Kd, _ = world.donor_kv(H)
        sel = select_tokens(world, H, Kd, m, "residual", rng, entity, idx)
        out, _ = attend(K[sel], V[sel], q)
        greedy_acc += decode(world, out) == answer
        ok = False
        for combo in itertools.combinations(range(n_tokens), m):
            out, _ = attend(K[list(combo)], V[list(combo)], q)
            if decode(world, out) == answer:
                ok = True
                break
        best_acc += ok
    return {"exhaustive": best_acc / episodes, "greedy": greedy_acc / episodes}
