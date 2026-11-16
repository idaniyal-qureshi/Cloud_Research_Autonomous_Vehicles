"""Python port of the official CAM-model generator (msepulcre/CAM-model, MATLAB).

Base article: R. Molina-Masegosa, M. Sepulcre, J. Gozalvez, F. Berens, V. Martinez,
"Empirical Models for the Realistic Generation of Cooperative Awareness Messages in
Vehicular Networks", IEEE Trans. Veh. Technol., 2020, DOI 10.1109/TVT.2020.2979232.

The MATLAB script generates one long chain with a row search per step. Here many
independent chains are advanced in parallel (vectorised NumPy), which samples the same
mth-order Markov source but runs in seconds on a CPU.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

REPO = os.environ.get("CAM_MODEL_REPO", os.path.join(os.path.dirname(__file__), "..", "..", "ext", "CAM-model"))

SIZES = {"volkswagen": np.array([200, 300, 360, 455]), "renault": np.array([200, 330, 480, 600, 800])}
G = 10  # interval alphabet {100..1000 ms}

# Jitter std (ms) as printed in Table I of the paper.
JITTER_TABLE_I = {
    ("volkswagen", "urban"): 3.235, ("volkswagen", "suburban"): 3.814,
    ("volkswagen", "highway"): 3.444, ("volkswagen", "universal"): 3.553,
    ("renault", "urban"): 2.817, ("renault", "suburban"): 2.769,
    ("renault", "highway"): 2.711, ("renault", "universal"): 2.783,
}
# Jitter std (ms) as coded in jitter_std_ms.m of the official repo (urban/highway swapped).
JITTER_REPO = {
    ("volkswagen", "highway"): 3.235, ("volkswagen", "suburban"): 3.814,
    ("volkswagen", "urban"): 3.444, ("volkswagen", "universal"): 3.553,
    ("renault", "highway"): 2.817, ("renault", "suburban"): 2.769,
    ("renault", "urban"): 2.711, ("renault", "universal"): 2.783,
}

_MODEL_SUFFIX = {"complete": "", "intervals": "_IntervalsOnly", "sizes": "_SizesOnly"}


def _fname(kind, profile, scenario, model, m):
    # load_M_PDF.m uses Windows back-slashes; os.path.join makes it portable.
    tag = f"{profile.capitalize()}{scenario.capitalize()}{_MODEL_SUFFIX[model]}_m{m}.csv"
    folder = "M_matrix" if kind == "M" else "PDF"
    return os.path.join(REPO, folder, f"{kind}_{tag}")


def load(profile, scenario, model="complete", m=1):
    M = np.loadtxt(_fname("M", profile, scenario, model, m), delimiter=",", ndmin=2)
    pdf = np.loadtxt(_fname("PDF", profile, scenario, model, m), delimiter=",", ndmin=2)
    return M, pdf


@dataclass
class MarkovSource:
    m: int
    keys: list            # state id -> tuple of m symbols
    nxt_sym: np.ndarray   # (n_states, K) next symbol (0 = padding)
    cum: np.ndarray       # (n_states, K) cumulative probability (padding = 2)
    nxt_state: np.ndarray # (n_states, K) next state id (-1 = dead end)
    init_states: np.ndarray
    init_cum: np.ndarray

    @classmethod
    def from_files(cls, M, pdf, m):
        rows = {}
        for r in M:
            key = tuple(int(v) for v in r[:m])
            rows.setdefault(key, []).append((int(r[m]), float(r[m + 1])))
        keys = list(rows.keys())
        index = {k: i for i, k in enumerate(keys)}
        K = max(len(v) for v in rows.values())
        n = len(keys)
        nxt_sym = np.zeros((n, K), dtype=np.int64)
        cum = np.full((n, K), 2.0)
        nxt_state = np.full((n, K), -1, dtype=np.int64)
        for k, lst in rows.items():
            i = index[k]
            p = np.array([q for _, q in lst])
            c = np.cumsum(p)
            c[-1] = max(c[-1], 1.0)  # guard against rounding in the published 5-digit probabilities
            for j, (s, _) in enumerate(lst):
                nxt_sym[i, j] = s
                cum[i, j] = c[j]
                nxt_state[i, j] = index.get(k[1:] + (s,), -1)
        # initial m-symbol sequence drawn from the published PDF (as in the MATLAB script)
        init_keys = [tuple(int(v) for v in r[:m]) for r in pdf]
        init_states = np.array([index.get(k, -1) for k in init_keys])
        init_p = pdf[:, m].astype(float)
        ok = init_states >= 0
        init_states, init_p = init_states[ok], init_p[ok]
        init_cum = np.cumsum(init_p / init_p.sum())
        return cls(m, keys, nxt_sym, cum, nxt_state, init_states, init_cum)

    def _draw_init(self, rng, n):
        return self.init_states[np.searchsorted(self.init_cum, rng.random(n))]

    def generate(self, n_total, rng, n_chains=1000):
        """Return array (n_chains, steps) of symbols; dead ends restart from the PDF."""
        steps = int(np.ceil(n_total / n_chains))
        state = self._draw_init(rng, n_chains)
        out = np.empty((n_chains, steps), dtype=np.int64)
        dead = 0
        # the first m symbols of each chain come from the initial sequence
        first = np.array([self.keys[s] for s in state])
        lead = min(self.m, steps)
        out[:, :lead] = first[:, :lead]
        ar = np.arange(n_chains)
        for t in range(lead, steps):
            u = rng.random(n_chains)
            j = (self.cum[state] < u[:, None]).sum(axis=1)
            out[:, t] = self.nxt_sym[state, j]
            ns = self.nxt_state[state, j]
            bad = ns < 0
            if bad.any():
                dead += int(bad.sum())
                ns[bad] = self._draw_init(rng, int(bad.sum()))
            state = ns
        _ = ar
        return out, dead


def decode(symbols, profile, model):
    """Map symbols to (interval_ms, size_bytes) following traces_generation_example.m."""
    S = len(SIZES[profile])
    if model == "complete":
        interval = (np.floor((symbols - 1) / S) + 1) * 100
        size = SIZES[profile][(symbols - 1) % S]
        return interval, size
    if model == "intervals":
        return symbols * 100, None
    return None, SIZES[profile][symbols - 1]


def kl(p, q):
    mask = p > 0
    q = np.where(q > 0, q, 1e-12)
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def distances(p, q):
    d = np.abs(p - q)
    return {"KL": kl(p, q), "TV": 0.5 * d.sum(), "maxabs": d.max(), "meanabs": d.mean()}
