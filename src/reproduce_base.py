"""Reproduce Table II (and the separate-model numbers) of the base article."""
import json
import os
import time

import numpy as np
import pandas as pd

from cam_model import JITTER_REPO, JITTER_TABLE_I, MarkovSource, SIZES, decode, distances, load

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
N_CAM = int(os.environ.get("N_CAM", 5_000_000))  # paper: 5 million CAMs per scenario and OEM
SEED = int(os.environ.get("SEED", 2020))

# Table II of the paper (D_KL, delta)
PAPER = {
    (1, "volkswagen", "urban"): (2.558e-5, 0.0007), (1, "volkswagen", "suburban"): (8.281e-5, 0.0029),
    (1, "volkswagen", "highway"): (3.522e-5, 0.0013), (1, "volkswagen", "universal"): (4.621e-5, 0.0015),
    (1, "renault", "urban"): (2.388e-4, 0.0018), (1, "renault", "suburban"): (3.145e-4, 0.0014),
    (1, "renault", "highway"): (2.046e-4, 0.0018), (1, "renault", "universal"): (1.603e-4, 0.0015),
    (5, "volkswagen", "urban"): (2.606e-5, 0.0008), (5, "volkswagen", "suburban"): (7.692e-5, 0.0027),
    (5, "volkswagen", "highway"): (4.289e-5, 0.0014), (5, "volkswagen", "universal"): (4.548e-5, 0.0015),
    (5, "renault", "urban"): (2.647e-4, 0.0018), (5, "renault", "suburban"): (3.087e-4, 0.0013),
    (5, "renault", "highway"): (1.687e-4, 0.0017), (5, "renault", "universal"): (1.911e-4, 0.0015),
}


def marginal(sym, n_symbols):
    c = np.bincount(sym.ravel(), minlength=n_symbols + 1)[1:].astype(float)
    return c / c.sum()


def trace_pdf(profile, scenario, model):
    _, pdf = load(profile, scenario, model, 1)
    n = len(SIZES[profile]) * G_ if model == "complete" else (G_ if model == "intervals" else len(SIZES[profile]))
    p = np.zeros(n)
    p[pdf[:, 0].astype(int) - 1] = pdf[:, 1]
    return p / p.sum(), n


G_ = 10


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    t_all = time.time()
    for m in (1, 5):
        for profile in ("volkswagen", "renault"):
            for scenario in ("urban", "suburban", "highway", "universal"):
                t0 = time.time()
                M, pdf = load(profile, scenario, "complete", m)
                src = MarkovSource.from_files(M, pdf, m)
                sym, dead = src.generate(N_CAM, rng)
                P, n = trace_pdf(profile, scenario, "complete")
                Q = marginal(sym, n)
                d = distances(P, Q)
                interval, size = decode(sym, profile, "complete")
                # rate statistics (an addition: not reported in the paper)
                jit = rng.normal(0, JITTER_REPO[(profile, scenario)], interval.size)
                mean_int = float(np.mean(interval))
                rows.append({
                    "m": m, "profile": profile, "scenario": scenario,
                    "paper_KL": PAPER[(m, profile, scenario)][0], "repro_KL": d["KL"],
                    "paper_delta": PAPER[(m, profile, scenario)][1],
                    "repro_TV": d["TV"], "repro_maxabs": d["maxabs"], "repro_meanabs": d["meanabs"],
                    "dead_ends": dead, "n_states": len(src.keys),
                    "mean_interval_ms": mean_int, "cam_rate_hz": 1000.0 / mean_int,
                    "mean_size_B": float(np.mean(size)),
                    "bitrate_Bps": float(np.mean(size)) * 1000.0 / mean_int,
                    "p_interval_100ms": float(np.mean(interval == 100)),
                    "jitter_std_generated": float(np.std(jit)),
                    "jitter_std_tableI": JITTER_TABLE_I[(profile, scenario)],
                    "jitter_std_repo": JITTER_REPO[(profile, scenario)],
                    "runtime_s": time.time() - t0,
                })
                r = rows[-1]
                print(f"m={m} {profile:10s} {scenario:9s} KL paper={r['paper_KL']:.3e} repro={r['repro_KL']:.3e} "
                      f"| delta paper={r['paper_delta']:.4f} TV={r['repro_TV']:.4f} max={r['repro_maxabs']:.4f} "
                      f"| rate={r['cam_rate_hz']:.2f} Hz | {r['runtime_s']:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"repro_table2_seed{SEED}.csv"), index=False)

    # Separate models (VW highway, m=1): sizes-only, intervals-only, and the joint PDF they imply
    sep = {}
    for model in ("sizes", "intervals"):
        M, pdf = load("volkswagen", "highway", model, 1)
        src = MarkovSource.from_files(M, pdf, 1)
        sym, _ = src.generate(N_CAM, rng)
        P, n = trace_pdf("volkswagen", "highway", model)
        Q = marginal(sym, n)
        sep[model] = {"P": P, "Q": Q, **{k: v for k, v in distances(P, Q).items()}}
    Pj, _ = trace_pdf("volkswagen", "highway", "complete")
    # independent combination: symbol = (interval-1)*S + size
    S = 4
    Qj = np.outer(sep["intervals"]["Q"], sep["sizes"]["Q"]).ravel()
    dj = distances(Pj, Qj)
    separate = {
        "sizes_only": {"paper_KL": 5.3192e-6, "paper_delta": 0.001, "repro_KL": sep["sizes"]["KL"],
                        "repro_TV": sep["sizes"]["TV"], "repro_maxabs": sep["sizes"]["maxabs"]},
        "intervals_only": {"paper_KL": 1.5549e-5, "paper_delta": 0.0021, "repro_KL": sep["intervals"]["KL"],
                            "repro_TV": sep["intervals"]["TV"], "repro_maxabs": sep["intervals"]["maxabs"]},
        "joint_from_separate": {"paper_KL": 0.1093, "paper_delta": 0.0485, "repro_KL": dj["KL"],
                                 "repro_TV": dj["TV"], "repro_maxabs": dj["maxabs"]},
        "S": S,
    }
    with open(os.path.join(OUT, f"repro_separate_seed{SEED}.json"), "w") as f:
        json.dump(separate, f, indent=2)
    print(json.dumps(separate, indent=2))
    print(f"total runtime {time.time() - t_all:.1f}s, N_CAM={N_CAM}, seed={SEED}")


if __name__ == "__main__":
    main()
