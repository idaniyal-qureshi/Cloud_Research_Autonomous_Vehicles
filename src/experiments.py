"""All protocol experiments (main comparison, ablations, sweeps, network robustness).

Usage: python experiments.py [main|ablation|sweeps|network|all]
Writes results/runs_<name>.csv (one row per trajectory x configuration x network seed).
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from evaluate import evaluate
from trajectories import build_suite, comma_more_segments

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
N_SEEDS = int(os.environ.get("N_SEEDS", 10))
REAL_NET_SEEDS = int(os.environ.get("REAL_NET_SEEDS", 10))
N_PROC = int(os.environ.get("N_PROC", 2))   # worker processes; results do not depend on it
NET = dict(latency="lte", loss=0.01)  # default network: LTE-like uplink, 1% loss

_SUITE = None
_WHICH = "synthetic"


def _init(which="synthetic"):
    global _WHICH
    _WHICH = which
    _suite()


def _suite():
    """'synthetic': 30 synthetic trajectories + the original real segment; 'real': all fetched comma2k19 segments."""
    global _SUITE
    if _SUITE is None:
        _SUITE = build_suite(N_SEEDS) if _WHICH == "synthetic" else comma_more_segments()[0]
    return _SUITE


def _units():
    """(trajectory index, network seed) pairs; the single original real segment is repeated over network seeds."""
    units = []
    for i, tr in enumerate(_suite()):
        seeds = range(REAL_NET_SEEDS) if tr["scenario"] == "real_highway" else [0]
        units += [(i, s) for s in seeds]
    return units


def _run(job):
    (i, net_seed), cfg = job
    tr = _suite()[i]
    cfg = dict(cfg)
    label = cfg.pop("label")
    net = dict(NET)
    net.update({k: cfg.pop(k) for k in ("latency", "loss") if k in cfg})
    meta = {k: cfg.pop(k) for k in ("sweep", "value", "net_lat", "net_loss", "sys", "profile") if k in cfg}
    rng = np.random.default_rng(10_000 * net_seed + i + (500_000 if _WHICH == "real" else 0))
    r = evaluate(tr, label=label, rng=rng, **net, **cfg)
    r.update(meta)
    r["net_seed"] = net_seed
    return r


def run(name, configs, which="synthetic"):
    global _WHICH, _SUITE
    t0 = time.time()
    if _WHICH != which:
        _WHICH, _SUITE = which, None
    jobs = [(u, c) for u in _units() for c in configs]
    with Pool(N_PROC, initializer=_init, initargs=(which,)) as p:
        rows = p.map(_run, jobs, chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"runs_{name}.csv"), index=False)
    print(f"{name}: {len(jobs)} runs in {time.time() - t0:.1f}s", flush=True)
    return df


EPS = 0.1  # the fidelity bound targeted in the approved proposal (< 0.1 m)
MD = dict(dtheta=2.0, da=0.5)   # motion-derivative thresholds: 2 deg steering-wheel, 0.5 m/s^2

MAIN = [
    # baselines
    dict(label="FIX50 (ZOH twin)", proto="fixed", rate_hz=50, online_est="zoh", offline="linear"),
    dict(label="FIX50 (DR twin)", proto="fixed", rate_hz=50, online_est="dr", offline="hermite"),
    dict(label="FIX10", proto="fixed", rate_hz=10, online_est="dr", offline="hermite"),
    dict(label="FIX5", proto="fixed", rate_hz=5, online_est="dr", offline="hermite"),
    dict(label="FIX1", proto="fixed", rate_hz=1, online_est="dr", offline="hermite"),
    dict(label="ETSI CAM (ZOH twin)", proto="etsi", online_est="zoh", offline="linear"),
    dict(label="ETSI CAM (DR twin)", proto="etsi", online_est="dr", offline="hermite"),
    dict(label="Send-on-delta 0.1 m", proto="sod", eps=EPS, online_est="zoh", offline="linear"),
    # ablation of the proposed components: A = shared-model DR trigger, B = motion-derivative
    # pre-trigger, C = cloud Hermite reconstruction (without C the cloud log is forward DR)
    dict(label="B only (MD trigger)", proto="md", **MD, online_est="dr", offline="dr"),
    dict(label="A only (DR trigger)", proto="dr", eps=EPS, online_est="dr", offline="dr"),
    dict(label="A+B", proto="dr+md", eps=EPS, **MD, online_est="dr", offline="dr"),
    dict(label="A+C", proto="dr", eps=EPS, online_est="dr", offline="hermite"),
    dict(label="B+C", proto="md", **MD, online_est="dr", offline="hermite"),
    dict(label="A+B+C (proposed)", proto="dr+md", eps=EPS, **MD, online_est="dr", offline="hermite"),
]

ABLATION = (
    [dict(label=f"pred={m}", proto="dr+md", eps=EPS, **MD, model=m, online_est="dr", offline="hermite")
     for m in ("cv", "ctrv", "ctra")]
    + [dict(label=f"recon={r}", proto="dr+md", eps=EPS, **MD, online_est="dr", offline=r)
       for r in ("dr", "linear", "hermite", "blend")]
    + [dict(label=f"tmax={t}", proto="dr+md", eps=EPS, **MD, t_max=t, online_est="dr", offline="hermite")
       for t in (0.5, 1.0, 2.0, 5.0)]
    + [dict(label=f"ideal-net {p}", proto=p, eps=EPS, **MD, latency="ideal", loss=0.0, online_est="dr",
            offline="dr") for p in ("dr", "dr+md", "md")]
)

SWEEPS = (
    [dict(label=f"FIX{r}", proto="fixed", rate_hz=r, online_est="dr", offline="hermite", sweep="fixed", value=r)
     for r in (1, 2, 5, 10, 25, 50)]
    + [dict(label=f"A+B+C eps={e}", proto="dr+md", eps=e, **MD, online_est="dr", offline="hermite",
            sweep="eps", value=e) for e in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)]
    + [dict(label=f"A+C eps={e}", proto="dr", eps=e, online_est="dr", offline="hermite",
            sweep="eps_A", value=e) for e in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)]
    + [dict(label=f"B dtheta={d}", proto="md", dtheta=d, da=0.5, online_est="dr", offline="hermite",
            sweep="dtheta_B", value=d) for d in (0.5, 1.0, 2.0, 4.0, 8.0)]
    + [dict(label=f"A+B dtheta={d}", proto="dr+md", eps=EPS, dtheta=d, da=0.5, online_est="dr",
            offline="hermite", sweep="dtheta_AB", value=d) for d in (0.5, 1.0, 2.0, 4.0, 8.0)]
    + [dict(label="ETSI", proto="etsi", online_est="dr", offline="hermite", sweep="etsi", value=0)]
)

NETWORK = [
    dict(label=f"{name} lat={lat} loss={loss}", latency=lat, loss=loss, net_lat=str(lat), net_loss=loss,
         sys=name, **cfg)
    for lat in ("ideal", "lte", 0.1)
    for loss in (0.0, 0.01, 0.05, 0.10)
    for name, cfg in (
        ("FIX50 (DR twin)", dict(proto="fixed", rate_hz=50, online_est="dr", offline="hermite")),
        ("ETSI CAM (DR twin)", dict(proto="etsi", online_est="dr", offline="hermite")),
        ("A+C", dict(proto="dr", eps=EPS, online_est="dr", offline="hermite")),
        ("A+B+C (proposed)", dict(proto="dr+md", eps=EPS, **MD, online_est="dr", offline="hermite")),
    )
]

# ---------------------------------------------------------------------------------- revision (R1) experiments
LA = 0.08      # delay-aware look-ahead [s]: ~95th percentile of the LTE-like one-way delay (15 ms + 67 ms)
ACK_T = 0.25   # ACK timeout [s]: above the ~0.23 s 99th-percentile round trip of the LTE-like profile
RATE = dict(rate_dtheta=10.0, rate_jerk=2.0)   # true rate trigger: 10 deg/s steering-wheel rate, 2 m/s^3 jerk

# Network profiles (stated assumptions, see telemetry.Channel)
PROFILES = {
    "iid1": dict(delay="lte", loss=("iid", 0.01)),
    "iid5": dict(delay="lte", loss=("iid", 0.05)),
    "iid10": dict(delay="lte", loss=("iid", 0.10)),
    "ge1": dict(delay="lte_corr", loss=("ge", 0.01, 0.3)),
    "ge5": dict(delay="lte_corr", loss=("ge", 0.05, 0.3)),
    "real": dict(delay="lte_corr", loss=("ge", 0.01, 0.3), handover=(40.0, 0.05, 0.5)),
}

SYS2 = {
    "FIX50 (DR twin)": dict(proto="fixed", rate_hz=50, online_est="dr", offline="hermite"),
    "ETSI CAM (DR twin)": dict(proto="etsi", online_est="dr", offline="hermite"),
    "A+B+C": dict(proto="dr+md", eps=EPS, **MD, online_est="dr", offline="hermite"),
    "A+C": dict(proto="dr", eps=EPS, online_est="dr", offline="hermite"),
    "A+C+L": dict(proto="dr", eps=EPS, la=LA, online_est="dr", offline="hermite"),
    "A+C+R": dict(proto="dr", eps=EPS, ack_timeout=ACK_T, online_est="dr", offline="hermite"),
    "A+C+L+R": dict(proto="dr", eps=EPS, la=LA, ack_timeout=ACK_T, online_est="dr", offline="hermite"),
}

NETWORK2 = [dict(label=f"{s} [{p}]", sys=s, profile=p, channel=PROFILES[p], **cfg)
            for p in PROFILES for s, cfg in SYS2.items()]

# Delay-aware look-ahead and rate (derivative) trigger sweeps on the original i.i.d. network model
REVISION = (
    [dict(label=f"A+C+L la={x}", proto="dr", eps=EPS, la=x, online_est="dr", offline="hermite",
          sweep="la", value=x) for x in (0.0, 0.04, 0.08, 0.12, 0.2)]
    + [dict(label=f"A+C+L la={x} ideal", proto="dr", eps=EPS, la=x, latency="ideal", loss=0.0, online_est="dr",
            offline="hermite", sweep="la_ideal", value=x) for x in (0.0, 0.08)]
    + [dict(label=f"Br+C rate={x}", proto="mdr", rate_dtheta=x, rate_jerk=2.0, online_est="dr",
            offline="hermite", sweep="rate_B", value=x) for x in (5.0, 10.0, 20.0, 40.0)]
    + [dict(label=f"A+Br+C rate={x}", proto="dr+mdr", eps=EPS, rate_dtheta=x, rate_jerk=2.0, online_est="dr",
            offline="hermite", sweep="rate_AB", value=x) for x in (5.0, 10.0, 20.0, 40.0)]
    + [dict(label=f"A+Br+C jerk={x}", proto="dr+mdr", eps=EPS, rate_dtheta=10.0, rate_jerk=x, online_est="dr",
            offline="hermite", sweep="jerk_AB", value=x) for x in (1.0, 2.0, 4.0)]
    + [dict(label="Br only ideal", proto="mdr", **RATE, latency="ideal", loss=0.0, online_est="dr", offline="dr",
            sweep="rate_B_ideal", value=10.0)]
)

# Many real comma2k19 segments (comment 4): the main systems plus the revision variants
REAL = [c for c in MAIN if c["label"] in (
    "FIX50 (ZOH twin)", "FIX50 (DR twin)", "FIX1", "ETSI CAM (ZOH twin)", "ETSI CAM (DR twin)",
    "Send-on-delta 0.1 m", "B only (MD trigger)", "A only (DR trigger)", "A+C", "A+B+C (proposed)")] + [
    dict(label="A+C+L", proto="dr", eps=EPS, la=LA, online_est="dr", offline="hermite"),
    dict(label="A+Br+C", proto="dr+mdr", eps=EPS, **RATE, online_est="dr", offline="hermite"),
    dict(label="A+C+L+R [real]", sys="A+C+L+R", profile="real", channel=PROFILES["real"],
         **{k: v for k, v in SYS2["A+C+L+R"].items()}),
    dict(label="ETSI CAM (DR twin) [real]", sys="ETSI CAM (DR twin)", profile="real", channel=PROFILES["real"],
         **SYS2["ETSI CAM (DR twin)"]),
    dict(label="A+C [real]", sys="A+C", profile="real", channel=PROFILES["real"], **SYS2["A+C"]),
]

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, cfgs in (("main", MAIN), ("ablation", ABLATION), ("sweeps", SWEEPS), ("network", NETWORK),
                       ("network2", NETWORK2), ("revision", REVISION)):
        if which in (name, "all", "synthetic"):
            run(name, cfgs)
    if which in ("real", "all"):
        run("real", REAL, which="real")
