"""Second revision (R2) analysis: measured-LTE trace replay (M3), NGSIM urban data (M4), ACK-timeout and
look-ahead sensitivity with RTT-aware ACKs (m2). Writes results/tables/R14..R19 CSV files.

Units and intervals
  comma2k19 segments: the drive is the resampling cluster (cluster bootstrap over the 21 drives, comment M1);
  NGSIM: one vehicle track is the unit, bootstrap stratified by site (Peachtree, Lankershim), and the
  "overall" value is the mean of the two site means (each site weighted equally).
  95% percentile bootstrap, 10,000 resamples, seed 0. Paired tests: Wilcoxon signed-rank, Holm-corrected per table
  (on drive means for comma2k19, on vehicle tracks for NGSIM).
  "max" = mean of per-trajectory maxima; "worst" = single largest value over all runs;
  "rec_in" = share of all reconstructed points within 0.1 m (duration-weighted over trajectories).
"""
import os

import numpy as np
import pandas as pd

from analyze_revision import paired

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TAB = os.path.join(RES, "tables")
B = 10_000
M = ["msgs_per_s", "online_p95", "online_max", "offline_rmse", "offline_max", "offline_within_0p1"]


def drive_of(name):
    return name.rsplit("_", 1)[0]


def cluster_ci(v, cl, rng):
    """Mean of v (NaNs dropped) with a cluster bootstrap over the clusters cl."""
    ok = np.isfinite(v)
    v, cl = v[ok], cl[ok]
    u = np.unique(cl)
    s = np.array([v[cl == c].sum() for c in u]); n = np.array([(cl == c).sum() for c in u])
    idx = rng.integers(0, len(u), (B, len(u)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


def strat_ci(v, st, rng):
    """Mean over strata of per-stratum means, bootstrap within strata."""
    ok = np.isfinite(v)
    v, st = v[ok], st[ok]
    out = np.zeros(B); point = []
    for s in np.unique(st):
        g = v[st == s]
        out += g[rng.integers(0, len(g), (B, len(g)))].mean(1)
        point.append(g.mean())
    return float(np.mean(point)), *np.percentile(out / len(point), [2.5, 97.5])


def summary(g, ci):
    r = {"n": g.traj.nunique()}
    rng = np.random.default_rng(0)
    for m in M + ["total_wire_Bps", "downlink_Bps", "online_coverage", "delay_mean", "delay_p95"]:
        if m not in g or g[m].isna().all():
            continue
        r[m], r[m + "_lo"], r[m + "_hi"] = ci(g, m, rng)
    r["worst_live"] = g.online_max.max()
    r["worst_rec"] = g.offline_max.max()
    r["rec_in_pooled"] = (g.offline_within_0p1 * g.duration_s).sum() / g.duration_s.sum()
    r["n_rec_viol"] = int((g.offline_within_0p1 < 1).sum())
    if "delay_max" in g:
        r["delay_worst"] = g.delay_max.max()
        r["n_no_state"] = int((g.online_coverage == 0).sum())
    if "cause_retx" in g:
        r["retx_per_s"] = (g.cause_retx.fillna(0) / g.duration_s).mean()
    return r


def trace():
    d = pd.read_csv(os.path.join(RES, "runs_trace.csv"))
    pb = os.path.join(RES, "runs_trace_b.csv")
    if os.path.exists(pb):
        d = pd.concat([d, pd.read_csv(pb)], ignore_index=True)
    d["drive"] = d.traj.map(drive_of)
    ci = lambda g, m, rng: cluster_ci(g[m].to_numpy(float), g.drive.to_numpy(), rng)
    rows = []
    for (op, s), g in d.groupby(["profile", "sys"], sort=False):
        rows.append(dict(profile=op, sys=s, **summary(g, ci)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "R14_trace_ci.csv"), index=False)
    tests = []
    for op, g in d.groupby("profile", sort=False):
        dm = g.groupby(["sys", "drive"])[["msgs_per_s", "online_p95", "online_max", "offline_rmse"]].mean() \
              .reset_index().rename(columns={"drive": "traj"})
        x = paired(dm, "sys", "A+C+L+R", ["ETSI CAM (DR twin)", "A+C", "A+C+L", "FIX50 (DR twin)"],
                   ["msgs_per_s", "online_p95", "online_max", "offline_rmse"])
        x["profile"] = op
        tests.append(x)
        if "A+C+L+Rb" in set(dm.sys):
            y = paired(dm, "sys", "A+C+L+Rb", ["A+C+L+R", "A+C+L", "ETSI CAM (DR twin)"],
                       ["msgs_per_s", "online_p95", "online_max", "offline_rmse"])
            y["profile"] = op
            tests.append(y)
    pd.concat(tests).to_csv(os.path.join(TAB, "R15_trace_tests.csv"), index=False)


def trace_stats():
    """Capacity statistics of the replayed measured traces (Mahimahi format, ms per 1500-byte opportunity)."""
    mm = os.path.join(os.path.dirname(__file__), "..", "ext", "mahimahi")
    rows = []
    for op in ("Verizon", "TMobile", "ATT"):
        for side in ("up", "down"):
            a = np.loadtxt(os.path.join(mm, f"{op}-LTE-driving.{side}"), dtype=np.int64)
            g = np.diff(np.unique(a))
            rows.append(dict(op=op, side=side, duration_s=a[-1] / 1000, mean_Mbps=len(a) * 1500 * 8 / a[-1] / 1e3,
                             gap_p99_ms=float(np.percentile(g, 99)), gap_max_s=g.max() / 1000,
                             gaps_over_1s=int((g > 1000).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "R20_trace_stats.csv"), index=False)


def ngsim_stats():
    """Pre-processing counts and driving statistics of the NGSIM tracks (recomputed from the raw download)."""
    from trajectories import ngsim_trajectories
    rows = []
    for site in ("peachtree", "lankershim"):
        trs, st = ngsim_trajectories(site)
        v = np.concatenate([t["v"] for t in trs])
        rows.append(dict(site=site, **st, minutes=sum(t["t"][-1] for t in trs) / 60,
                         km=sum(np.hypot(np.diff(t["x"]), np.diff(t["y"])).sum() for t in trs) / 1000,
                         mean_speed=float(v.mean()), stopped_frac=float(np.mean(v < 0.5))))
        del trs
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "R21_ngsim_preprocessing.csv"), index=False)


def urban():
    d = pd.read_csv(os.path.join(RES, "runs_urban.csv"))
    ci = lambda g, m, rng: strat_ci(g[m].to_numpy(float), g.scenario.to_numpy(), rng)
    rows = []
    for lab, g in d.groupby("label", sort=False):
        rows.append(dict(label=lab, site="overall", **summary(g, ci)))
        for site, gg in g.groupby("scenario", sort=False):
            rows.append(dict(label=lab, site=site, **summary(gg, ci)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "R16_urban_ci.csv"), index=False)
    a = paired(d, "label", "A+C+L", ["FIX50 (DR twin)", "FIX1", "ETSI CAM (DR twin)", "Send-on-delta 0.1 m", "A+C"],
               ["msgs_per_s", "online_p95", "offline_rmse"])
    b = paired(d, "label", "A+C+L+R [real]", ["ETSI CAM (DR twin) [real]", "A+C [real]"],
               ["msgs_per_s", "online_p95", "online_max", "offline_rmse"])
    pd.concat([a, b]).to_csv(os.path.join(TAB, "R17_urban_tests.csv"), index=False)
    # trajectory statistics of the NGSIM tracks used
    t = d.drop_duplicates("traj")
    pd.DataFrame([dict(site=s, n=len(g), minutes=g.duration_s.sum() / 60) for s, g in t.groupby("scenario")]) \
        .to_csv(os.path.join(TAB, "R18_urban_tracks.csv"), index=False)


def sens():
    d = pd.read_csv(os.path.join(RES, "runs_sens.csv"))
    d["drive"] = d.traj.map(drive_of)
    ci = lambda g, m, rng: cluster_ci(g[m].to_numpy(float), g.drive.to_numpy(), rng)
    rows = []
    for (sw, v), g in d.groupby(["sweep", "value"], sort=False):
        rows.append(dict(sweep=sw, value=v, **summary(g, ci)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "R19_sens.csv"), index=False)


if __name__ == "__main__":
    for f in (trace_stats, trace, ngsim_stats, urban, sens):
        try:
            f()
            print(f.__name__, "ok")
        except FileNotFoundError as e:
            print(f.__name__, "skipped:", e)
