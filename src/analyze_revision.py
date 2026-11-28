"""Revision (R1) analysis: per-trajectory statistics, new network profiles, rate trigger, delay-aware trigger,
many real segments, and ground-truth error. Writes results/tables/R*.csv.

Unit of analysis: one trajectory. Runs of the single original real segment over 10 network seeds are first averaged
into one unit, so every unit is an independent trajectory (30 synthetic + 1 real, or N real comma2k19 segments).
Confidence intervals: 95% percentile bootstrap (10,000 resamples, seed 0). For "overall" values the bootstrap
resamples trajectories within each scenario and averages the scenario means (the same weighting as the point
estimate). Paired tests: Wilcoxon signed-rank on per-trajectory values, Holm-corrected within each table.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)
B = 10_000


def per_traj(df, keys):
    num = [c for c in df.columns if df[c].dtype != object and c not in ("net_seed",) and c not in keys]
    return df.groupby(list(keys) + ["scenario", "traj"], sort=False)[num].mean(numeric_only=True).reset_index()


def strat_boot(t, metric, rng):
    """Bootstrap distribution of the mean over scenarios of per-scenario means."""
    groups = [g[metric].to_numpy() for _, g in t.groupby("scenario", sort=False)]
    out = np.zeros(B)
    for g in groups:
        out += g[rng.integers(0, len(g), (B, len(g)))].mean(axis=1)
    return out / len(groups)


def ci_table(t, key, metrics, order=None):
    rows = []
    labels = order or list(dict.fromkeys(t[key]))
    for lab in labels:
        s = t[t[key] == lab]
        if s.empty:
            continue
        r = {key: lab, "n_traj": s.traj.nunique()}
        for m in metrics:
            if m not in s or s[m].isna().all():
                continue
            rng = np.random.default_rng(0)
            point = s.groupby("scenario", sort=False)[m].mean().mean()
            bs = strat_boot(s.dropna(subset=[m]), m, rng)
            r[m] = point
            r[m + "_lo"], r[m + "_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def paired(t, key, ref, others, metrics):
    rows = []
    a = t[t[key] == ref].set_index("traj")
    for o in others:
        b = t[t[key] == o].set_index("traj")
        common = a.index.intersection(b.index)
        for m in metrics:
            x, y = a.loc[common, m].to_numpy(), b.loc[common, m].to_numpy()
            d = x - y
            if np.allclose(d, 0):
                p = 1.0
            else:
                p = wilcoxon(x, y, zero_method="wilcox").pvalue
            rows.append(dict(ref=ref, other=o, metric=m, n=len(common), median_diff=float(np.median(d)),
                             ref_better_frac=float(np.mean(d < 0)), p=float(p)))
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


def main():
    M = ["msgs_per_s", "online_p95", "online_max", "offline_rmse", "offline_max", "offline_within_0p1",
         "offline_inter_rmse"]
    # --- main comparison with CIs and paired tests (synthetic + original real segment, 31 units)
    t = per_traj(pd.read_csv(os.path.join(RES, "runs_main.csv")), ["label"])
    ci_table(t, "label", M + ["online_gt_p95", "offline_gt_rmse", "offline_gt_max"]).to_csv(
        os.path.join(TAB, "R1_main_ci.csv"), index=False)
    paired(t, "label", "A+B+C (proposed)", ["FIX50 (DR twin)", "FIX1", "ETSI CAM (DR twin)", "A+C"],
           ["msgs_per_s", "online_p95", "offline_rmse"]).to_csv(os.path.join(TAB, "R2_main_tests.csv"), index=False)
    # ground truth (synthetic only): error against the noise-free trajectory
    gt = t.dropna(subset=["offline_gt_rmse"])
    gt.groupby("label", sort=False)[["online_rmse", "online_gt_rmse", "online_p95", "online_gt_p95",
                                     "offline_rmse", "offline_gt_rmse", "offline_max", "offline_gt_max",
                                     "offline_within_0p1", "offline_gt_within_0p1"]].mean().reset_index().to_csv(
        os.path.join(TAB, "R3_ground_truth.csv"), index=False)

    # --- network profiles
    n2 = pd.read_csv(os.path.join(RES, "runs_network2.csv"))
    t2 = per_traj(n2, ["sys", "profile"])
    rows = []
    for (s, p), g in t2.groupby(["sys", "profile"], sort=False):
        r = ci_table(g.assign(lab=s), "lab", ["msgs_per_s", "online_p95", "online_max", "offline_rmse",
                                              "offline_within_0p1", "total_wire_Bps", "downlink_Bps"])
        r["profile"] = p
        rows.append(r)
    pd.concat(rows).rename(columns={"lab": "sys"}).to_csv(os.path.join(TAB, "R4_network2_ci.csv"), index=False)
    tests = []
    for p, g in t2.groupby("profile", sort=False):
        d = paired(g, "sys", "A+C+L+R", ["A+C", "A+C+L", "A+C+R", "A+B+C", "ETSI CAM (DR twin)"],
                   ["online_p95", "online_max", "msgs_per_s"])
        d["profile"] = p
        tests.append(d)
    pd.concat(tests).to_csv(os.path.join(TAB, "R5_network2_tests.csv"), index=False)

    # --- delay-aware look-ahead and rate trigger sweeps
    rv = per_traj(pd.read_csv(os.path.join(RES, "runs_revision.csv")), ["sweep", "value"])
    agg = []
    for (sw, v), g in rv.groupby(["sweep", "value"], sort=False):
        point = {m: g.groupby("scenario")[m].mean().mean() for m in M}
        agg.append(dict(sweep=sw, value=v, **point))
    pd.DataFrame(agg).to_csv(os.path.join(TAB, "R6_revision_sweeps.csv"), index=False)

    # --- many real segments
    p = os.path.join(RES, "runs_real.csv")
    if os.path.exists(p):
        rl = per_traj(pd.read_csv(p), ["label"])
        rl["scenario_all"] = "real_all"
        per_s = rl.groupby(["label", "scenario"], sort=False)[M].mean().reset_index()
        cnt = rl.groupby("scenario").traj.nunique().rename("n_traj").reset_index()
        per_s.merge(cnt, on="scenario").to_csv(os.path.join(TAB, "R7_real_by_class.csv"), index=False)
        pooled = rl.assign(scenario="all")
        ci_table(pooled, "label", M).to_csv(os.path.join(TAB, "R8_real_pooled_ci.csv"), index=False)
        paired(pooled, "label", "A+C+L", ["FIX50 (DR twin)", "FIX1", "ETSI CAM (DR twin)", "A+C", "A+B+C (proposed)",
                                          "A+Br+C"],
               ["msgs_per_s", "online_p95", "offline_rmse"]).to_csv(os.path.join(TAB, "R9_real_tests.csv"), index=False)
    print("revision tables written")


if __name__ == "__main__":
    main()
