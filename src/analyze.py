"""Aggregate run CSVs into report tables (results/tables/*.csv|md) and figures (figures/*.png)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables")
FIG = os.path.join(ROOT, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# reference palette (light mode) and text tokens
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})
SCEN = ["highway_cruise", "highway_lanechange", "urban", "real_highway"]
SCEN_NAME = {"highway_cruise": "Highway cruise (synthetic)", "highway_lanechange": "Highway lane changes (synthetic)",
             "urban": "Urban (synthetic)", "real_highway": "Real highway (comma2k19)"}
METRICS = ["msgs_per_s", "payload_Bps", "wire_Bps", "online_rmse", "online_p95", "online_max",
           "offline_rmse", "offline_p95", "offline_max", "offline_within_0p1", "offline_inter_rmse",
           "edge_us_per_tick", "cloud_us_per_tick"]


def load(name):
    return pd.read_csv(os.path.join(RES, f"runs_{name}.csv"))


def per_scenario(df, keys=("label",)):
    """Mean over trajectories (and network seeds) within each scenario."""
    g = df.groupby(list(keys) + ["scenario"], sort=False)[METRICS].mean().reset_index()
    return g


def add_reduction(g, ref_label="FIX50 (ZOH twin)", base=None):
    base = base if base is not None else g[g.label == ref_label].set_index("scenario")["msgs_per_s"]
    g["reduction_vs_50Hz_pct"] = 100 * (1 - g["msgs_per_s"] / g["scenario"].map(base))
    return g


def save(df, name, cols=None, fmt="{:.4g}"):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    d = df[cols] if cols else df
    with open(os.path.join(TAB, f"{name}.md"), "w") as f:
        f.write("| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n")
        for _, r in d.iterrows():
            f.write("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r.values) + " |\n")


# ---------------------------------------------------------------------------------- reproduction
def reproduction():
    s = pd.read_csv(os.path.join(RES, "repro_table2_summary.csv"))
    s["KL_ratio"] = s["KL_mean"] / s["paper_KL"]
    save(s, "T1_reproduction_table2")
    seps = [json.load(open(os.path.join(RES, f))) for f in sorted(os.listdir(RES)) if f.startswith("repro_separate_seed")]
    rows = []
    for k in ("sizes_only", "intervals_only", "joint_from_separate"):
        rows.append(dict(model=k, paper_KL=seps[0][k]["paper_KL"], repro_KL=np.mean([x[k]["repro_KL"] for x in seps]),
                         repro_KL_sd=np.std([x[k]["repro_KL"] for x in seps], ddof=1),
                         paper_delta=seps[0][k]["paper_delta"],
                         repro_delta_max=np.mean([x[k]["repro_maxabs"] for x in seps]),
                         repro_delta_sd=np.std([x[k]["repro_maxabs"] for x in seps], ddof=1)))
    save(pd.DataFrame(rows), "T2_reproduction_separate")

    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    lab = [f"{dict(volkswagen='VW', renault='RN')[p]} {sc[:3]} m{m}" for m, p, sc in zip(s.m, s.profile, s.scenario)]
    x = np.arange(len(s))
    ax.scatter(x, s.paper_KL, s=40, color=C[0], label="Paper (Table II)", zorder=3)
    ax.errorbar(x, s.KL_mean, yerr=s.KL_sd, fmt="o", ms=6, color=C[1], label="Reproduced (5 seeds, mean ± sd)", zorder=3)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("D_KL(P‖Q), log scale"); ax.set_title("Table II: model-vs-trace divergence")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F1_reproduction_kl.png"), dpi=170); plt.close(fig)
    return s


# -------------------------------------------------------------------------------------- main table
def main_table():
    df = load("main")
    g = add_reduction(per_scenario(df))
    order = list(dict.fromkeys(df.label))
    g["label"] = pd.Categorical(g.label, order)
    g = g.sort_values(["scenario", "label"], key=lambda c: c.map({s: i for i, s in enumerate(SCEN)}) if c.name == "scenario" else c)
    save(g, "T3_main_by_scenario")
    # overall (equal weight per scenario)
    o = g.groupby("label", observed=True)[METRICS + ["reduction_vs_50Hz_pct"]].mean().reset_index()
    save(o, "T4_main_overall")
    # spread across the 10 synthetic trajectories (std of per-trajectory means)
    sd = df.groupby(["label", "scenario"], sort=False)[["msgs_per_s", "online_p95", "offline_rmse"]].std().reset_index()
    save(sd, "T3b_main_std")
    # trigger causes of the proposed method
    cause_cols = [c for c in df.columns if c.startswith("cause_")]
    cc = df[df.label == "A+B+C (proposed)"].groupby("scenario")[cause_cols].sum()
    cc = cc.div(cc.sum(axis=1), axis=0).reset_index()
    save(cc, "T5_trigger_causes_proposed")
    cc2 = df[df.label == "ETSI CAM (ZOH twin)"].groupby("scenario")[cause_cols].sum()
    save(cc2.div(cc2.sum(axis=1), axis=0).reset_index(), "T5b_trigger_causes_etsi")

    # Figure: messages/s and online p95 per scenario for key systems
    keys = ["FIX50 (ZOH twin)", "ETSI CAM (ZOH twin)", "ETSI CAM (DR twin)", "B only (MD trigger)",
            "A+B+C (proposed)"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    w = 0.16
    for k, key in enumerate(keys):
        sub = g[g.label == key].set_index("scenario").reindex(SCEN)
        xs = np.arange(len(SCEN)) + (k - 2) * w
        axs[0].bar(xs, sub.msgs_per_s, w * 0.9, color=C[k], label=key)
        axs[1].bar(xs, sub.online_p95, w * 0.9, color=C[k])
    axs[0].set_yscale("log"); axs[0].set_ylabel("messages per second (log)")
    axs[1].set_yscale("log"); axs[1].set_ylabel("real-time twin error p95 [m] (log)")
    axs[1].axhline(0.1, color=INK2, ls="--", lw=1); axs[1].text(3.45, 0.11, "0.1 m", color=INK2, fontsize=8, ha="right")
    for a in axs:
        a.set_xticks(range(len(SCEN))); a.set_xticklabels(["HW cruise", "HW lane chg.", "Urban", "Real HW"])
    axs[0].set_title("Uplink message rate"); axs[1].set_title("Live twin fidelity (LTE latency, 1% loss)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "F3_main_comparison.png"), dpi=170); plt.close(fig)
    return g, o


def ablation():
    df = load("ablation")
    g = per_scenario(df)
    save(g, "T6_ablation_by_scenario")
    o = g.groupby("label", sort=False)[METRICS].mean().reset_index()
    save(o, "T7_ablation_overall")
    return o


def sweeps():
    df = load("sweeps")
    g = df.groupby(["sweep", "value", "scenario"], sort=False)[METRICS].mean().reset_index()
    save(g, "T8_sweeps_by_scenario")
    o = g.groupby(["sweep", "value"], sort=False)[METRICS].mean().reset_index()
    save(o, "T9_sweeps_overall")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True)
    series = [("fixed", "Fixed rate 1–50 Hz", C[0]), ("eps_A", "A+C (DR trigger), ε sweep", C[2]),
              ("eps", "A+B+C (proposed), ε sweep", C[1])]
    for sw, name, col in series:
        s = o[o.sweep == sw].sort_values("msgs_per_s")
        for a, met in zip(axs, ("online_p95", "offline_rmse")):
            a.plot(s.msgs_per_s, s[met], "-o", color=col, ms=5, label=name)
    e = o[o.sweep == "etsi"]
    for a, met in zip(axs, ("online_p95", "offline_rmse")):
        a.scatter(e.msgs_per_s, e[met], marker="D", s=60, color=C[3], zorder=4, label="ETSI CAM rules")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("messages per second (log)")
        a.axhline(0.1, color=INK2, ls="--", lw=1)
    axs[0].set_ylabel("live twin error p95 [m]"); axs[0].set_title("Rate–fidelity: real-time twin")
    axs[1].set_ylabel("reconstruction RMSE [m]"); axs[1].set_title("Rate–fidelity: reconstructed trajectory")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "F4_pareto.png"), dpi=170); plt.close(fig)
    return o


def network():
    df = load("network")
    g = df.groupby(["sys", "net_lat", "net_loss"], sort=False)[METRICS].mean().reset_index()
    save(g, "T10_network")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    for k, sysn in enumerate(["FIX50 (DR twin)", "ETSI CAM (DR twin)", "A+C", "A+B+C (proposed)"]):
        s = g[(g.sys == sysn) & (g.net_lat == "lte")].sort_values("net_loss")
        axs[0].plot(100 * s.net_loss, s.online_p95, "-o", color=C[k], ms=5, label=sysn)
        axs[1].plot(100 * s.net_loss, s.online_max, "-o", color=C[k], ms=5)
    axs[0].set_ylabel("live twin error p95 [m]"); axs[1].set_ylabel("live twin error max [m]")
    for a in axs:
        a.set_xlabel("uplink packet loss [%]"); a.set_yscale("log")
    axs[0].set_title("Robustness to loss (LTE latency)"); axs[1].set_title("Worst case")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FIG, "F5_network.png"), dpi=170); plt.close(fig)
    return g


def example_trace():
    """Error-vs-time on one urban trajectory for three systems (illustration)."""
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from evaluate import evaluate  # noqa
    from telemetry import cloud_online, network as net, quantize, run_edge
    from trajectories import synth_urban
    tr = synth_urban(0)
    fig, ax = plt.subplots(figsize=(10, 3.9))
    from scipy.ndimage import maximum_filter1d
    systems = [("FIX1 (DR twin)", dict(proto="fixed", rate_hz=1), "dr", C[0]),
               ("ETSI CAM (DR twin)", dict(proto="etsi"), "dr", C[2]),
               ("A+B+C (proposed)", dict(proto="dr+md", eps=0.1, dtheta=2.0, da=0.5), "dr", C[1])]
    for name, cfg, est, col in systems:
        idx, _ = run_edge(tr, **cfg)
        msgs = quantize(tr, idx)
        d, ok = net(len(idx), np.random.default_rng(3), "lte", 0.0)
        rx = {k: v[ok] for k, v in msgs.items()}
        ox, oy = cloud_online(tr, rx, rx["t"] + d[ok], est)
        err = maximum_filter1d(np.hypot(ox - tr["x"], oy - tr["y"]), 50)   # worst error in each 1 s window
        ax.plot(tr["t"], err, color=col, lw=1.4, label=f"{name}: {len(idx) / tr['t'][-1]:.2f} msg/s")
    ax.set_yscale("log"); ax.set_ylim(3e-3, 5); ax.axhline(0.1, color=INK2, ls="--", lw=1)
    ax.set_xlabel("time [s]"); ax.set_ylabel("live twin error, 1 s max [m]")
    ax.set_title("Urban trajectory (seed 0): live digital-twin position error, LTE latency")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), fontsize=8.5, ncol=3)
    ax2 = ax.twinx()
    ax2.fill_between(tr["t"], 0, np.abs(tr["steer_deg"]), color=GRID, alpha=0.9, lw=0, zorder=0)
    ax2.set_ylabel("|steering wheel angle| [deg] (grey)", color=INK2); ax2.grid(False)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F6_urban_example.png"), dpi=170); plt.close(fig)


def gap_figure():
    """CAM rate and payload implied by the base article's models (5 seeds)."""
    s = pd.read_csv(os.path.join(RES, "repro_table2_summary.csv"))
    s = s[s.m == 5]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for k, prof in enumerate(["volkswagen", "renault"]):
        sub = s[s.profile == prof].set_index("scenario").reindex(["urban", "suburban", "highway"])
        xs = np.arange(3) + (k - 0.5) * 0.36
        axs[0].bar(xs, sub.rate, 0.34, color=C[k], label=prof.capitalize())
        axs[1].bar(xs, sub.bps, 0.34, color=C[k])
    for a in axs:
        a.set_xticks(range(3)); a.set_xticklabels(["Urban", "Suburban", "Highway"])
    axs[0].set_ylabel("CAMs per second"); axs[0].set_title("ETSI CAM rate (base-paper models)")
    axs[1].set_ylabel("bytes per second"); axs[1].set_title("CAM payload rate")
    axs[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F2_base_cam_rates.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    reproduction(); gap_figure()
    for fn in (main_table, ablation, sweeps, network):
        try:
            fn()
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
    example_trace()
    print("done")


def fleet():
    """Cloud ingest load and cellular volume for a 10,000-vehicle fleet, from measured per-message costs."""
    b = json.load(open(os.path.join(RES, "cloud_bench.json")))
    cpu_us = b["udp"]["server_cpu_us_per_msg"]
    o = pd.read_csv(os.path.join(TAB, "T4_main_overall.csv"))
    rep = pd.read_csv(os.path.join(RES, "repro_table2_summary.csv"))
    cam_bps = rep[rep.m == 5].bps.mean()  # real CAM payload rate implied by the base-paper models
    rows = []
    for lab in ["FIX50 (ZOH twin)", "FIX10", "ETSI CAM (DR twin)", "A+C", "A+B+C (proposed)"]:
        r = o[o.label == lab].iloc[0]
        n = 10_000
        rows.append(dict(system=lab, msgs_per_s_vehicle=r.msgs_per_s, fleet_msgs_per_s=n * r.msgs_per_s,
                         ingest_vcpu=n * r.msgs_per_s * cpu_us * 1e-6,
                         wire_MB_per_vehicle_hour=r.wire_Bps * 3600 / 1e6,
                         fleet_TB_per_month_2h_day=n * r.wire_Bps * 3600 * 2 * 30 / 1e12))
    rows.append(dict(system="ETSI CAM with real CAM sizes (base-paper models)", msgs_per_s_vehicle=rep[rep.m == 5].rate.mean(),
                     fleet_msgs_per_s=10_000 * rep[rep.m == 5].rate.mean(),
                     ingest_vcpu=10_000 * rep[rep.m == 5].rate.mean() * cpu_us * 1e-6,
                     wire_MB_per_vehicle_hour=(cam_bps + 48 * rep[rep.m == 5].rate.mean()) * 3600 / 1e6,
                     fleet_TB_per_month_2h_day=10_000 * (cam_bps + 48 * rep[rep.m == 5].rate.mean()) * 3600 * 60 / 1e12))
    d = pd.DataFrame(rows)
    save(d, "T11_fleet_cloud_load")
    print(d.round(3).to_string())


if __name__ == "__main__":
    fleet()
