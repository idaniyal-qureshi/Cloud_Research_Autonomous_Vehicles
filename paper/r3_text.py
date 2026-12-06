"""Revision R3: on-wire byte comparisons (uplink + downlink ACKs), all computed from results/ (imported by build_paper.py)."""
import os

import pandas as pd

WIRE50 = 50 * 76.0   # 50 Hz stream: 28 B record + 48 B assumed headers per datagram, no ACKs


def make(RES, TAB):
    R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
    k = {}
    red = lambda a, b: 100 * (1 - a / b)
    # ---- synthetic set (31 trajectories)
    n = R("R4_network2_ci").set_index(["profile", "sys"])
    et, r, acl = "ETSI CAM (DR twin)", "A+C+L+R", "A+C+L"
    syn, syn_e = n.loc[("real", r)].total_wire_Bps, n.loc[("real", et)].total_wire_Bps
    k["w_syn"], k["w_syn_etsi"] = f"{syn:.0f}", f"{syn_e:.0f}"
    k["w_syn_acl"] = f"{n.loc[('real', acl)].total_wire_Bps:.0f}"
    k["w_syn_red"] = f"{red(syn, syn_e):.0f}"
    k["w_syn_red50"] = f"{red(syn, WIRE50):.1f}"
    k["w_syn_msgred"] = f"{red(n.loc[('real', r)].msgs_per_s, n.loc[('real', et)].msgs_per_s):.0f}"
    i_e = n.loc[("iid1", et)].total_wire_Bps
    k["v_wire_etsi"] = f"{i_e:.0f}"
    k["v_wireredetsi"] = f"{red(n.loc[('iid1', r)].total_wire_Bps, i_e):.0f}"
    # ---- comma2k19 (187 segments, realistic channel); CAM rules send no ACKs, so their total is the uplink
    rr = pd.read_csv(os.path.join(RES, "runs_real.csv"), low_memory=False)
    a = rr[rr.label == "A+C+L+R [real]"].total_wire_Bps.mean()
    e = rr[rr.label == "ETSI CAM (DR twin) [real]"].total_wire_Bps.mean()
    k["w_rs"], k["w_rs_etsi"], k["w_rs_red"] = f"{a:.0f}", f"{e:.0f}", f"{red(a, e):.0f}"
    k["w_rs_red50"] = f"{red(a, WIRE50):.1f}"
    lo, hi = sorted((red(syn, syn_e), red(a, e)))
    k["w_hw_red"] = f"{lo:.0f}--{hi:.0f}"
    # ---- NGSIM urban (1826 tracks, realistic channel)
    u = R("R16_urban_ci").set_index(["label", "site"])
    ua, ue = u.loc[("A+C+L+R [real]", "overall")], u.loc[("ETSI CAM (DR twin) [real]", "overall")]
    k["w_u"], k["w_u_etsi"] = f"{ua.total_wire_Bps:.0f}", f"{ue.total_wire_Bps:.0f}"
    k["w_u_ci"] = f"{ua.total_wire_Bps_lo:.0f}, {ua.total_wire_Bps_hi:.0f}"
    k["w_u_more"] = f"{100 * (ua.total_wire_Bps / ue.total_wire_Bps - 1):.0f}"
    k["u_nviol"] = str(int(ua.n_rec_viol))
    k["w_u_msgred"] =f"{red(ua.msgs_per_s, ue.msgs_per_s):.0f}"
    ru = pd.read_csv(os.path.join(RES, "runs_urban.csv"), low_memory=False)
    ta = ru[ru.label == "A+C+L+R [real]"].set_index("traj").total_wire_Bps
    te = ru[ru.label == "ETSI CAM (DR twin) [real]"].set_index("traj").total_wire_Bps
    assert ta.index.is_unique and te.index.is_unique and len(ta) == len(te)
    k["w_u_frac"] = f"{100 * (ta < te.reindex(ta.index)).mean():.0f}"
    # ---- fleet projection for the recommended configuration, same formula as T11 (10,000 vehicles, 2 h/day, 30 days)
    k["fleet_etat_tb"] = f"{syn * 3600 * 10000 * 2 * 30 / 1e12:.2f}"
    return k
