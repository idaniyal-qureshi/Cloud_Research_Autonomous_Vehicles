"""Revision R2 text blocks and in-text numbers, all computed from results/tables (imported by build_paper.py)."""
import os

import pandas as pd


def make(TAB):
    R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
    k = {}
    # ---- M1: drive-level statistics
    d = R("R10_real_drive_ci").set_index("label")
    r = d.loc["A+C+L+R [real]"]
    k["m1_rate_ci"] = f"{r.msgs_per_s_lo:.3f}, {r.msgs_per_s_hi:.3f}"
    k["m1_rate_segci"] = f"{r.msgs_per_s_seg_lo:.3f}, {r.msgs_per_s_seg_hi:.3f}"
    k["m1_max_ci"] = f"{r.online_max_lo:.3f}, {r.online_max_hi:.3f}"
    k["m1_max_segci"] = f"{r.online_max_seg_lo:.3f}, {r.online_max_seg_hi:.3f}"
    k["rs_rate_ci"] = f"{r.msgs_per_s_lo:.2f}--{r.msgs_per_s_hi:.2f}"     # drive-level CI replaces segment CI
    k["rs_max_ci"] = f"{r.online_max_lo:.3f}--{r.online_max_hi:.3f}"
    t = R("R11_real_drive_tests")
    e = t[(t.other == "ETSI CAM (DR twin) [real]") & (t.metric == "online_max")].iloc[0]
    k["m1_p_etsimax"] = f"{e.p_holm:.2f}"
    k["m1_frac_etsimax"] = f"{100 * e.ref_better_frac:.0f}"
    t2 = R("R12_real_drive_tests_iid")
    k["m1_p_lac"] = f"{t2[(t2.other == 'A+C') & (t2.metric == 'offline_rmse')].iloc[0].p_holm:.3f}"
    # ---- M3: trace statistics
    ts = R("R20_trace_stats").set_index(["op", "side"])
    k["tr_gap_v"] = f"{ts.loc[('Verizon', 'up')].gap_max_s:.1f}"
    k["tr_gap_a"] = f"{ts.loc[('ATT', 'up')].gap_max_s:.1f}"
    return k


def trace_text(TAB):
    R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
    tr = R("R14_trace_ci").set_index(["profile", "sys"])
    ts = R("R20_trace_stats").set_index(["op", "side"])
    te = R("R15_trace_tests")
    g = lambda op, s: tr.loc[(op, s)]
    T, V, A = "TMobile", "Verizon", "ATT"
    ac, acl, r, rb, et, f50 = "A+C", "A+C+L", "A+C+L+R", "A+C+L+Rb", "ETSI CAM (DR twin)", "FIX50 (DR twin)"
    p = lambda ref, oth, m, op: te[(te.ref == ref) & (te.other == oth) & (te.metric == m) & (te.profile == op)].iloc[0]
    nostate = int(g(A, acl).n_no_state)
    rec_worst = max(tr.xs(s, level="sys").worst_rec.max() for s in (ac, acl, r, rb))
    return rf"""\subsection{{Replay of measured LTE traces}}\label{{sec:trace}}
Table~\ref{{tab:real}}(c) gives the trace replay on the comma2k19 segments. On T-Mobile (uplink {ts.loc[(T, 'up')].mean_Mbps:.1f}\,Mbit/s on average, longest gap {ts.loc[(T, 'up')].gap_max_s:.2f}\,s; mean one-way delay of A+C+L's messages {1000 * g(T, acl).delay_mean:.0f}\,ms) the results resemble those under the modelled channels: A+C+L has a live p95 of {g(T, acl).online_p95:.3f}\,m and a mean per-segment maximum of {g(T, acl).online_max:.3f}\,m at {g(T, acl).msgs_per_s:.2f} msg/s (CAM rules: {g(T, et).msgs_per_s:.2f} msg/s, p95 {g(T, et).online_p95:.3f}\,m). The Verizon and AT\&T traces contain uplink outages of up to {ts.loc[(V, 'up')].gap_max_s:.1f} and {ts.loc[(A, 'up')].gap_max_s:.1f}\,s, during which nothing reaches the cloud; every protocol's live error then grows to metres (live p95 of A+C+L {g(V, acl).online_p95:.2f} and {g(A, acl).online_p95:.1f}\,m, of the CAM rules {g(V, et).online_p95:.2f} and {g(A, et).online_p95:.1f}\,m), and in {nostate} AT\&T segments no message arrived at all. These errors describe the outages, not the triggers.

Two effects depend on the protocol. (i)~Sending less helps on constrained links: the 50\,Hz stream queues behind capacity dips (mean delay {g(V, f50).delay_mean:.2f}\,s on Verizon vs.\ {g(V, acl).delay_mean:.2f}\,s for A+C+L), so its live twin is worse (mean maximum {g(V, f50).online_max:.1f} vs.\ {g(V, acl).online_max:.1f}\,m); with a dropping instead of an unbounded queue it would lose messages instead. (ii)~The fixed 250\,ms ACK timeout is counterproductive in long outages: the edge keeps re-sending into the queue ({g(A, r).retx_per_s:.2f} retransmissions/s on AT\&T), raising the rate to {g(A, r).msgs_per_s:.2f} msg/s and the live maximum above A+C+L's. Exponential backoff of the timeout (doubled after each unacknowledged retransmission, at most 2\,s; R$_b$) largely removes this penalty ({g(V, rb).online_max:.2f} vs.\ {g(V, r).online_max:.2f}\,m on Verizon, $p_{{\text{{Holm}}}}={p(rb, r, 'online_max', V).p_holm:.3f}$), but R$_b$ is no better than A+C+L on any trace, because the replay has no packet loss for R to repair. Reconstruction is unaffected: every reconstructed point of the event-triggered variants is within 0.1\,m on all three traces (worst {rec_worst:.3f}\,m). The traces thus confirm the modelled results on a good link and show that outages dominate the live error on poorer links; they do not validate the protocol on a live network."""


def sens_text(TAB):
    R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
    s = R("R19_sens").set_index(["sweep", "value"])
    a = lambda v: s.loc[("ack", v)]; l = lambda v: s.loc[("la", v)]
    base = a(0.25); nr = s.loc[("ack_norrt", 0.25)]; bo = s.loc[("ack_backoff", 0.25)]
    return rf"""\emph{{Thresholds of L and R.}} $\ell=80$\,ms and $T_{{\mathrm{{ack}}}}=250$\,ms come from the assumed delay distribution and apply to it only; another cellular environment needs them set from its own delays. Sweeping them on the @@rs_n@@ real segments (realistic channel, late ACKs counted as missing) shows trade-offs rather than optima: from $\ell=0$ to 0.2\,s the mean per-segment live maximum falls from {l(0.0).online_max:.3f} to {l(0.2).online_max:.3f}\,m while the rate rises from {l(0.0).msgs_per_s:.2f} to {l(0.2).msgs_per_s:.2f} msg/s; from $T_{{\mathrm{{ack}}}}=0.15$ to 1\,s the maximum rises from {a(0.15).online_max:.3f} to {a(1.0).online_max:.3f}\,m as retransmissions fall from {a(0.15).retx_per_s:.2f} to {a(1.0).retx_per_s:.2f}/s, and timeouts of 0.4\,s or more let reconstructed points exceed 0.1\,m (worst {max(a(0.4).worst_rec, a(0.6).worst_rec, a(1.0).worst_rec):.3f}\,m). Backoff does not help under this burst-loss channel ({bo.online_max:.3f}\,m [{bo.online_max_lo:.3f}, {bo.online_max_hi:.3f}] vs.\ {base.online_max:.3f} [{base.online_max_lo:.3f}, {base.online_max_hi:.3f}]), so no fixed ACK policy is best on every channel."""


def run_counts(RES):
    n = lambda f: len(pd.read_csv(os.path.join(RES, f), usecols=["label"]))
    k = dict(n_trace=n("runs_trace.csv") + n("runs_trace_b.csv"), n_sens=n("runs_sens.csv"), n_urban=n("runs_urban.csv"))
    k["n_total"] = 6640 + 2805 + k["n_trace"] + k["n_sens"] + k["n_urban"]
    return {a: f"{b:,}".replace(",", "{,}") for a, b in k.items()}


def urban_keys(TAB):
    R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
    st = R("R21_ngsim_preprocessing").set_index("site")
    u = R("R16_urban_ci").set_index(["label", "site"])
    tr = R("R14_trace_ci").set_index(["profile", "sys"])
    s = R("R19_sens").set_index(["sweep", "value"])
    w = st.minutes
    k = dict(u_n=str(int(st.used.sum())), u_np=str(int(st.loc["peachtree"].used)), u_nl=str(int(st.loc["lankershim"].used)),
             u_min=f"{st.minutes.sum():,.0f}".replace(",", "{,}"), u_km=f"{st.km.sum():.0f}",
             u_v=f"{(st.mean_speed * w).sum() / w.sum():.1f}", u_stop=f"{100 * (st.stopped_frac * w).sum() / w.sum():.0f}",
             u_amb=f"{int(st.ambiguous.sum())} tracks", u_impl=f"{int(st.implausible.sum())} tracks")
    o = lambda lab: u.loc[(lab, "overall")]
    k["u_rate"] = f"{o('A+C+L').msgs_per_s:.2f}"
    k["u_etsi"] = f"{o('ETSI CAM (DR twin)').msgs_per_s:.2f}"
    k["u_redetsi"] = f"{100 * (1 - o('A+C+L').msgs_per_s / o('ETSI CAM (DR twin)').msgs_per_s):.0f}"
    k["u_rec_in"] = f"{100 * o('A+C+L+R [real]').rec_in_pooled:.2f}"
    k["u_worst_rec"] = f"{o('A+C+L+R [real]').worst_rec:.2f}"
    # trace keys used in the response
    g = lambda op, sy: tr.loc[(op, sy)]
    k["tr_t_acl_p95"] = f"{g('TMobile', 'A+C+L').online_p95:.3f}"
    k["tr_t_acl_max"] = f"{g('TMobile', 'A+C+L').online_max:.3f}"
    k["tr_t_acl_rate"] = f"{g('TMobile', 'A+C+L').msgs_per_s:.2f}"
    k["tr_t_etsi_rate"] = f"{g('TMobile', 'ETSI CAM (DR twin)').msgs_per_s:.2f}"
    # sensitivity keys used in the response
    k["sens_la0_max"], k["sens_la2_max"] = f"{s.loc[('la', 0.0)].online_max:.3f}", f"{s.loc[('la', 0.2)].online_max:.3f}"
    k["sens_la0_rate"], k["sens_la2_rate"] = f"{s.loc[('la', 0.0)].msgs_per_s:.2f}", f"{s.loc[('la', 0.2)].msgs_per_s:.2f}"
    k["sens_a15_max"], k["sens_a1_max"] = f"{s.loc[('ack', 0.15)].online_max:.3f}", f"{s.loc[('ack', 1.0)].online_max:.3f}"
    k["sens_worst_rec"] = f"{max(s.loc[('ack', v)].worst_rec for v in (0.4, 0.6, 1.0)):.3f}"
    k["u_summary"] = urban_summary(TAB)
    return k


def _urban_numbers(TAB):
    R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
    u = R("R16_urban_ci").set_index(["label", "site"])
    te = R("R17_urban_tests")
    o = lambda lab: u.loc[(lab, "overall")]
    p = lambda ref, oth, m: te[(te.ref == ref) & (te.other == oth) & (te.metric == m)].iloc[0]
    return u, o, p


def urban_summary(TAB):
    u, o, p = _urban_numbers(TAB)
    acl, et, ac, f1, sod = "A+C+L", "ETSI CAM (DR twin)", "A+C", "FIX1", "Send-on-delta 0.1 m"
    rr, er = "A+C+L+R [real]", "ETSI CAM (DR twin) [real]"
    return (rf"A+C+L sends {o(acl).msgs_per_s:.2f} msg/s, against {o(et).msgs_per_s:.2f} for the CAM rules "
            rf"({100 * (1 - o(acl).msgs_per_s / o(et).msgs_per_s):.0f}\% fewer, fewer in every track) and 50 for the 50\,Hz stream. "
            rf"The saving against the CAM rules is smaller than on highways ({100 * (1 - o(acl).msgs_per_s / o(et).msgs_per_s):.0f}\% vs.\ about 75\%), "
            rf"because slow urban traffic fires the 4\,m rule less often. Under the realistic channel, ETAT-DT has a lower live worst case "
            rf"than the CAM rules (mean per-track maximum {o(rr).online_max:.3f} vs.\ {o(er).online_max:.3f}\,m, lower in "
            rf"{100 * p(rr, er, 'online_max').ref_better_frac:.0f}\% of tracks) at {o(rr).msgs_per_s:.2f} vs.\ {o(er).msgs_per_s:.2f} msg/s. "
            rf"Reconstruction, however, is less accurate than on highways: {100 * o(rr).rec_in_pooled:.2f}\% of points are within 0.1\,m, "
            rf"but {int(o(rr).n_rec_viol)} of the {int(o(rr).n)} tracks contain points above it (worst {o(rr).worst_rec:.2f}\,m). "
            rf"We report this as an empirical limitation in urban stop-and-go traffic.")


def urban_text(TAB):
    u, o, p = _urban_numbers(TAB)
    acl, et, ac, f1, f50, sod = "A+C+L", "ETSI CAM (DR twin)", "A+C", "FIX1", "FIX50 (DR twin)", "Send-on-delta 0.1 m"
    rr, er = "A+C+L+R [real]", "ETSI CAM (DR twin) [real]"
    return rf"""\subsection{{Urban driving (NGSIM)}}\label{{sec:urban}}
On the @@u_n@@ NGSIM tracks (Table~\ref{{tab:real}}(b); stopped @@u_stop@@\% of the time), A+C+L sends {o(acl).msgs_per_s:.2f} msg/s [{o(acl).msgs_per_s_lo:.2f}, {o(acl).msgs_per_s_hi:.2f}], fewer than the CAM rules ({o(et).msgs_per_s:.2f}) in every track; the saving, {100 * (1 - o(acl).msgs_per_s / o(et).msgs_per_s):.0f}\%, is smaller than on highways because at low speed the 4\,m rule fires less often. A+C+L's live p95 ({o(acl).online_p95:.3f}\,m) is similar to the CAM rules' ({o(et).online_p95:.3f}\,m) and far below 1\,Hz streaming ({o(f1).online_p95:.3f}\,m). Under the realistic channel ETAT-DT has a lower live worst case than the CAM rules in {100 * p(rr, er, 'online_max').ref_better_frac:.0f}\% of tracks (mean per-track maximum {o(rr).online_max:.3f} vs.\ {o(er).online_max:.3f}\,m, $p_{{\text{{Holm}}}}<10^{{-4}}$) with {100 * (1 - o(rr).msgs_per_s / o(er).msgs_per_s):.0f}\% fewer messages; its single worst live error is {o(rr).worst_live:.1f}\,m. In bytes the comparison reverses: with one 56\,B ACK per 76\,B message, ETAT-DT's on-wire total is @@w_u@@\,B/s [@@w_u_ci@@] against @@w_u_etsi@@ for the CAM rules, @@w_u_more@@\% more, and lower in only @@w_u_frac@@\% of tracks; A+C+L, without ACKs, stays {100 * (1 - o(acl).msgs_per_s / o(et).msgs_per_s):.0f}\% below. These intervals and tests describe two sites only.

Reconstruction differs most from the highway results: {100 * o(rr).rec_in_pooled:.2f}\% of ETAT-DT's reconstructed points are within 0.1\,m, but {int(o(rr).n_rec_viol)} of the {int(o(rr).n)} tracks contain points above it (worst {o(rr).worst_rec:.2f}\,m; A+C+L, i.i.d.\ channel: {int(o(acl).n_rec_viol)} tracks, worst {o(acl).worst_rec:.2f}\,m; 1\,Hz: {int(o(f1).n_rec_viol)} tracks; 50\,Hz: none). A likely reason is that Hermite curves between messages about a second apart follow the sharp speed changes of stop-and-go traffic less well than highway motion. At these sites the 0.1\,m target is therefore met for almost all reconstructed points but not for all tracks; errors are relative to the smoothed video track."""
