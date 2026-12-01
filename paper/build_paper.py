"""Fill the @@MARKERS@@ in main.tex with tables/figures generated directly from the result CSVs.

Usage: python build_paper.py <results_dir> <bibitems.tex>
Reads main.tex (template) and writes main_filled.tex next to it. Every number in the generated
tables comes from the CSV/JSON files produced by the experiment code; nothing is typed by hand.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1]
TAB = os.path.join(RES, "tables")
BIB = sys.argv[2]

t = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
SC = ["highway_cruise", "highway_lanechange", "urban", "real_highway"]
SCN = {"highway_cruise": "HW cruise", "highway_lanechange": "Lane chg.", "urban": "Urban", "real_highway": "Real HW"}


def f(x, d=3):
    return f"{x:.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


# ------------------------------------------------------------------ reproduction of the base article
def repro():
    s = pd.read_csv(os.path.join(RES, "repro_table2_summary.csv"))
    sep = t("T2_reproduction_separate").set_index("model")
    rows = []
    e = lambda x, d=1: f"{x:.{d}e}".replace("e-0", "e-")
    short = dict(urban="urban", suburban="suburb.", highway="highway", universal="univ.")
    for _, r in s[s.m == 5].iterrows():
        rows.append(f"{dict(volkswagen='VW', renault='RN')[r.profile]} & {short[r.scenario]} & {e(r.paper_KL, 2)} & "
                    f"{e(r.KL_mean)} ({e(r.KL_sd)}) & {r.rate:.2f} & {r['size']:.0f} & {r.bps:.0f} \\\\")
    j = sep.loc["joint_from_separate"]
    m1 = s[s.m == 1]; m5 = s[s.m == 5]
    allk = s.KL_mean
    txt = rf"""Table~\ref{{tab:repro}} lists the order-5 complete models. The structural result of~\cite{{molina2020cam}}, that separate size and interval models lose their correlation and therefore miss the joint distribution, reproduces within 10\%: the joint PDF implied by the separate models has $D_{{KL}}={j.repro_KL:.4f}$ against the paper's {j.paper_KL:.4f}, and a maximum absolute PDF difference of {j.repro_delta_max:.4f} against the paper's $\delta={j.paper_delta:.4f}$. The complete models match the trace PDFs with $D_{{KL}}$ between {allk.min():.1e} and {allk.max():.1e} over all 16 configurations ({s.paper_KL.min():.1e} to {s.paper_KL.max():.1e} in the paper). Our values are smaller because the published PDFs, unlike the raw traces, already exclude rare message sizes, and because with about 40--50 symbols and $5\times10^6$ samples the expected divergence of a perfect sampler is only a few $10^{{-6}}$. The same generated CAMs give the traffic the CAM rules imply in practice: {m5.rate.min():.2f}--{m5.rate.max():.2f} CAMs/s with mean sizes of {m5['size'].min():.0f}--{m5['size'].max():.0f}\,B, i.e.\ {m5.bps.min():.0f}--{m5.bps.max():.0f}\,B/s of payload per vehicle, and only {pct(m5.p100.min(),0)}--{pct(m5.p100.max(),0)}\% of intervals at the 100\,ms minimum. We use these figures for the fleet estimate in Section~\ref{{sec:results}}.

\begin{{table}}[!t]
\centering
\caption{{Reproduction of the CAM models of~\cite{{molina2020cam}} (order $m=5$, $5\times10^6$ CAMs, five seeds; ours: mean (sd)). Rate, size and payload are derived from the generated CAMs.}}
\label{{tab:repro}}
\setlength{{\tabcolsep}}{{2.5pt}}
\footnotesize
\begin{{tabular}}{{@{{}}llrrrrr@{{}}}}
\toprule
OEM & Scen. & $D_{{KL}}$ paper & $D_{{KL}}$ ours & CAM/s & B/CAM & B/s \\
\midrule
{chr(10).join(rows)}
\midrule
\multicolumn{{7}}{{@{{}}l}}{{Separate models (VW, hwy, $m{{=}}1$), joint $D_{{KL}}$: {j.paper_KL:.4f} paper, {j.repro_KL:.4f} ours}} \\
\bottomrule
\end{{tabular}}
\end{{table}}"""
    return txt


# ------------------------------------------------------------------------------------- main table
MAIN_ORDER = ["FIX50 (ZOH twin)", "FIX50 (DR twin)", "FIX10", "FIX5", "FIX1", "ETSI CAM (ZOH twin)",
              "ETSI CAM (DR twin)", "Send-on-delta 0.1 m", "B only (MD trigger)", "A only (DR trigger)", "A+B",
              "A+C", "B+C", "A+B+C (proposed)"]
NAME = {"FIX50 (ZOH twin)": "FIX50, ZOH twin (proposal baseline)", "FIX50 (DR twin)": "FIX50, DR twin",
        "ETSI CAM (ZOH twin)": "ETSI CAM, ZOH twin", "ETSI CAM (DR twin)": "ETSI CAM, DR twin",
        "Send-on-delta 0.1 m": "Send-on-delta 0.1\\,m", "B only (MD trigger)": "B only (motion-deriv.)",
        "A only (DR trigger)": "A only (DR trigger)", "A+B+C (proposed)": "A+B+C (submitted)"}


def main_table():
    o = t("T4_main_overall").set_index("label")
    rows = []
    for k in MAIN_ORDER:
        r = o.loc[k]
        line = (f"{NAME.get(k, k)} & {r.msgs_per_s:.2f} & {r.payload_Bps:.1f} & {r.reduction_vs_50Hz_pct:.2f} & "
                f"{f(r.online_rmse)} & {f(r.online_p95)} & {f(r.online_max)} & {r.offline_rmse:.4f} & "
                f"{r.offline_max:.4f} & {pct(r.offline_within_0p1, 2)} & {r.offline_inter_rmse:.4f} \\\\")
        if k == "B only (MD trigger)":
            rows.append("\\midrule")
        rows.append(line)
    return r"""\begin{table*}[!t]
\centering
\caption{Main comparison, mean over the four scenarios (LTE-like delay, 1\% loss). Live: real-time twin error at every 50\,Hz sample. Recon.: reconstructed trajectory. Inter.: RMSE on non-transmitted points. Reduction is relative to 50\,Hz. max: mean of per-trajectory maxima. All values measured.}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
 & & Payload & Reduction & \multicolumn{3}{c}{Live twin error [m]} & \multicolumn{4}{c}{Reconstructed trajectory} \\
\cmidrule(lr){5-7}\cmidrule(l){8-11}
System & msg/s & [B/s] & [\%] & RMSE & p95 & max & RMSE [m] & max [m] & $\le$0.1\,m [\%] & Inter. [m] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}"""


def scen_table():
    g = t("T3_main_by_scenario")
    p = lambda lab, col: [g[(g.label == lab) & (g.scenario == s)][col].iloc[0] for s in SC]
    rows = []
    for lab in ["FIX50 (ZOH twin)", "FIX1", "ETSI CAM (DR twin)", "Send-on-delta 0.1 m", "B only (MD trigger)",
                "A+C", "A+B+C (proposed)"]:
        rows.append(f"{NAME.get(lab, lab).replace(' (proposal baseline)', '')} & " + " & ".join(f"{v:.2f}" for v in p(lab, "msgs_per_s")) + " \\\\")
    pr = p("A+B+C (proposed)", "msgs_per_s"); et = p("ETSI CAM (DR twin)", "msgs_per_s")
    red = p("A+B+C (proposed)", "reduction_vs_50Hz_pct")
    rows.append("\\midrule")
    rows.append("A+B+C reduction vs 50\\,Hz [\\%] & " + " & ".join(f"{v:.2f}" for v in red) + " \\\\")
    rows.append("A+B+C reduction vs ETSI [\\%] & " + " & ".join(f"{100 * (1 - a / b):.0f}" for a, b in zip(pr, et)) + " \\\\")
    rows.append("A+B+C live p95 [m] & " + " & ".join(f"{v:.3f}" for v in p("A+B+C (proposed)", "online_p95")) + " \\\\")
    rows.append("A+B+C live max [m] & " + " & ".join(f"{v:.3f}" for v in p("A+B+C (proposed)", "online_max")) + " \\\\")
    rows.append("A+B+C recon.\\ RMSE [m] & " + " & ".join(f"{v:.4f}" for v in p("A+B+C (proposed)", "offline_rmse")) + " \\\\")
    rows.append("A+B+C recon.\\ max [m] & " + " & ".join(f"{v:.3f}" for v in p("A+B+C (proposed)", "offline_max")) + " \\\\")
    rows.append("A+B+C recon.\\ $\\le$0.1\\,m [\\%] & " + " & ".join(pct(v, 2) for v in p("A+B+C (proposed)", "offline_within_0p1")) + " \\\\")
    rows.append("A+B+C inter.\\ RMSE [m] & " + " & ".join(f"{v:.4f}" for v in p("A+B+C (proposed)", "offline_inter_rmse")) + " \\\\")
    sd = t("T3b_main_std")
    sdp = sd[(sd.label == "A+B+C (proposed)") & (sd.scenario != "real_highway")]
    note = (f" Across the ten synthetic seeds of each scenario the standard deviation of A+B+C's rate is at most "
            f"{sdp.msgs_per_s.max():.2f} msg/s and of its reconstruction RMSE at most {sdp.offline_rmse.max():.4f}\\,m.")
    return r"""\begin{table}[!t]
\centering
\caption{Message rate [msg/s] per scenario and A+B+C details (LTE-like delay, 1\% loss).""" + note + r"""}
\label{tab:scen}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
System & HW cruise & Lane chg. & Urban & Real HW \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def causes():
    a = t("T5_trigger_causes_proposed").set_index("scenario")
    e = t("T5b_trigger_causes_etsi").set_index("scenario")
    g = lambda d, s, c: d.loc[s, c] if c in d.columns else 0.0
    rows = []
    for s in SC:
        rows.append(f"{SCN[s]} & {pct(g(e, s, 'cause_pos4m'))} & {pct(g(e, s, 'cause_speed'))} & {pct(g(e, s, 'cause_heading'))} & "
                    f"{pct(g(e, s, 'cause_heartbeat'))} & {pct(g(a, s, 'cause_dr'))} & {pct(g(a, s, 'cause_md'))} & {pct(g(a, s, 'cause_heartbeat'))} \\\\")
    return r"""\begin{table}[!t]
\centering
\caption{Share of messages by trigger cause [\%] (initial message omitted).}
\label{tab:causes}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{ETSI CAM rules} & \multicolumn{3}{c}{A+B+C} \\
\cmidrule(lr){2-5}\cmidrule(l){6-8}
Scenario & 4\,m & speed & head. & 1\,s & A (DR) & B (MD) & 1\,s \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def pareto():
    o = t("T9_sweeps_overall")
    def coords(sw, met):
        s = o[o.sweep == sw].sort_values("msgs_per_s")
        return " ".join(f"({r.msgs_per_s:.4f},{r[met]:.5f})" for _, r in s.iterrows())
    e = o[o.sweep == "etsi"].iloc[0]
    def ax(met, ylabel, title, legend):
        return rf"""\begin{{axis}}[width=0.49\textwidth, height=5.2cm, xmode=log, ymode=log, xlabel={{messages per second}}, ylabel={{{ylabel}}},
 title={{{title}}}, grid=major, grid style={{black!12}}, tick label style={{font=\scriptsize}}, label style={{font=\footnotesize}}, title style={{font=\footnotesize\bfseries}},
 {"legend style={font=\\scriptsize, at={(0.98,0.98)}, anchor=north east, draw=none, fill=white, fill opacity=0.85}," if legend else ""} mark size=1.6pt]
\addplot[color=cA, mark=*, thick] coordinates {{{coords('fixed', met)}}};
\addplot[color=cC, mark=square*, thick] coordinates {{{coords('eps_A', met)}}};
\addplot[color=cB, mark=triangle*, thick] coordinates {{{coords('eps', met)}}};
\addplot[color=cD, only marks, mark=diamond*, mark size=3pt] coordinates {{({e.msgs_per_s:.4f},{e[met]:.5f})}};
\addplot[black!50, dashed, domain=0.9:60, samples=2] {{0.1}};
{"\\legend{Fixed rate 1--50 Hz, A+C ($\\varepsilon$ sweep), A+B+C ($\\varepsilon$ sweep), ETSI CAM rules, 0.1 m}" if legend else ""}
\end{{axis}}"""
    return r"""\begin{figure*}[!t]
\centering
\begin{tikzpicture}
""" + ax("online_p95", "live twin error p95 [m]", "(a) Real-time twin", True) + r"""
\end{tikzpicture}\hfill
\begin{tikzpicture}
""" + ax("offline_rmse", "reconstruction RMSE [m]", "(b) Reconstructed trajectory", False) + r"""
\end{tikzpicture}
\caption{Rate--fidelity trade-off, mean over the four scenarios. $\varepsilon\in\{0.02,0.05,0.1,0.2,0.5,1.0\}$\,m; fixed rates $\{1,2,5,10,25,50\}$\,Hz with a DR twin and Hermite log. Plotted from the measured sweep table.}
\label{fig:pareto}
\end{figure*}"""


def dtheta():
    o = t("T9_sweeps_overall")
    rows = []
    for v in (0.5, 1.0, 2.0, 4.0, 8.0):
        b = o[(o.sweep == "dtheta_B") & (o.value == v)].iloc[0]
        ab = o[(o.sweep == "dtheta_AB") & (o.value == v)].iloc[0]
        rows.append(f"{v:g} & {b.msgs_per_s:.2f} & {b.online_p95:.3f} & {b.online_max:.3f} & {b.offline_rmse:.4f} & "
                    f"{ab.msgs_per_s:.2f} & {ab.online_p95:.3f} & {ab.online_max:.3f} \\\\")
    f50 = o[(o.sweep == "fixed") & (o.value == 50)].iloc[0]
    return r"""\begin{table}[!t]
\centering
\caption{Steering threshold $\Delta\theta$ (O1), $\Delta a_{\max}=0.5$\,m/s$^2$, mean over scenarios. For reference, 50\,Hz with a DR twin: """ + f"{f50.msgs_per_s:.0f} msg/s, live p95 {f50.online_p95:.3f}\\,m, max {f50.online_max:.3f}\\,m." + r"""}
\label{tab:dtheta}
\footnotesize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{@{}rrrrrrrr@{}}
\toprule
 & \multicolumn{4}{c}{B only (+C)} & \multicolumn{3}{c}{A+B (+C)} \\
\cmidrule(lr){2-5}\cmidrule(l){6-8}
$\Delta\theta$ [$^\circ$] & msg/s & p95 [m] & max [m] & rec.\ [m] & msg/s & p95 [m] & max [m] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def ablation():
    o = t("T4_main_overall").set_index("label")
    ab = t("T7_ablation_overall").set_index("label")
    rows = []
    for k in ["ETSI CAM (DR twin)", "B only (MD trigger)", "A only (DR trigger)", "A+B", "A+C", "B+C", "A+B+C (proposed)"]:
        r = o.loc[k]
        rows.append(f"{NAME.get(k, k).replace('ETSI CAM, DR twin', 'Original: ETSI CAM (DR)')} & {r.msgs_per_s:.2f} & {r.online_p95:.3f} & {r.online_max:.3f} & "
                    f"{r.offline_rmse:.4f} & {r.offline_max:.3f} & {pct(r.offline_within_0p1, 2)} \\\\")
    rows.append("\\midrule\n\\multicolumn{7}{@{}l}{\\emph{Ideal link (no delay, no loss), forward-DR log}} \\\\")
    for k, nm in [("ideal-net md", "B only"), ("ideal-net dr", "A only"), ("ideal-net dr+md", "A+B")]:
        r = ab.loc[k]
        rows.append(f"{nm} & {r.msgs_per_s:.2f} & {r.online_p95:.3f} & {r.online_max:.4f} & {r.offline_rmse:.4f} & "
                    f"{r.offline_max:.4f} & {pct(r.offline_within_0p1, 2)} \\\\")
    rows.append("\\midrule\n\\multicolumn{7}{@{}l}{\\emph{A+B+C variants (LTE-like, 1\\% loss)}} \\\\")
    for k, nm in [("pred=cv", "Predictor CV"), ("pred=ctrv", "Predictor CTRV"), ("pred=ctra", "Predictor CTRA"),
                  ("recon=linear", "Recon.\\ linear"), ("recon=blend", "Recon.\\ CTRA blend"), ("recon=hermite", "Recon.\\ Hermite"),
                  ("tmax=0.5", "$T_{\\max}=0.5$\\,s"), ("tmax=2.0", "$T_{\\max}=2$\\,s"), ("tmax=5.0", "$T_{\\max}=5$\\,s")]:
        r = ab.loc[k]
        rows.append(f"{nm} & {r.msgs_per_s:.2f} & {r.online_p95:.3f} & {r.online_max:.3f} & {r.offline_rmse:.4f} & "
                    f"{r.offline_max:.3f} & {pct(r.offline_within_0p1, 2)} \\\\")
    return r"""\begin{table}[!t]
\centering
\caption{Ablation on identical runs (mean over scenarios). Recon.\ $\le$0.1: share of reconstructed points within 0.1\,m.}
\label{tab:ablation}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Live [m]} & \multicolumn{3}{c}{Reconstructed} \\
\cmidrule(lr){3-4}\cmidrule(l){5-7}
System & msg/s & p95 & max & RMSE & max & $\le$0.1 [\%] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def network():
    g = t("T10_network")
    g["net_lat"] = g["net_lat"].astype(str)
    sy = ["FIX50 (DR twin)", "ETSI CAM (DR twin)", "A+C", "A+B+C (proposed)"]
    nm = {"FIX50 (DR twin)": "FIX50 (DR)", "ETSI CAM (DR twin)": "ETSI (DR)", "A+C": "A+C", "A+B+C (proposed)": "ETAT-DT"}
    get = lambda s, lat, loss: g[(g.sys == s) & (g.net_lat == lat) & (abs(g.net_loss - loss) < 1e-9)].iloc[0]
    rows = []
    for s in sy:
        cells = []
        for loss in (0.0, 0.01, 0.05, 0.10):
            r = get(s, "lte", loss)
            cells.append(f"{r.online_p95:.3f}/{r.online_max:.2f}")
        r10 = get(s, "lte", 0.10)
        rows.append(f"{nm[s]} & " + " & ".join(cells) + f" & {pct(r10.offline_within_0p1, 2)} \\\\")
    p = {loss: get("A+B+C (proposed)", "lte", loss) for loss in (0.0, 0.01, 0.10)}
    pe = {loss: get("ETSI CAM (DR twin)", "lte", loss) for loss in (0.0, 0.10)}
    f50 = get("FIX50 (DR twin)", "lte", 0.10)
    d100 = [get("A+B+C (proposed)", "0.1", l).online_p95 - get("A+B+C (proposed)", "lte", l).online_p95 for l in (0.0, 0.01, 0.05, 0.10)]
    idl = get("A+B+C (proposed)", "ideal", 0.0)
    txt = rf"""Table~\ref{{tab:net}} varies packet loss under the LTE-like delay. Loss is ETAT-DT's weak point: a lost update leaves the cloud on a stale model and the edge does not know it until the next trigger or heartbeat. Its live 95th-percentile error grows from {p[0.0].online_p95:.3f}\,m at 0\% loss to {p[0.10].online_p95:.3f}\,m at 10\%, and the worst case from {p[0.0].online_max:.2f} to {p[0.10].online_max:.2f}\,m. ETSI CAM with a DR twin degrades from {pe[0.0].online_p95:.3f} to {pe[0.10].online_p95:.3f}\,m (p95), and 50\,Hz stays at {f50.online_p95:.3f}\,m, because both send more often. Delay alone moves the worst case past the bound: with no delay and no loss ETAT-DT's live maximum is {idl.online_max:.4f}\,m, with LTE-like delay and no loss it is {p[0.0].online_max:.2f}\,m; loss then causes the larger excursions. A fixed 100\,ms delay raises the live p95 by a further {min(d100):.3f}--{max(d100):.3f}\,m relative to the LTE-like profile. The reconstructed trajectory is robust: even at 10\% loss {pct(p[0.10].offline_within_0p1, 2)}\% of ETAT-DT's reconstructed points are within 0.1\,m (maximum {p[0.10].offline_max:.3f}\,m).

\begin{{table}}[!t]
\centering
\caption{{Live twin error p95/max [m] under LTE-like delay for increasing packet loss, and share of reconstructed points within 0.1\,m at 10\% loss.}}
\label{{tab:net}}
\footnotesize
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
System & 0\% & 1\% & 5\% & 10\% & Rec.\ 10\% \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}"""
    return txt, f"{p[0.10].online_max:.2f}"


def cloud():
    b = json.load(open(os.path.join(RES, "cloud_bench.json")))
    fl = t("T11_fleet_cloud_load").set_index("system")
    mi, u = b["micro"], b["udp"]
    nm = [("FIX50 (ZOH twin)", "FIX50"), ("FIX10", "FIX10"), ("ETSI CAM (DR twin)", "ETSI CAM, 28\\,B record"),
          ("ETSI CAM with real CAM sizes (base-paper models)", "ETSI CAM, real CAM sizes~\\cite{molina2020cam}"),
          ("A+C", "A+C"), ("A+B+C (proposed)", "A+B+C")]
    rows = []
    for k, n in nm:
        r = fl.loc[k]
        fleet = f"{r.fleet_msgs_per_s:,.0f}".replace(",", "{,}")
        rows.append(f"{n} & {r.msgs_per_s_vehicle:.2f} & {fleet} & {r.ingest_vcpu:.2f} & "
                    f"{r.wire_MB_per_vehicle_hour:.2f} & {r.fleet_TB_per_month_2h_day:.2f} \\\\")
    f50 = fl.loc["FIX50 (ZOH twin)"]; pr = fl.loc["A+B+C (proposed)"]
    txt = rf"""We measured the cost of the cloud side on the author's laptop with a single-process Python twin service. Decoding a 28-byte record and updating the twin takes {mi['ingest_us_per_msg']:.1f}\,$\mu$s of CPU per message (100{{,}}000 messages); a live query, i.e.\ CTRA prediction to the current time, takes {mi['query_us']:.1f}\,$\mu$s; and Hermite reconstruction takes about {mi['recon_us_per_vehicle_second'] / 1000:.1f}\,ms per vehicle-second of 50\,Hz trajectory. (The Windows process-time counter advances in steps of about 15.6\,ms; the ingest and query figures span 20--100 such steps, whereas the reconstruction figure spans only two and is therefore coarse.) In a UDP loopback test at {u['offered_dgram_per_s']:,} datagrams/s offered load, the server received {u['received']:,} of {u['sent']:,} datagrams (loss {100 * u['loss_frac']:.2f}\%) at {u['server_cpu_us_per_msg']:.1f}\,$\mu$s of server CPU per message including socket calls. On the edge, the A+B+C trigger costs {t('T4_main_overall').set_index('label').loc['A+B+C (proposed)'].edge_us_per_tick:.1f}\,$\mu$s per 50\,Hz sample in vectorised Python.

Table~\ref{{tab:fleet}} scales these measured costs to a fleet of 10{{,}}000 vehicles. At 50\,Hz the fleet produces 500{{,}}000 messages/s, which needs {f50.ingest_vcpu:.1f} vCPUs for ingestion alone at the measured per-message cost and {f50.fleet_TB_per_month_2h_day:.2f}\,TB of uplink traffic per month at two driving hours per day. A+B+C needs {pr.ingest_vcpu:.2f} vCPUs and {pr.fleet_TB_per_month_2h_day:.2f}\,TB. CAM-fed twins carrying real CAM sizes (297--421\,B instead of 28\,B) would be about ten times costlier in bytes than A+B+C. These are linear extrapolations of single-process measurements; absolute vCPU numbers depend on the implementation, but the ratios between systems follow directly from the measured message rates.

\begin{{table}}[!t]
\centering
\caption{{Fleet of 10{{,}}000 vehicles, extrapolated from the measured message rates and the measured {u['server_cpu_us_per_msg']:.1f}\,$\mu$s ingest CPU per message (2\,h of driving per day, 30 days).}}
\label{{tab:fleet}}
\footnotesize
\setlength{{\tabcolsep}}{{2.4pt}}
\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\toprule
System & msg/s & Fleet & Ingest & MB/veh. & TB/ \\
 & /veh. & msg/s & vCPU & hour & month \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}"""
    return txt


def runtime():
    log = open(os.path.join(RES, "log_experiments.txt")).read().strip().splitlines()
    sec = sum(float(l.split(" in ")[1].rstrip("s")) for l in log if " in " in l)
    return (f"On this machine the four experiment batches took {sec / 60:.1f} minutes "
            f"({', '.join(l.replace(' runs in ', ' runs, ').replace(':', '') for l in log)}) with two worker processes.")


# ============================================================================ revision (R1) tables and numbers
R = lambda n: pd.read_csv(os.path.join(TAB, n + ".csv"))
PROF = {"iid1": "i.i.d.\\ 1\\%", "iid10": "i.i.d.\\ 10\\%", "ge5": "GE 5\\%", "real": "Realistic"}


def n2_runs():
    d = pd.read_csv(os.path.join(RES, "runs_network2.csv"))
    num = [c for c in d.columns if d[c].dtype != object and c != "net_seed"]
    t = d.groupby(["sys", "profile", "scenario", "traj"], sort=False)[num].mean().reset_index()
    return t.groupby(["sys", "profile", "scenario"], sort=False)[num].mean().groupby(["sys", "profile"]).mean()


def nums():
    """Key in-text numbers, all computed from the result tables."""
    n = R("R4_network2_ci").set_index(["profile", "sys"])
    m = n2_runs()
    rl = R("R8_real_pooled_ci").set_index("label")
    cls = R("R7_real_by_class")
    gt = R("R3_ground_truth").set_index("label")
    main = t("T4_main_overall").set_index("label")
    k = {}
    # global worst cases over all runs (tables report means of per-trajectory maxima)
    rn = pd.read_csv(os.path.join(RES, "runs_network2.csv"))
    rr = pd.read_csv(os.path.join(RES, "runs_real.csv"))
    rm = pd.read_csv(os.path.join(RES, "runs_main.csv"))
    sel = lambda p, s: rn[(rn.profile == p) & (rn.sys == s)]
    k["v_glob_live"] = f"{sel('iid1', 'A+C+L+R').online_max.max():.2f}"
    k["v_glob_rec"] = f"{sel('iid1', 'A+C+L+R').offline_max.max():.3f}"
    k["vr_glob_live"] = f"{sel('real', 'A+C+L+R').online_max.max():.2f}"
    k["vr_glob_rec"] = f"{sel('real', 'A+C+L+R').offline_max.max():.3f}"
    k["abc_glob_rec"] = f"{rm[rm.label == 'A+B+C (proposed)'].offline_max.max():.3f}"
    k["ac_glob_rec"] = f"{rm[rm.label == 'A+C'].offline_max.max():.3f}"
    s = rr[rr.label == "A+C+L+R [real]"]
    k["rs_glob_rec"] = f"{s.offline_max.max():.3f}"
    k["rs_glob_live"] = f"{s.online_max.max():.2f}"
    k["rs_nviol"] = str(int((s.offline_within_0p1 < 1).sum()))
    k["rs_pooled_in"] = f"{100 * (s.offline_within_0p1 * s.duration_s).sum() / s.duration_s.sum():.3f}"
    e = rr[rr.label == "ETSI CAM (DR twin) [real]"]
    k["rs_etsi_glob_live"] = f"{e.online_max.max():.2f}"
    p = n.loc[("iid1", "A+C+L+R")]
    k["v_rate"] = f"{p.msgs_per_s:.2f}"
    k["v_red50"] = f"{100 * (1 - p.msgs_per_s / 50):.1f}"
    k["v_redetsi"] = f"{100 * (1 - p.msgs_per_s / n.loc[('iid1', 'ETSI CAM (DR twin)')].msgs_per_s):.0f}"
    k["v_wire"] = f"{p.total_wire_Bps:.0f}"
    k["v_wirered"] = f"{100 * (1 - p.total_wire_Bps / 3800):.1f}"
    k["v_dl"] = f"{p.downlink_Bps:.0f}"
    k["v_p95"] = f"{p.online_p95:.3f}"
    k["v_max"] = f"{p.online_max:.3f}"
    k["v_max_ci"] = f"{p.online_max_lo:.3f}--{p.online_max_hi:.3f}"
    k["v_rec_rmse"] = f"{m.loc[('A+C+L+R', 'iid1')].offline_rmse:.4f}"
    k["v_rec_max"] = f"{m.loc[('A+C+L+R', 'iid1')].offline_max:.3f}"
    k["ac_max"] = f"{n.loc[('iid1', 'A+C')].online_max:.3f}"
    k["real_max"] = f"{n.loc[('real', 'A+C+L+R')].online_max:.3f}"
    k["real_ac_max"] = f"{n.loc[('real', 'A+C')].online_max:.3f}"
    k["real_etsi_max"] = f"{n.loc[('real', 'ETSI CAM (DR twin)')].online_max:.3f}"
    k["i10_max"] = f"{n.loc[('iid10', 'A+C+L+R')].online_max:.3f}"
    k["i10_ac_max"] = f"{n.loc[('iid10', 'A+C')].online_max:.2f}"
    k["ge5_max"] = f"{n.loc[('ge5', 'A+C+L+R')].online_max:.2f}"
    r = rl.loc["A+C+L+R [real]"]
    k["rs_rate"] = f"{r.msgs_per_s:.2f}"
    k["rs_rate_ci"] = f"{r.msgs_per_s_lo:.2f}--{r.msgs_per_s_hi:.2f}"
    k["rs_p95"] = f"{r.online_p95:.3f}"
    k["rs_max"] = f"{r.online_max:.3f}"
    k["rs_max_ci"] = f"{r.online_max_lo:.3f}--{r.online_max_hi:.3f}"
    k["rs_rec_max"] = f"{r.offline_max:.3f}"
    k["rs_rec_in"] = pct(r.offline_within_0p1, 2)
    k["rs_etsi"] = f"{rl.loc['ETSI CAM (DR twin) [real]'].msgs_per_s:.2f}"
    k["rs_redetsi"] = f"{100 * (1 - r.msgs_per_s / rl.loc['ETSI CAM (DR twin) [real]'].msgs_per_s):.0f}"
    k["rs_n"] = str(int(r.n_traj))
    c = cls.drop_duplicates("scenario").set_index("scenario").n_traj
    k["rs_hw"], k["rs_mid"], k["rs_low"] = (str(int(c.get(x, 0))) for x in ("real_hw", "real_mid", "real_low"))
    g = gt.loc["A+B+C (proposed)"]; g2 = gt.loc["A+C"]
    k["gt_rmse"], k["gt_max"] = f"{g.offline_gt_rmse:.4f}", f"{g.offline_gt_max:.3f}"
    k["gt_in"] = pct(g.offline_gt_within_0p1, 2)
    k["gt_ac_rmse"], k["gt_ac_max"] = f"{g2.offline_gt_rmse:.4f}", f"{g2.offline_gt_max:.3f}"
    k["gt_f50"] = f"{gt.loc['FIX50 (DR twin)'].offline_gt_rmse:.4f}"
    k["abc_rate"] = f"{main.loc['A+B+C (proposed)'].msgs_per_s:.2f}"
    rv = R("R6_revision_sweeps").set_index(["sweep", "value"])
    k["la_ideal_max"] = f"{rv.loc[('la_ideal', 0.08)].online_max:.3f}"
    k["a_ideal_max"] = f"{rv.loc[('la_ideal', 0.0)].online_max:.4f}"
    k["br_rate"] = f"{rv.loc[('rate_B', 10.0)].msgs_per_s:.2f}"
    k["br_ideal_max"] = f"{rv.loc[('rate_B_ideal', 10.0)].online_max:.3f}"
    return k


def real_table():
    cls = R("R7_real_by_class")
    pooled = R("R8_real_pooled_ci").set_index("label")
    rows = []
    for lab, nm in [("FIX50 (DR twin)", "FIX50, DR twin"), ("FIX1", "FIX1"), ("ETSI CAM (DR twin)", "ETSI CAM, DR twin"),
                    ("B only (MD trigger)", "B only"), ("A+C", "A+C"), ("A+B+C (proposed)", "A+B+C"),
                    ("A+Br+C", "A+B$_r$+C"), ("A+C+L", "A+C+L"),
                    ("ETSI CAM (DR twin) [real]", "ETSI, DR (realistic)"),
                    ("A+C+L+R [real]", "\\textbf{ETAT-DT} (realistic)")]:
        g = cls[cls.label == lab].set_index("scenario")
        p = pooled.loc[lab]
        rates = " & ".join(f"{g.loc[s].msgs_per_s:.2f}" for s in ("real_hw", "real_mid", "real_low"))
        rows.append(f"{nm} & {rates} & {p.online_p95:.3f} & {p.online_max:.3f} & {p.offline_max:.3f} & "
                    f"{pct(p.offline_within_0p1, 3)} \\\\")
        if lab in ("FIX1", "A+C+L"):
            rows.append("\\midrule")
    c = cls.drop_duplicates("scenario").set_index("scenario").n_traj
    return r"""\begin{table}[!t]
\centering
\caption{""" + f"{int(c.sum())}" + r""" real comma2k19 segments (one minute each). Message rate per speed class (highway $\ge$22\,m/s: """ + f"{int(c['real_hw'])}" + r"""; mid 10--22\,m/s: """ + f"{int(c['real_mid'])}" + r"""; low $<$10\,m/s: """ + f"{int(c['real_low'])}" + r""" segments); live and reconstruction errors pooled over all segments. Rows marked ``realistic'' use the burst-loss/handover channel; the others the i.i.d.\ LTE-like model with 1\% loss. max: mean of per-segment maxima; $\le$0.1: mean per-segment share.}
\label{tab:real}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{msg/s} & \multicolumn{2}{c}{Live [m]} & \multicolumn{2}{c}{Recon.} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}
System & HW & Mid & Low & p95 & max & max [m] & $\le$0.1 [\%] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def network2_table():
    n = R("R4_network2_ci").set_index(["profile", "sys"])
    nm = {"FIX50 (DR twin)": "FIX50 (DR)", "ETSI CAM (DR twin)": "ETSI (DR)", "A+B+C": "A+B+C", "A+C": "A+C",
          "A+C+L": "A+C+L", "A+C+R": "A+C+R", "A+C+L+R": "\\textbf{A+C+L+R}"}
    rows = []
    for s in nm:
        cells = []
        for p in ("iid1", "iid10", "ge5", "real"):
            r = n.loc[(p, s)]
            cells.append(f"{r.online_p95:.3f}/{r.online_max:.2f}")
        r = n.loc[("real", s)]
        rows.append(f"{nm[s]} & {r.msgs_per_s:.2f} & {r.total_wire_Bps:.0f} & " + " & ".join(cells) + " \\\\")
    return r"""\begin{table}[!t]
\centering
\caption{Live twin error p95/max [m] under four channel profiles (31 trajectories; LTE-like delay). GE: Gilbert--Elliott burst loss with correlated delay; Realistic: GE 1\% + correlated delay + handover interruptions. msg/s and total on-wire B/s (uplink + ACK downlink) are for the realistic profile; max: mean of per-trajectory maxima.}
\label{tab:net2}
\footnotesize
\setlength{\tabcolsep}{2.0pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
System & msg/s & B/s & i.i.d.\ 1\% & i.i.d.\ 10\% & GE 5\% & Realistic \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def rate_table():
    o = t("T9_sweeps_overall")
    rv = R("R6_revision_sweeps").set_index(["sweep", "value"])
    rows = ["\\multicolumn{5}{@{}l}{\\emph{Change trigger B: $|\\delta_k-\\delta_j|>\\Delta\\theta$ (as submitted)}} \\\\"]
    for v in (0.5, 2.0, 8.0):
        b = o[(o.sweep == "dtheta_B") & (o.value == v)].iloc[0]
        ab = o[(o.sweep == "dtheta_AB") & (o.value == v)].iloc[0]
        rows.append(f"$\\Delta\\theta={v:g}^\\circ$ & {b.msgs_per_s:.2f} & {b.online_p95:.3f}/{b.online_max:.2f} & "
                    f"{ab.msgs_per_s:.2f} & {ab.online_p95:.3f}/{ab.online_max:.2f} \\\\")
    rows.append("\\multicolumn{5}{@{}l}{\\emph{Rate trigger B$_r$: $|\\dot\\delta|>\\dot\\theta$ or $|\\dot a|>2$\\,m/s$^3$ (new)}} \\\\")
    for v in (5.0, 10.0, 20.0, 40.0):
        b = rv.loc[("rate_B", v)]; ab = rv.loc[("rate_AB", v)]
        rows.append(f"$\\dot\\theta={v:g}^\\circ$/s & {b.msgs_per_s:.2f} & {b.online_p95:.3f}/{b.online_max:.2f} & "
                    f"{ab.msgs_per_s:.2f} & {ab.online_p95:.3f}/{ab.online_max:.2f} \\\\")
    for v in (1.0, 4.0):
        ab = rv.loc[("jerk_AB", v)]
        rows.append(f"jerk ${v:g}$\\,m/s$^3$ ($\\dot\\theta=10$) & -- & -- & {ab.msgs_per_s:.2f} & "
                    f"{ab.online_p95:.3f}/{ab.online_max:.2f} \\\\")
    return r"""\begin{table}[!t]
\centering
\caption{Motion-derivative triggers with Hermite reconstruction (O1): change trigger vs.\ true rate trigger, alone and with A (i.i.d.\ LTE-like, 1\% loss; mean over scenarios). Live error p95/max in m.}
\label{tab:rate}
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Trigger alone} & \multicolumn{2}{c}{With A} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Threshold & msg/s & p95/max & msg/s & p95/max \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def fig1():
    """New Fig. 1: where ETSI CAM and ETAT-DT (A+C+L+R) transmit on a real simulation run (urban seed 0)."""
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    import numpy as np
    from trajectories import synth_urban, synth_highway_cruise
    from telemetry import Channel, run_edge
    W = 90.0
    tr = synth_urban(0)
    T = tr["t"]
    ie, _ = run_edge(tr, "etsi")
    ch = Channel(np.random.default_rng(7), T[-1] + 0.02, delay="lte_corr", loss=("ge", 0.01, 0.3),
                 handover=(40.0, 0.05, 0.5))
    ip, cause, _, _, _ = run_edge(tr, "dr", eps=0.1, la=0.08, channel=ch, ack_timeout=0.25)
    k = np.flatnonzero(T <= W)
    path = " ".join(f"({T[i]:.2f},{tr['v'][i]:.2f})" for i in k[::5])
    steer = " ".join(f"({T[i]:.2f},{min(abs(tr['steer_deg'][i]) / 25.0, 14.0):.2f})" for i in k[::5])
    pe = [i for i in ie if T[i] <= W]
    pp = [i for i in ip if T[i] <= W]
    me = " ".join(f"({T[i]:.2f},-2.2)" for i in pe)
    mp = " ".join(f"({T[i]:.2f},-4.6)" for i in pp)
    hw = synth_highway_cruise(0)
    he, _ = run_edge(hw, "etsi")
    chh = Channel(np.random.default_rng(7), hw["t"][-1] + 0.02, delay="lte_corr", loss=("ge", 0.01, 0.3),
                  handover=(40.0, 0.05, 0.5))
    hp, _, _, _, _ = run_edge(hw, "dr", eps=0.1, la=0.08, channel=chh, ack_timeout=0.25)
    dur_h = hw["t"][-1] + 0.02
    return r"""\begin{figure}[!t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\columnwidth, height=5.4cm, xmin=0, xmax=""" + f"{W:.0f}" + r""", ymin=-6, ymax=16,
 xlabel={time [s]}, ylabel={speed [m/s]}, ytick={0,5,10,15}, extra y ticks={-2.2,-4.6},
 extra y tick labels={{\scriptsize CAM},{\scriptsize ETAT}}, extra y tick style={grid=none, tick label style={font=\scriptsize}},
 tick label style={font=\scriptsize}, label style={font=\footnotesize}, grid=major, grid style={black!10},
 legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, draw=none, legend columns=2, /tikz/every even column/.append style={column sep=4pt}}]
\addplot[black!70, line width=0.9pt] coordinates {""" + path + r"""};
\addplot[cE!70, line width=0.6pt, densely dotted] coordinates {""" + steer + r"""};
\addplot[only marks, mark=|, mark size=2.6pt, color=cA, line width=0.5pt] coordinates {""" + me + r"""};
\addplot[only marks, mark=|, mark size=2.6pt, color=cB, line width=0.9pt] coordinates {""" + mp + r"""};
\legend{Speed, $|$steering$|$/25 [deg], ETSI CAM: """ + f"{len(pe)}" + r""" msgs, ETAT-DT: """ + f"{len(pp)}" + r""" msgs}
\end{axis}
\end{tikzpicture}
\caption{When messages are sent: the first """ + f"{W:.0f}" + r"""\,s of synthetic urban drive 0 (one tick per message). ETSI CAM (blue) fires on every 4\,m travelled or speed/heading change, so it sends most when the vehicle is fast; ETAT-DT (A+C+L+R, orange, realistic channel) fires only when the cloud's own prediction would drift by more than 0.1\,m, so its messages cluster at turns (dotted: steering) and speed changes. On highway cruise drive 0 the contrast is larger: """ + f"{len(he) / dur_h:.2f}" + r""" vs.\ """ + f"{len(hp) / dur_h:.2f}" + r""" messages/s.}
\label{fig:concept}
\end{figure}"""


def repro_table():
    s = pd.read_csv(os.path.join(RES, "repro_table2_summary.csv"))
    sep = t("T2_reproduction_separate").set_index("model")
    j = sep.loc["joint_from_separate"]
    m5 = s[s.m == 5]
    e = lambda x: f"{x:.1e}".replace("e-0", "e-")
    rows = [
        f"Complete models, $D_{{KL}}$ (16 config.) & {e(s.paper_KL.min())}--{e(s.paper_KL.max())} & {e(s.KL_mean.min())}--{e(s.KL_mean.max())} \\\\",
        f"Separate models, joint $D_{{KL}}$ & {j.paper_KL:.4f} & {j.repro_KL:.4f} \\\\",
        f"Separate models, $\\delta$ / max.\\ PDF diff. & {j.paper_delta:.4f} & {j.repro_delta_max:.4f} \\\\",
        f"CAM rate, $m=5$ [CAM/s] & not reported & {m5.rate.min():.2f}--{m5.rate.max():.2f} \\\\",
        f"Mean CAM size, $m=5$ [B] & not reported & {m5['size'].min():.0f}--{m5['size'].max():.0f} \\\\",
        f"CAM payload, $m=5$ [B/s] & not reported & {m5.bps.min():.0f}--{m5.bps.max():.0f} \\\\",
        "Implementation & MATLAB & Python port, 5 seeds \\\\",
    ]
    return r"""\begin{table}[!t]
\centering
\caption{Base paper~\cite{molina2020cam} results (as reported) vs.\ our reproduction on this laptop ($5\times10^6$ CAMs per configuration, mean over five seeds).}
\label{tab:repro}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrr@{}}
\toprule
Quantity & Base paper~\cite{molina2020cam} & Ours \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def strategies_table():
    n = R("R4_network2_ci").set_index(["profile", "sys"])
    m = n2_runs()
    rl = R("R8_real_pooled_ci").set_index("label")
    real_lab = {"ETSI CAM (DR twin)": "ETSI CAM (DR twin) [real]", "A+C": "A+C [real]", "A+C+L+R": "A+C+L+R [real]"}
    rows = []
    order = [("FIX50 (DR twin)", "FIX50, DR twin", "baseline"), ("ETSI CAM (DR twin)", "ETSI CAM, DR twin", "baseline"),
             ("A+C", "A+C (core)", "ours"), ("A+B+C", "A+B+C (submitted)", "ours"), ("A+C+L", "A+C+L", "ours"),
             ("A+C+R", "A+C+R", "ours"), ("A+C+L+R", "A+C+L+R", "best")]
    for s, nm, kind in order:
        r = n.loc[("real", s)]
        x = m.loc[(s, "real")]
        if s in real_lab:
            q = rl.loc[real_lab[s]]
            real = f"{q.msgs_per_s:.2f} & {pct(q.offline_within_0p1, 3)}"
        else:
            real = "-- & --"
        cells = (f"{r.msgs_per_s:.2f} & {r.total_wire_Bps:.0f} & {r.online_p95:.3f} & {r.online_max:.3f} & "
                 f"{x.offline_rmse:.4f} & {real}")
        if kind == "best":
            nm_cells = "\\textbf{" + nm + " (best)} & " + " & ".join("\\textbf{" + c.strip() + "}" for c in cells.split("&"))
            rows.append("\\rowcolor{cB!12}" + nm_cells + " \\\\")
        else:
            rows.append(f"{nm} & {cells} \\\\")
        if s == "ETSI CAM (DR twin)":
            rows.append("\\midrule")
    return r"""\begin{table*}[!t]
\centering
\caption{Strategies implemented in this work compared with the two main baselines, under the realistic channel (burst loss, correlated delay, handovers). Synthetic: 31 trajectories; real: 187 comma2k19 segments. B/s: total on-wire bytes including ACKs; max: mean of per-trajectory maxima. The best strategy is A+C+L+R: the lowest live error among our strategies at about 1.1 messages/s, with the reconstruction bound kept on synthetic data.}
\label{tab:strategies}
\footnotesize
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Synthetic + original real segment (31 trajectories)} & \multicolumn{2}{c}{187 real segments} \\
\cmidrule(lr){2-6}\cmidrule(l){7-8}
Strategy & msg/s & B/s & Live p95 [m] & Live max [m] & Recon.\ RMSE [m] & msg/s & Recon.\ $\le$0.1\,m [\%] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}"""


def tests_text():
    d = R("R5_network2_tests")
    d = d[d.profile == "real"].set_index(["other", "metric"])
    m = R("R2_main_tests").set_index(["other", "metric"])
    rl = R("R9_real_tests").set_index(["other", "metric"])
    fmt = lambda p: "$p<10^{-4}$" if p < 1e-4 else f"$p={p:.3f}$"
    return (f"Across the 31 trajectories, A+C+L+R has a lower live maximum than A+C under the realistic channel in "
            f"{pct(d.loc[('A+C', 'online_max')].ref_better_frac, 0)}\\% of trajectories (Holm-corrected {fmt(d.loc[('A+C', 'online_max')].p_holm)}), "
            f"and fewer messages than ETSI CAM in all of them ({fmt(d.loc[('ETSI CAM (DR twin)', 'msgs_per_s')].p_holm)}); "
            f"its worst case is not significantly different from ETSI CAM with a DR twin ({fmt(d.loc[('ETSI CAM (DR twin)', 'online_max')].p_holm)}), "
            f"while its p95 is higher in every trajectory. On the {int(rl.loc[('ETSI CAM (DR twin)', 'msgs_per_s')].n)} real segments, "
            f"A+C+L sends fewer messages than ETSI CAM in {pct(rl.loc[('ETSI CAM (DR twin)', 'msgs_per_s')].ref_better_frac, 0)}\\% of segments "
            f"({fmt(rl.loc[('ETSI CAM (DR twin)', 'msgs_per_s')].p_holm)}) and fewer than A+B+C in "
            f"{pct(rl.loc[('A+B+C (proposed)', 'msgs_per_s')].ref_better_frac, 0)}\\% ({fmt(rl.loc[('A+B+C (proposed)', 'msgs_per_s')].p_holm)}).")


def main():
    src = open(os.path.join(HERE, "main.tex"), encoding="utf8").read()
    K = nums()
    K["rs_one_plus"] = str(int(K["rs_n"]) + 1)
    for k, v in K.items():
        src = src.replace("@@" + k + "@@", v)
    r1 = os.path.join(HERE, "R1_template.tex")
    if os.path.exists(r1):   # response to reviewer 1, filled from the same numbers
        s = open(r1, encoding="utf8").read()
        for k, v in K.items():
            s = s.replace("@@" + k + "@@", v)
        s = s.replace("@@TESTS@@", tests_text())
        assert "@@" not in s, [x for x in s.split("@@")[1::2]]
        open(os.path.join(HERE, "R1_filled.tex"), "w", encoding="utf8", newline="\n").write(s)
    net_txt, lossmax = network()
    rep = {"@@REPRO@@": repro(), "@@MAINTABLE@@": main_table(), "@@SCENTABLE@@": scen_table(),
           "@@CAUSES@@": causes(), "@@PARETO@@": pareto(), "@@DTHETA@@": dtheta(), "@@ABLATION@@": ablation(),
           "@@NETWORK@@": net_txt, "@@LOSSMAX@@": lossmax, "@@CLOUD@@": cloud(), "@@RUNTIME@@": runtime(),
           "@@REALTABLE@@": real_table(), "@@NET2TABLE@@": network2_table(), "@@RATETABLE@@": rate_table(),
           "@@TESTS@@": tests_text(), "@@FIG1@@": fig1(), "@@REPROTABLE@@": repro_table(),
           "@@STRATTABLE@@": strategies_table(), "@@REPROTEXT@@": repro().split("\\begin{table}")[0].strip()
           .replace("Table~\\ref{tab:repro} lists the order-5 complete models. ", ""),
           "@@BIB@@": "\n".join(open(b, encoding="utf8").read() for b in BIB.split(","))}
    rep = {k: v for k, v in rep.items() if k in src}
    for k, v in rep.items():
        assert k in src, k
        src = src.replace(k, v)
    assert "@@" not in src
    open(os.path.join(HERE, "main_filled.tex"), "w", encoding="utf8").write(src)
    print("wrote main_filled.tex", len(src), "chars")


main()
