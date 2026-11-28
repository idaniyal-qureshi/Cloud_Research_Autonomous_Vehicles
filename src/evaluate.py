"""Single-run evaluation: edge trigger -> network -> cloud twin -> error and bandwidth metrics."""
from __future__ import annotations

import time

import numpy as np

from telemetry import OVERHEAD_B, PAYLOAD_B, Channel, cloud_offline, cloud_online, network, quantize, run_edge
from trajectories import DT

ACK_B = 8 + OVERHEAD_B   # downlink ACK: 8-byte payload (vehicle id + sequence number + flags) + the same overhead


def _err_stats(err, prefix):
    e = err[np.isfinite(err)]
    return {
        f"{prefix}_rmse": float(np.sqrt(np.mean(e ** 2))),
        f"{prefix}_p95": float(np.percentile(e, 95)),
        f"{prefix}_max": float(np.max(e)),
        f"{prefix}_within_0p1": float(np.mean(e <= 0.1)),
    }


def evaluate(tr, proto, rng, latency="lte", loss=0.01, online_est="dr", offline="hermite", model="ctra",
             label=None, channel=None, ack_timeout=None, **kw):
    """channel: None (original i.i.d. network model, unchanged) or a dict of Channel(...) keyword arguments."""
    duration = tr["t"][-1] - tr["t"][0] + DT
    t0 = time.perf_counter()
    if channel is None:
        idx, cause = run_edge(tr, proto, model=model, **kw)
        edge_s = time.perf_counter() - t0
        d, ok = network(len(idx), rng, latency, loss)
        acks = 0
    else:
        ch = Channel(rng, duration, **channel)
        idx, cause, d, ok, ackd = run_edge(tr, proto, model=model, channel=ch, ack_timeout=ack_timeout, **kw)
        edge_s = time.perf_counter() - t0
        acks = int(ok.sum()) if ack_timeout else 0
    msgs = quantize(tr, idx)
    rx = {k: v[ok] for k, v in msgs.items()}
    t_arr = rx["t"] + d[ok]

    t1 = time.perf_counter()
    ox, oy = cloud_online(tr, rx, t_arr, online_est, model)
    fx, fy = cloud_offline(tr, rx, offline, model)
    cloud_s = time.perf_counter() - t1

    e_on = np.hypot(ox - tr["x"], oy - tr["y"])
    e_off = np.hypot(fx - tr["x"], fy - tr["y"])
    inter = np.ones(len(tr["t"]), bool)
    inter[idx[ok]] = False

    rate = len(idx) / duration
    out = dict(
        label=label or proto, proto=proto, traj=tr["name"], scenario=tr["scenario"],
        latency=str(latency), loss=loss, online_est=online_est, offline=offline, model=model,
        n_msgs=len(idx), msgs_per_s=rate, payload_Bps=rate * PAYLOAD_B, wire_Bps=rate * (PAYLOAD_B + OVERHEAD_B),
        delivered=int(ok.sum()), duration_s=duration,
        edge_us_per_tick=edge_s / len(tr["t"]) * 1e6, cloud_us_per_tick=cloud_s / len(tr["t"]) * 1e6,
        **_err_stats(e_on, "online"), **_err_stats(e_off, "offline"),
        offline_inter_rmse=float(np.sqrt(np.nanmean(e_off[inter] ** 2))) if inter.any() else 0.0,
        **{f"cause_{c}": int(np.sum(cause == c)) for c in np.unique(cause)},
        **{k: v for k, v in kw.items()},
    )
    if channel is not None:
        out.update(ack_timeout=ack_timeout or 0.0, downlink_Bps=acks * ACK_B / duration,
                   total_wire_Bps=rate * (PAYLOAD_B + OVERHEAD_B) + acks * ACK_B / duration)
    if "x_true" in tr:   # synthetic traces: error against the noise-free ground truth as well
        out.update(**_err_stats(np.hypot(ox - tr["x_true"], oy - tr["y_true"]), "online_gt"),
                   **_err_stats(np.hypot(fx - tr["x_true"], fy - tr["y_true"]), "offline_gt"))
    return out
