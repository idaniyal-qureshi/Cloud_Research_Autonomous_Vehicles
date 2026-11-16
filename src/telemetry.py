"""Edge triggers, wire format, network model and cloud digital-twin estimators.

Protocols (edge side, evaluated on the 50 Hz state stream):
  fixed       : periodic stream at `rate_hz` (50 Hz = baseline of the approved proposal)
  etsi        : ETSI EN 302 637-2 CAM generation rules (4 m / 0.5 m/s / 4 deg / 1 s, checked every 100 ms)
                -> the rules whose real-world output the base article models
  sod         : naive send-on-delta on position (|p - p_last_sent| > eps), i.e. an ETSI-style rule tightened
  md          : motion-derivative trigger only (|d steer| > dtheta or |d accel| > da since last send) -- the
                initial idea in the approved proposal
  dr          : [A] shared-model dead-reckoning trigger: the edge runs the cloud's predictor and sends when
                the predicted position deviates from the true one by more than eps
  dr+md       : [A]+[B] dead reckoning plus the motion-derivative pre-trigger
Cloud estimators: zoh (hold last state), dr (forward prediction, latency compensated), and the offline
reconstructions hermite and blend [C].
"""
from __future__ import annotations

import struct

import numpy as np

from trajectories import DT

# ------------------------------------------------------------------------------------------- wire
WIRE_FMT = "<IIHiihHhhh"   # veh_id, t_ms, seq, x_cm, y_cm, psi(1e-4 rad), v(cm/s), a(cm/s2), omega(1e-4), steer(0.1 deg)
PAYLOAD_B = struct.calcsize(WIRE_FMT)   # 28 bytes
OVERHEAD_B = 48                         # IPv4 (20) + UDP (8) + DTLS 1.3 record header/tag (~20); stated assumption


def quantize(tr, idx):
    """Quantise the state at sample indices `idx` exactly as the wire format does."""
    psi = np.angle(np.exp(1j * tr["psi"][idx]))
    return dict(
        t=tr["t"][idx],
        x=np.round(tr["x"][idx] * 100) / 100, y=np.round(tr["y"][idx] * 100) / 100,
        psi=np.round(psi * 1e4) / 1e4, v=np.round(tr["v"][idx] * 100) / 100,
        a=np.round(tr["a"][idx] * 100) / 100, omega=np.round(tr["omega"][idx] * 1e4) / 1e4,
        steer=np.round(tr["steer_deg"][idx] * 10) / 10,
    )


def encode(veh_id, seq, s):
    return struct.pack(WIRE_FMT, veh_id, int(round(s["t"] * 1000)), seq & 0xFFFF,
                       int(round(s["x"] * 100)), int(round(s["y"] * 100)), int(round(s["psi"] * 1e4)),
                       int(round(s["v"] * 100)), int(round(s["a"] * 100)), int(round(s["omega"] * 1e4)),
                       int(round(s["steer"] * 10)))


def decode(buf):
    vid, tms, seq, x, y, psi, v, a, om, st = struct.unpack(WIRE_FMT, buf)
    return vid, seq, dict(t=tms / 1000, x=x / 100, y=y / 100, psi=psi / 1e4, v=v / 100, a=a / 100,
                          omega=om / 1e4, steer=st / 10)


# -------------------------------------------------------------------------------------- predictor
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def predict(x0, y0, psi0, v0, a0, w0, tau, model="ctra"):
    """Kinematic dead reckoning. Scalars for the state, array for tau (may be negative).

    cv: constant velocity; ctrv: constant turn rate & velocity; ctra: constant turn rate & acceleration.
    Speed is clamped at 0 (vehicle stops, heading frozen) -- integrated with 8-point Gauss-Legendre.
    """
    tau = np.asarray(tau, dtype=float)
    if model == "cv":
        a0, w0 = 0.0, 0.0
    elif model == "ctrv":
        a0 = 0.0
    # time at which the speed reaches zero in the direction of integration
    te = tau.copy()
    if a0 != 0.0:
        ts = -v0 / a0
        fwd = tau > 0
        if ts > 0:          # decelerating: stops in the future
            te = np.where(fwd, np.minimum(tau, ts), tau)
        elif ts < 0:        # accelerating: going back in time the speed reaches zero at ts
            te = np.where(~fwd, np.maximum(tau, ts), tau)
    s = 0.5 * te[..., None] * (_GL_X + 1)                 # nodes on [0, te]
    v = np.maximum(v0 + a0 * s, 0.0)
    ps = psi0 + w0 * s
    dx = 0.5 * te * np.sum(_GL_W * v * np.cos(ps), axis=-1)
    dy = 0.5 * te * np.sum(_GL_W * v * np.sin(ps), axis=-1)
    return x0 + dx, y0 + dy, psi0 + w0 * te, np.maximum(v0 + a0 * te, 0.0)


# ------------------------------------------------------------------------------------ edge triggers
def run_edge(tr, proto, eps=0.1, rate_hz=50, dtheta=2.0, da=0.5, t_max=1.0, model="ctra",
             md_min_gap=0.1, check_period=0.1):
    """Return the indices of the 50 Hz samples that the edge transmits, and the trigger cause of each."""
    n = len(tr["t"])
    x, y, v, psi, a, steer = tr["x"], tr["y"], tr["v"], tr["psi"], tr["a"], tr["steer_deg"]
    if proto == "fixed":
        step = max(int(round(1 / (rate_hz * DT))), 1)
        idx = np.arange(0, n, step)
        return idx, np.array(["period"] * len(idx))

    hb = int(round(t_max / DT))
    gap_md = max(int(round(md_min_gap / DT)), 1)
    chk = int(round(check_period / DT))
    sent, cause = [0], ["init"]
    s = 0
    while True:
        lo, hi = s + 1, min(s + hb, n - 1)
        if lo > n - 1:
            break
        k = np.arange(lo, hi + 1)
        cand = np.full(k.shape, False)
        why = np.full(k.shape, "", dtype=object)
        if proto == "etsi":
            ok = (k % chk == 0) & (k - s >= chk)
            dpos = np.hypot(x[k] - x[s], y[k] - y[s]) > 4.0
            dv = np.abs(v[k] - v[s]) > 0.5
            dpsi = np.degrees(np.abs(psi[k] - psi[s])) > 4.0
            c = ok & (dpos | dv | dpsi)
            why[c & dpos] = "pos4m"; why[c & ~dpos & dv] = "speed"; why[c & ~dpos & ~dv & dpsi] = "heading"
            cand |= c
        if proto == "sod":
            c = np.hypot(x[k] - x[s], y[k] - y[s]) > eps
            why[c] = "delta"
            cand |= c
        if proto in ("dr", "dr+md"):
            q = quantize(tr, np.array([s]))
            px, py, _, _ = predict(q["x"][0], q["y"][0], q["psi"][0], q["v"][0], q["a"][0], q["omega"][0],
                                   tr["t"][k] - tr["t"][s], model)
            c = np.hypot(x[k] - px, y[k] - py) > eps
            why[c] = "dr"
            cand |= c
        if proto in ("md", "dr+md"):
            ok = (k - s) >= gap_md
            c = ok & ((np.abs(steer[k] - steer[s]) > dtheta) | (np.abs(a[k] - a[s]) > da))
            why[c & (why == "")] = "md"
            cand |= c
        hit = np.flatnonzero(cand)
        if hit.size:
            j = k[hit[0]]
            reason = why[hit[0]]
        elif hi == s + hb:
            j, reason = hi, "heartbeat"
            if proto == "etsi":   # ETSI: the 1 s rule is checked on the 100 ms grid
                j = s + hb if (s + hb) % chk == 0 else min(((s + hb) // chk + 1) * chk, n - 1)
        else:
            break
        if j <= s or j > n - 1:
            break
        sent.append(j); cause.append(reason)
        s = j
    return np.array(sent), np.array(cause)


# ------------------------------------------------------------------------------------------ network
def network(n_msgs, rng, latency="lte", loss=0.0):
    """One-way uplink delay [s] and delivery mask. 'lte': 15 ms + lognormal (median ~25 ms, p99 ~110 ms)."""
    if latency == "ideal":
        d = np.zeros(n_msgs)
    elif latency == "lte":
        d = 0.015 + rng.lognormal(np.log(0.025), 0.6, n_msgs)
    else:
        d = np.full(n_msgs, float(latency))
    ok = rng.random(n_msgs) >= loss
    ok[0] = True  # the session starts with a delivered (acknowledged) state
    return d, ok


# ---------------------------------------------------------------------------------- cloud estimators
def cloud_online(tr, msgs, t_arr, est="dr", model="ctra"):
    """Real-time twin position at every 50 Hz tick, using only messages already received."""
    t = tr["t"]
    order = np.argsort(t_arr)
    t_arr_s = t_arr[order]
    tsend = msgs["t"][order]
    # newest (by generation time) message among those arrived so far
    best = np.maximum.accumulate(tsend)
    best_idx = np.empty(len(order), dtype=int)
    cur = -1; cur_t = -np.inf
    for i, o in enumerate(order):
        if msgs["t"][o] >= cur_t:
            cur, cur_t = o, msgs["t"][o]
        best_idx[i] = cur
    pos = np.searchsorted(t_arr_s, t, side="right") - 1
    ex = np.full(len(t), np.nan); ey = np.full(len(t), np.nan)
    have = pos >= 0
    mi = best_idx[pos[have]]
    tau = t[have] - msgs["t"][mi]
    if est == "zoh":
        ex[have], ey[have] = msgs["x"][mi], msgs["y"][mi]
    else:
        # group by message to vectorise the prediction
        hx = np.empty(have.sum()); hy = np.empty(have.sum())
        for m in np.unique(mi):
            sel = mi == m
            hx[sel], hy[sel], _, _ = predict(msgs["x"][m], msgs["y"][m], msgs["psi"][m], msgs["v"][m],
                                             msgs["a"][m], msgs["omega"][m], tau[sel], model)
        ex[have], ey[have] = hx, hy
    _ = best
    return ex, ey


def cloud_offline(tr, msgs, method="hermite", model="ctra"):
    """Reconstruct the full 50 Hz trajectory from all received messages (post-hoc digital-twin log)."""
    t = tr["t"]
    mt = msgs["t"]
    ex = np.full(len(t), np.nan); ey = np.full(len(t), np.nan)
    seg = np.searchsorted(mt, t, side="right") - 1    # message preceding each tick
    for i in range(len(mt)):
        sel = seg == i
        if not sel.any():
            continue
        tau = t[sel] - mt[i]
        if i == len(mt) - 1 or method == "dr":
            ex[sel], ey[sel], _, _ = predict(msgs["x"][i], msgs["y"][i], msgs["psi"][i], msgs["v"][i],
                                             msgs["a"][i], msgs["omega"][i], tau, model)
            if i < len(mt) - 1 or method == "dr":
                continue
            continue
        h = mt[i + 1] - mt[i]
        u = tau / h
        if method == "linear":
            ex[sel] = msgs["x"][i] + u * (msgs["x"][i + 1] - msgs["x"][i])
            ey[sel] = msgs["y"][i] + u * (msgs["y"][i + 1] - msgs["y"][i])
        elif method == "hermite":
            h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u
            h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
            m0x = h * msgs["v"][i] * np.cos(msgs["psi"][i]); m0y = h * msgs["v"][i] * np.sin(msgs["psi"][i])
            m1x = h * msgs["v"][i + 1] * np.cos(msgs["psi"][i + 1]); m1y = h * msgs["v"][i + 1] * np.sin(msgs["psi"][i + 1])
            ex[sel] = h00 * msgs["x"][i] + h10 * m0x + h01 * msgs["x"][i + 1] + h11 * m1x
            ey[sel] = h00 * msgs["y"][i] + h10 * m0y + h01 * msgs["y"][i + 1] + h11 * m1y
        elif method == "blend":
            fx, fy, _, _ = predict(msgs["x"][i], msgs["y"][i], msgs["psi"][i], msgs["v"][i], msgs["a"][i],
                                   msgs["omega"][i], tau, model)
            j = i + 1
            bx, by, _, _ = predict(msgs["x"][j], msgs["y"][j], msgs["psi"][j], msgs["v"][j], msgs["a"][j],
                                   msgs["omega"][j], tau - h, model)
            w = u * u * (3 - 2 * u)
            ex[sel] = (1 - w) * fx + w * bx
            ey[sel] = (1 - w) * fy + w * by
    return ex, ey
