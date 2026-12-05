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
def predict_vec(x0, y0, psi0, v0, a0, w0, tau):
    """CTRA prediction for arrays of start states and one scalar horizon tau >= 0 (speed clamped at 0)."""
    x0, y0, psi0, v0, a0, w0 = (np.asarray(z, float) for z in (x0, y0, psi0, v0, a0, w0))
    ts = np.where(a0 < 0, -v0 / np.where(a0 < 0, a0, -1.0), np.inf)       # time to stop when decelerating
    te = np.minimum(tau, ts)
    s = 0.5 * te[:, None] * (_GL_X + 1)
    vv = np.maximum(v0[:, None] + a0[:, None] * s, 0.0)
    ps = psi0[:, None] + w0[:, None] * s
    return (x0 + 0.5 * te * np.sum(_GL_W * vv * np.cos(ps), axis=1),
            y0 + 0.5 * te * np.sum(_GL_W * vv * np.sin(ps), axis=1))


def run_edge(tr, proto, eps=0.1, rate_hz=50, dtheta=2.0, da=0.5, t_max=1.0, model="ctra",
             md_min_gap=0.1, check_period=0.1, la=0.0, rate_dtheta=10.0, rate_jerk=2.0,
             channel=None, ack_timeout=None, ack_backoff=False):
    """Return the indices of the 50 Hz samples that the edge transmits, and the trigger cause of each.

    Revision additions (all off by default, so the original protocols are unchanged):
      la          delay-aware look-ahead [s] for the DR trigger: also send when the edge's own CTRA extrapolation
                  and the cloud's prediction disagree by more than eps at t_k + la (the cloud will still be using
                  the old message until the new one arrives).
      'mdr'       true rate (derivative) trigger: steering-wheel rate |d delta/dt| > rate_dtheta [deg/s] or
                  longitudinal jerk |da/dt| > rate_jerk [m/s^3], both as 100 ms finite differences.
      channel     a Channel: each message's delay and delivery are drawn when it is sent; then the function
                  also returns (delay, delivered, ack_received) arrays.
      ack_timeout with a channel: the cloud acknowledges every delivered message on the downlink; if the edge has no
                  ACK for its latest message after ack_timeout [s] it re-sends its current state (cause 'retx').
      ack_backoff (revision R2) double the timeout after every unacknowledged retransmission, up to 2 s, and reset
                  it when an ACK arrives (exponential backoff as in TCP), so the edge does not flood a link in outage.
    """
    n = len(tr["t"])
    x, y, v, psi, a, steer = tr["x"], tr["y"], tr["v"], tr["psi"], tr["a"], tr["steer_deg"]
    if proto == "fixed" and channel is None:
        step = max(int(round(1 / (rate_hz * DT))), 1)
        idx = np.arange(0, n, step)
        return idx, np.array(["period"] * len(idx))

    hb = int(round(t_max / DT))
    gap_md = max(int(round(md_min_gap / DT)), 1)
    chk = int(round(check_period / DT))
    if proto in ("mdr", "dr+mdr"):
        lag = int(round(0.1 / DT))
        srate = np.zeros(n); jerk = np.zeros(n)
        srate[lag:] = (steer[lag:] - steer[:-lag]) / (lag * DT)
        jerk[lag:] = (a[lag:] - a[:-lag]) / (lag * DT)
    n_ack = int(round(ack_timeout / DT)) if ack_timeout else None
    n_ack0, n_ack_cap = n_ack, int(round(2.0 / DT))
    step_fixed = max(int(round(1 / (rate_hz * DT))), 1)
    sent, cause = [0], ["init"]
    dly, dlv, ackd = [], [], []

    def transmit(j):
        if channel is None:
            return True
        d, ok = channel.send(tr["t"][j])
        ack_ok = ok and channel.ack(tr["t"][j] + d)
        if ack_ok and n_ack is not None and getattr(channel, "rtt_aware", False):
            ack_ok = d + channel.last_ack_delay <= ack_timeout   # a late ACK counts as missing (spurious retx)
        dly.append(d); dlv.append(ok); ackd.append(ack_ok)
        return ack_ok

    last_acked = transmit(0) if channel is not None else True
    s = 0
    while True:
        lo, hi = s + 1, min(s + hb, n - 1)
        if lo > n - 1:
            break
        k = np.arange(lo, hi + 1)
        cand = np.full(k.shape, False)
        why = np.full(k.shape, "", dtype=object)
        if proto == "fixed":
            c = (k % step_fixed == 0)
            why[c] = "period"
            cand |= c
        if n_ack is not None and not last_acked:
            c = (k - s) >= n_ack
            why[c & (why == "")] = "retx"
            cand |= c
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
        if proto in ("dr", "dr+md", "dr+mdr"):
            q = quantize(tr, np.array([s]))
            px, py, _, _ = predict(q["x"][0], q["y"][0], q["psi"][0], q["v"][0], q["a"][0], q["omega"][0],
                                   tr["t"][k] - tr["t"][s], model)
            c = np.hypot(x[k] - px, y[k] - py) > eps
            why[c & (why == "")] = "dr"
            cand |= c
            if la > 0:
                fx, fy = predict_vec(x[k], y[k], psi[k], v[k], a[k], tr["omega"][k], la)
                cx, cy, _, _ = predict(q["x"][0], q["y"][0], q["psi"][0], q["v"][0], q["a"][0], q["omega"][0],
                                       tr["t"][k] - tr["t"][s] + la, model)
                c = np.hypot(fx - cx, fy - cy) > eps
                why[c & (why == "")] = "la"
                cand |= c
        if proto in ("md", "dr+md"):
            ok = (k - s) >= gap_md
            c = ok & ((np.abs(steer[k] - steer[s]) > dtheta) | (np.abs(a[k] - a[s]) > da))
            why[c & (why == "")] = "md"
            cand |= c
        if proto in ("mdr", "dr+mdr"):
            ok = (k - s) >= gap_md
            c = ok & ((np.abs(srate[k]) > rate_dtheta) | (np.abs(jerk[k]) > rate_jerk))
            why[c & (why == "")] = "mdr"
            cand |= c
        hit = np.flatnonzero(cand)
        if hit.size:
            j = k[hit[0]]
            reason = why[hit[0]]
        elif hi == s + hb and proto != "fixed":
            j, reason = hi, "heartbeat"
            if proto == "etsi":   # ETSI: the 1 s rule is checked on the 100 ms grid
                j = s + hb if (s + hb) % chk == 0 else min(((s + hb) // chk + 1) * chk, n - 1)
        else:
            break
        if j <= s or j > n - 1:
            break
        sent.append(j); cause.append(reason)
        last_acked = transmit(j) if channel is not None else True
        if ack_backoff and n_ack is not None:
            n_ack = n_ack0 if last_acked else (min(2 * n_ack, n_ack_cap) if reason == "retx" else n_ack)
        s = j
    if channel is not None:
        return np.array(sent), np.array(cause), np.array(dly), np.array(dlv), np.array(ackd)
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


class Channel:
    """Time-varying cellular channel used by the revision experiments (all parameters are stated assumptions).

    delay    'lte'       15 ms + LogNormal(ln 25 ms, 0.6), i.i.d. per message (same marginal as `network`)
             'lte_corr'  same marginal, but 70% of the log-delay variance is an Ornstein-Uhlenbeck process with a
                         2 s time constant (slowly varying congestion) and 30% is i.i.d. per message
    loss     ('iid', q)            each message lost independently with probability q
             ('ge', q, burst_s)    Gilbert-Elliott burst loss: a two-state continuous-time Markov chain whose bad
                                   state (mean duration burst_s) drops every packet; good-state mean duration is
                                   set so that the long-run fraction of time in the bad state is q
    handover (mean_interval_s, lo_s, hi_s) or None: Poisson handovers with an interruption ~ U(lo, hi); packets
             sent during an interruption are buffered and delivered after it ends (lossless handover)
    The downlink (ACKs) uses an independent draw of the same delay and loss models.
    """
    RES = 0.01

    def __init__(self, rng, duration, delay="lte", loss=("iid", 0.0), handover=None):
        self.rng, self.delay, self.loss = rng, delay, loss
        n = int(np.ceil((duration + 5.0) / self.RES)) + 1
        self.grid_n = n
        if delay == "lte_corr":
            a = np.exp(-self.RES / 2.0)
            e = rng.normal(0, np.sqrt(0.7) * 0.6 * np.sqrt(1 - a * a), n)
            z = np.empty(n); z[0] = rng.normal(0, np.sqrt(0.7) * 0.6)
            for i in range(1, n):
                z[i] = a * z[i - 1] + e[i]
            self.z = z
        self.bad = {}
        for side in ("up", "down"):
            if loss[0] == "ge":
                q, tb = loss[1], loss[2]
                tg = tb * (1 - q) / q
                b = np.zeros(n, bool); t, state = 0.0, rng.random() < q
                while t < n * self.RES:
                    dur = rng.exponential(tb if state else tg)
                    i0, i1 = int(t / self.RES), int(min(t + dur, n * self.RES) / self.RES)
                    b[i0:i1] = state
                    t += dur; state = not state
                self.bad[side] = b
        self.outages = []
        if handover:
            m, lo, hi = handover
            t = rng.exponential(m)
            while t < duration + 5.0:
                self.outages.append((t, t + rng.uniform(lo, hi)))
                t += rng.exponential(m)
        self.first = True

    def _delay(self, t):
        if self.delay == "ideal":
            d = 0.0
        elif self.delay == "lte":
            d = 0.015 + self.rng.lognormal(np.log(0.025), 0.6)
        elif self.delay == "lte_corr":
            zi = self.z[min(int(t / self.RES), self.grid_n - 1)]
            d = 0.015 + 0.025 * np.exp(zi + self.rng.normal(0, np.sqrt(0.3) * 0.6))
        else:
            d = float(self.delay)
        for a, b in self.outages:
            if a <= t < b:
                return (b - t) + d
        return d

    def _lost(self, t, side):
        if self.loss[0] == "iid":
            return self.rng.random() < self.loss[1]
        return bool(self.bad[side][min(int(t / self.RES), self.grid_n - 1)])

    def send(self, t):
        d = self._delay(t)
        ok = not self._lost(t, "up")
        if self.first:
            ok, self.first = True, False   # the session starts with a delivered (acknowledged) state
        return d, ok

    def ack(self, t):
        d = self._delay(t)
        self.last_ack_delay = d
        return not self._lost(t + d, "down")


_TRACE_CACHE = {}


def _load_trace(path):
    if path not in _TRACE_CACHE:
        a = np.loadtxt(path, dtype=np.int64)
        _TRACE_CACHE[path] = (np.sort(a).astype(float) / 1000.0, max(float(a.max()) / 1000.0, 1e-3))
    return _TRACE_CACHE[path]


class TraceChannel:
    """Trace-driven cellular channel (revision R2): replays measured LTE delivery-opportunity traces recorded while
    driving (Mahimahi format: one line per opportunity to deliver one packet of up to 1500 bytes, in ms; the trace
    loops, as in Mahimahi). Every telemetry message or ACK (< 1500 B) is one packet. One-way delay =
    base (fixed propagation/processing part, a stated assumption) + waiting time until the next unused delivery
    opportunity after the packet is sent, so capacity dips and outages recorded in the trace delay the packets.
    The queue is unbounded (Mahimahi's default), so the channel itself never drops a packet; optional extra loss
    ('iid', q). Uplink and downlink use their own traces and independent random start offsets.
    With rtt_aware=True an ACK that arrives after the edge's ACK timeout counts as missing."""
    rtt_aware = True

    def __init__(self, rng, up_path, down_path, base=0.015, loss=("iid", 0.0)):
        self.rng, self.base, self.loss = rng, base, loss
        self.tr = {"up": _load_trace(up_path), "down": _load_trace(down_path)}
        self.off = {k: rng.uniform(0, v[1]) for k, v in self.tr.items()}
        self.used = {"up": set(), "down": set()}
        self.first = True
        self.last_ack_delay = 0.0

    def _wait(self, t, side):
        a, per = self.tr[side]
        tt = t + self.base + self.off[side]
        cyc = int(np.floor(tt / per))
        i = int(np.searchsorted(a, tt - cyc * per, "left"))
        while True:
            if i >= len(a):
                cyc, i = cyc + 1, 0
            key = cyc * len(a) + i
            if key not in self.used[side]:
                self.used[side].add(key)
                return cyc * per + a[i] - self.off[side] - t
            i += 1

    def send(self, t):
        d = self._wait(t, "up")
        ok = not (self.loss[1] > 0 and self.rng.random() < self.loss[1])
        if self.first:
            ok, self.first = True, False
        return d, ok

    def ack(self, t):
        d = self._wait(t, "down")
        self.last_ack_delay = d
        return not (self.loss[1] > 0 and self.rng.random() < self.loss[1])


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


def normalize_rx(msgs):
    """Cloud-side message handling (revision R2, comment M5): order received states by their generation timestamp
    (not by arrival) and keep one copy of each generation timestamp, so out-of-order, late, duplicated and
    retransmitted packets cannot corrupt the log. Retransmissions carry a fresh state with a new timestamp, so they
    are ordinary messages; an exact duplicate (same vehicle and timestamp) carries the same content and is dropped."""
    o = np.argsort(msgs["t"], kind="stable")
    keep = np.ones(len(o), bool)
    keep[1:] = np.diff(msgs["t"][o]) > 0
    return {k: v[o][keep] for k, v in msgs.items()}


def cloud_offline(tr, msgs, method="hermite", model="ctra"):
    """Reconstruct the full 50 Hz trajectory from all received messages (post-hoc digital-twin log)."""
    msgs = normalize_rx(msgs)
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
