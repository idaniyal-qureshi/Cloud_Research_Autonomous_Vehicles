"""Trajectory sources for the telemetry experiments.

Every trajectory is a dict of 1-D arrays sampled at the edge rate (50 Hz):
  t [s], x, y [m, local ENU], psi [rad], v [m/s], a [m/s^2], omega [rad/s],
  steer_deg [steering-wheel angle, deg], plus 'name' and 'scenario'.
"""
from __future__ import annotations

import os
import zlib

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

DT = 0.02          # 50 Hz edge sampling (the fixed-rate baseline of the approved proposal)
WHEELBASE = 2.7    # m
STEER_RATIO = 15.0 # steering-wheel / road-wheel
# Driver/road micro-variability, calibrated so that the high-frequency (>~0.5 Hz) std of yaw rate,
# acceleration and steering of the synthetic highway traces matches the real comma2k19 segment.
HP_KAPPA_HW = 1.5e-4     # 1/m
HP_KAPPA_URBAN = 4e-4    # 1/m
HP_ACC = 0.15            # m/s^2
LOC_NOISE = 0.01         # m, std of the onboard localisation jitter (cm-level AV localisation)
LOC_TAU = 0.3            # s, its correlation time


def _finish(t, x, y, psi, v, a, omega, steer_deg, name, scenario):
    return dict(t=t, x=x, y=y, psi=np.unwrap(psi), v=v, a=a, omega=omega, steer_deg=steer_deg,
                name=name, scenario=scenario)


# ---------------------------------------------------------------------------------------------
# Synthetic scenario suite (kinematic bicycle model, integrated at 1 kHz, output at 50 Hz)
# ---------------------------------------------------------------------------------------------
def _ou(rng, n, dt, tau, sigma):
    """Ornstein-Uhlenbeck noise with time constant tau and stationary std sigma."""
    out = np.zeros(n)
    alpha = np.exp(-dt / tau)
    s = sigma * np.sqrt(1 - alpha ** 2)
    e = rng.normal(0, s, n)
    for i in range(1, n):
        out[i] = alpha * out[i - 1] + e[i]
    return out


def _smoothstep(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def _integrate(kappa, acc, v0, dt_sim, decim, name, scenario, vmax=40.0):
    n = len(kappa)
    x = np.zeros(n); y = np.zeros(n); psi = np.zeros(n); v = np.zeros(n)
    v[0] = v0
    for i in range(1, n):
        v[i] = min(max(v[i - 1] + acc[i - 1] * dt_sim, 0.0), vmax)
        psi[i] = psi[i - 1] + v[i - 1] * kappa[i - 1] * dt_sim
        x[i] = x[i - 1] + v[i - 1] * np.cos(psi[i - 1]) * dt_sim
        y[i] = y[i - 1] + v[i - 1] * np.sin(psi[i - 1]) * dt_sim
    t = np.arange(n) * dt_sim
    a_eff = np.gradient(v, dt_sim)
    omega = v * kappa
    steer = np.degrees(np.arctan(WHEELBASE * kappa)) * STEER_RATIO
    sl = slice(0, n, decim)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    m = len(t[sl])
    nx = _ou(rng, m, dt_sim * decim, LOC_TAU, LOC_NOISE)
    ny = _ou(rng, m, dt_sim * decim, LOC_TAU, LOC_NOISE)
    tr = _finish(t[sl], x[sl] + nx, y[sl] + ny, psi[sl], v[sl], a_eff[sl], omega[sl], steer[sl], name, scenario)
    tr["x_true"], tr["y_true"] = x[sl].copy(), y[sl].copy()   # noise-free ground truth (revision, comment 3)
    return tr


def synth_highway_cruise(seed, duration=120.0):
    """Straight / gently curved motorway at ~30 m/s with small steering and throttle corrections."""
    rng = np.random.default_rng(seed)
    dt_sim, decim = 0.001, 20
    n = int(duration / dt_sim)
    t = np.arange(n) * dt_sim
    # road curvature: piecewise segments, radius 1.5-4 km or straight, smooth transitions
    kappa_road = np.zeros(n)
    seg_start = 0.0
    k_prev = 0.0
    while seg_start < duration:
        seg_len = rng.uniform(15, 35)
        k_new = 0.0 if rng.random() < 0.5 else rng.choice([-1, 1]) / rng.uniform(1500, 4000)
        u = _smoothstep((t - seg_start) / 5.0)
        mask = t >= seg_start
        kappa_road[mask] = (k_prev + (k_new - k_prev) * u)[mask]
        k_prev = k_new
        seg_start += seg_len
    kappa = kappa_road + _ou(rng, n, dt_sim, 1.5, 3e-5) + _ou(rng, n, dt_sim, 0.5, HP_KAPPA_HW)  # lane keeping
    acc = _ou(rng, n, dt_sim, 3.0, 0.12) + _ou(rng, n, dt_sim, 0.5, HP_ACC)                     # throttle
    return _integrate(kappa, acc, rng.uniform(27, 33), dt_sim, decim, f"hw_cruise_s{seed}", "highway_cruise")


def synth_highway_lanechange(seed, duration=120.0):
    """Motorway with lane changes (3.5 m over 4-6 s) and overtaking accelerations."""
    rng = np.random.default_rng(seed + 1000)
    dt_sim, decim = 0.001, 20
    n = int(duration / dt_sim)
    t = np.arange(n) * dt_sim
    v_nom = rng.uniform(24, 30)
    kappa = _ou(rng, n, dt_sim, 1.5, 3e-5) + _ou(rng, n, dt_sim, 0.5, HP_KAPPA_HW)
    acc = _ou(rng, n, dt_sim, 3.0, 0.12) + _ou(rng, n, dt_sim, 0.5, HP_ACC)
    tc = rng.uniform(6, 12)
    while tc < duration - 10:
        T = rng.uniform(4, 6)
        side = rng.choice([-1, 1])
        lat = 3.5
        # curvature of a sinusoidal lateral profile y = lat/2 (1 - cos(pi s/T)) -> y'' along path / v^2
        mask = (t >= tc) & (t < tc + T)
        s = (t[mask] - tc)
        kappa[mask] += side * (lat / 2) * (np.pi / T) ** 2 * np.cos(np.pi * s / T) / v_nom ** 2 * 1.0
        # an overtaking manoeuvre accelerates during the lane change half of the time
        if rng.random() < 0.5:
            acc[mask] += 0.8 * np.sin(np.pi * s / T)
        tc += T + rng.uniform(6, 14)
    return _integrate(kappa, acc, v_nom, dt_sim, decim, f"hw_lanechange_s{seed}", "highway_lanechange")


def synth_urban(seed, duration=180.0):
    """Urban grid: stop-and-go at intersections, 90-degree turns (R 8-15 m), 30-50 km/h links."""
    rng = np.random.default_rng(seed + 2000)
    dt_sim, decim = 0.001, 20
    n = int(duration / dt_sim)
    kappa = np.zeros(n)
    acc = np.zeros(n)
    i = 0
    v = 0.0
    cruise = rng.uniform(9, 14)
    phase = "accel"
    straight_left = rng.uniform(60, 150)
    hold = 0.0
    turn = None
    while i < n:
        if phase == "accel":
            acc[i] = 1.5 * (1 - (v / cruise) ** 2) if v < cruise else 0.0
            if v >= cruise * 0.98:
                phase = "cruise"
        elif phase == "cruise":
            acc[i] = 0.0
        elif phase == "brake":
            acc[i] = -2.0 if v > target_v else 0.0
            if v <= target_v + 1e-3:
                phase = "stop" if target_v == 0 else "turn"
                hold = rng.uniform(2, 15) if target_v == 0 else 0.0
                if phase == "turn":
                    R = rng.uniform(8, 15)
                    turn = dict(R=R, side=rng.choice([-1, 1]), arc=np.pi / 2 * R, done=0.0)
        elif phase == "stop":
            acc[i] = 0.0
            v = 0.0
            hold -= dt_sim
            if hold <= 0:
                phase = "accel"
                straight_left = rng.uniform(60, 150)
                cruise = rng.uniform(9, 14)
        if phase == "turn":
            # clothoid-like entry/exit: curvature ramps over the first/last 25% of the arc
            u = turn["done"] / turn["arc"]
            ramp = _smoothstep(min(u, 1 - u) / 0.25)
            kappa[i] = turn["side"] / turn["R"] * ramp
            acc[i] = 0.3
            turn["done"] += v * dt_sim
            if turn["done"] >= turn["arc"]:
                phase = "accel"
                straight_left = rng.uniform(60, 150)
        if phase in ("accel", "cruise"):
            straight_left -= v * dt_sim
            braking_dist = v * v / (2 * 2.0) + 2.0
            if straight_left <= braking_dist:
                target_v = 0.0 if rng.random() < 0.4 else rng.uniform(4.5, 6.5)
                phase = "brake"
        v = max(v + acc[i] * dt_sim, 0.0)
        i += 1
    # driver noise on top of the scripted controls
    kappa += _ou(rng, n, dt_sim, 0.5, HP_KAPPA_URBAN)
    acc += _ou(rng, n, dt_sim, 0.5, HP_ACC) * (np.cumsum(acc) * dt_sim > 0.5)
    return _integrate(kappa, acc, 0.0, dt_sim, decim, f"urban_s{seed}", "urban")


# ---------------------------------------------------------------------------------------------
# Real data: comma2k19 example segment (California highway commute, 2018)
# ---------------------------------------------------------------------------------------------
COMMA_DIR = os.environ.get("COMMA_SEG", os.path.join(
    os.path.dirname(__file__), "..", "..", "ext", "comma2k19", "Example_1",
    "b0c9d2329ad1606b|2018-08-02--08-34-47", "40"))


def _ecef_to_enu(p, ref):
    x, y, z = ref
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, np.hypot(x, y) * (1 - 6.69437999014e-3))  # first-order geodetic latitude
    for _ in range(5):  # iterate to the geodetic latitude
        N = 6378137.0 / np.sqrt(1 - 6.69437999014e-3 * np.sin(lat) ** 2)
        lat = np.arctan2(z + 6.69437999014e-3 * N * np.sin(lat), np.hypot(x, y))
    d = p - ref
    R = np.array([[-np.sin(lon), np.cos(lon), 0],
                  [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
                  [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]])
    return d @ R.T


def comma_segment(seg_dir=None, name="comma2k19_ex1", scenario="real_highway"):
    """Real 60 s segment: fused global pose (20 Hz) + CAN steering/speed (~83 Hz), resampled to 50 Hz."""
    seg_dir = seg_dir or COMMA_DIR
    ld = lambda rel: np.load(os.path.join(seg_dir, rel), allow_pickle=False)
    ft = ld("global_pose/frame_times")
    pos = ld("global_pose/frame_positions")
    vel = ld("global_pose/frame_velocities")
    enu = _ecef_to_enu(pos, pos[0])
    venu = _ecef_to_enu(vel + pos[0], pos[0])
    t0 = ft[0]
    tq = np.arange(0, ft[-1] - t0, DT)
    sx = CubicSpline(ft - t0, enu[:, 0]); sy = CubicSpline(ft - t0, enu[:, 1])
    vx = np.interp(tq, ft - t0, venu[:, 0]); vy = np.interp(tq, ft - t0, venu[:, 1])
    x, y = sx(tq), sy(tq)
    v = np.hypot(vx, vy)
    psi = np.unwrap(np.arctan2(vy, vx))
    psi = uniform_filter1d(psi, 5)
    v_s = uniform_filter1d(v, 15)  # 0.3 s smoothing of the differentiated speed
    a = np.gradient(v_s, DT)
    omega = uniform_filter1d(np.gradient(psi, DT), 15)
    st_t = ld("processed_log/CAN/steering_angle/t") - t0
    st_v = ld("processed_log/CAN/steering_angle/value")
    steer = np.interp(tq, st_t, st_v)
    return _finish(tq, x, y, psi, v, a, omega, steer, name, scenario)


COMMA_MORE = os.environ.get("COMMA_MORE", os.path.join(os.path.dirname(__file__), "..", "ext", "comma_more"))


def comma_more_segments(min_dur=50.0):
    """All fetched comma2k19 segments (see fetch_comma_segments.py), classified by mean speed:
    real_hw (>= 22 m/s), real_mid (10-22 m/s), real_low (< 10 m/s). Segments shorter than min_dur seconds,
    with non-finite values, or with pose gaps > 0.5 s are skipped (reported in the returned 'skipped' list)."""
    import csv
    idx = os.path.join(COMMA_MORE, "index.csv")
    out, skipped = [], []
    if not os.path.exists(idx):
        return out, skipped
    for r in csv.DictReader(open(idx)):
        d = os.path.join(COMMA_MORE, r["path"])
        name = f"c2k19_{r['route'].split('|')[-1]}_{r['segment']}"
        try:
            ft = np.load(os.path.join(d, "global_pose/frame_times"), allow_pickle=False)
            if ft[-1] - ft[0] < min_dur or np.max(np.diff(ft)) > 0.5:
                skipped.append((name, "short or gap")); continue
            tr = comma_segment(d, name, "real")
        except Exception as e:  # noqa: BLE001 - report and skip malformed segments
            skipped.append((name, f"load error {type(e).__name__}")); continue
        if not all(np.all(np.isfinite(tr[k])) for k in ("x", "y", "psi", "v", "a", "omega", "steer_deg")):
            skipped.append((name, "non-finite")); continue
        vm = float(np.mean(tr["v"]))
        tr["scenario"] = "real_hw" if vm >= 22 else ("real_mid" if vm >= 10 else "real_low")
        out.append(tr)
    return out, skipped


NGSIM_DIR = os.environ.get("NGSIM_DIR", os.path.join(os.path.dirname(__file__), "..", "ext", "ngsim"))
FT = 0.3048


def ngsim_trajectories(site, min_dur=30.0, min_dist=50.0, max_n=None, seed=0):
    """Urban arterial trajectories from NGSIM (see fetch_ngsim.py). Video-derived 10 Hz positions [ft].

    Pre-processing (all stated in the paper):
      * cars only (v_class == 2); one record per (vehicle_id, global_time) is required: NGSIM reuses vehicle_id
        values, so a track is cut at time gaps > 0.15 s and any track that contains two simultaneous records with
        the same vehicle_id is discarded as ambiguous;
      * tracks shorter than min_dur s or travelling less than min_dist m are discarded;
      * positions are smoothed with a Savitzky-Golay filter (2.1 s window, cubic) because raw video positions are
        noisy, then a cubic spline gives 50 Hz samples; heading = direction of the smoothed velocity, held
        constant while the speed is below 0.5 m/s; tracks whose smoothed speed exceeds 30 m/s or acceleration
        exceeds 8 m/s^2 or yaw rate exceeds 2 rad/s are discarded as tracking errors;
      * NGSIM has no steering signal: steer_deg is 0, so only protocols without trigger B are evaluated.
    max_n: if given, a deterministic random subset (seed) of the valid tracks is returned."""
    import pandas as pd
    from scipy.signal import savgol_filter
    p = os.path.join(NGSIM_DIR, f"ngsim_{site}.csv")
    if not os.path.exists(p):
        return [], {}
    d = pd.read_csv(p, usecols=["vehicle_id", "global_time", "global_x", "global_y", "v_class"])
    d = d[d.v_class == 2].sort_values(["vehicle_id", "global_time"], kind="mergesort")
    gap = d.groupby("vehicle_id").global_time.diff()
    d["track"] = (gap.isna() | (gap > 150)).cumsum()
    dup_tracks = set(d.loc[d.duplicated(["vehicle_id", "global_time"], keep=False), "track"])
    stats = dict(tracks=int(d.track.nunique()), ambiguous=len(dup_tracks), short=0, implausible=0)
    out = []
    for tid, g in d.groupby("track", sort=True):
        if tid in dup_tracks:
            continue
        ts = (g.global_time.to_numpy() - g.global_time.iloc[0]) / 1000.0
        X, Y = g.global_x.to_numpy() * FT, g.global_y.to_numpy() * FT
        if ts[-1] < min_dur or len(ts) < 25 or np.hypot(X[-1] - X[0], Y[-1] - Y[0]) < min_dist:
            stats["short"] += 1; continue
        X = savgol_filter(X - X[0], 21, 3); Y = savgol_filter(Y - Y[0], 21, 3)
        tq = np.arange(0, ts[-1], DT)
        sx, sy = CubicSpline(ts, X), CubicSpline(ts, Y)
        x, y = sx(tq), sy(tq)
        vx, vy = sx(tq, 1), sy(tq, 1)
        v = np.hypot(vx, vy)
        # heading over travelled distance: direction of the chord from 1.5 m behind to 1.5 m ahead along the path,
        # so it is held while stopped and not driven by video jitter at crawling speed
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        su, iu = np.unique(s, return_index=True)
        sb, sf = np.clip(s - 1.5, 0, s[-1]), np.clip(s + 1.5, 0, s[-1])
        psi = np.unwrap(np.arctan2(np.interp(sf, su, y[iu]) - np.interp(sb, su, y[iu]),
                                   np.interp(sf, su, x[iu]) - np.interp(sb, su, x[iu])))
        psi = uniform_filter1d(psi, 15)
        a = np.gradient(uniform_filter1d(v, 15), DT)
        omega = uniform_filter1d(np.gradient(psi, DT), 15)
        if v.max() > 30 or np.abs(a).max() > 8 or np.abs(omega).max() > 2.0:
            stats["implausible"] += 1; continue
        name = f"ngsim_{site}_{int(g.vehicle_id.iloc[0])}_{int(g.global_time.iloc[0])}"
        out.append(_finish(tq, x, y, psi, v, a, omega, np.zeros_like(tq), name, f"ngsim_{site}"))
    stats["valid"] = len(out)
    if max_n is not None and len(out) > max_n:
        pick = np.sort(np.random.default_rng(seed).choice(len(out), max_n, replace=False))
        out = [out[i] for i in pick]
    stats["used"] = len(out)
    return out, stats


def build_suite(n_seeds=10):
    suite = []
    for s in range(n_seeds):
        suite.append(synth_highway_cruise(s))
        suite.append(synth_highway_lanechange(s))
        suite.append(synth_urban(s))
    suite.append(comma_segment())
    return suite
