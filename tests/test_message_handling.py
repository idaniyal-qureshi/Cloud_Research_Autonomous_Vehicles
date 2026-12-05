"""Revision R2, comment M5: cloud handling of out-of-order, late, duplicated and retransmitted messages.

Run: python tests/test_message_handling.py   (exits non-zero on failure)

1. Simulation path: the offline (logged) twin must be identical whether the received messages are given in generation
   order, in a random arrival order, or with random exact duplicates; the live twin must be identical with duplicates
   and must never move back to an older state when an old message arrives late.
2. Deployable path (cloud_bench.CloudTwin, real wire encoding): ingesting the packets shuffled and with duplicates
   gives the same live state and the same reconstruction as ingesting them in order.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cloud_bench import CloudTwin  # noqa: E402
from telemetry import cloud_offline, cloud_online, encode, quantize, run_edge  # noqa: E402
from trajectories import synth_urban  # noqa: E402


def main():
    rng = np.random.default_rng(1)
    tr = synth_urban(3)
    idx, _ = run_edge(tr, "dr", eps=0.1)
    msgs = quantize(tr, idx)
    n = len(idx)
    delay = 0.015 + rng.lognormal(np.log(0.025), 0.6, n)
    late = rng.random(n) < 0.05                       # 5% of messages arrive 0.2-1.5 s late (after newer ones)
    delay[late] += rng.uniform(0.2, 1.5, late.sum())
    t_arr = msgs["t"] + delay
    ok = True

    # 1a. offline twin: arrival order and duplicates do not matter
    base_x, base_y = cloud_offline(tr, msgs)
    perm = rng.permutation(n)
    dup = rng.random(n) < 0.2                          # 20% of messages duplicated
    sel = np.concatenate([perm, np.flatnonzero(dup)])
    shuffled = {k: v[sel] for k, v in msgs.items()}
    sx, sy = cloud_offline(tr, shuffled)
    ok &= np.array_equal(base_x, sx) and np.array_equal(base_y, sy)
    print("offline twin unchanged by reordering + duplicates:", np.array_equal(base_x, sx) and np.array_equal(base_y, sy))

    # 1b. live twin: duplicates (arriving later than the original) change nothing
    lx, ly = cloud_online(tr, msgs, t_arr)
    t_dup = np.concatenate([t_arr, t_arr[dup] + rng.uniform(0.0, 0.5, dup.sum())])
    msel = np.concatenate([np.arange(n), np.flatnonzero(dup)])
    dx, dy = cloud_online(tr, {k: v[msel] for k, v in msgs.items()}, t_dup)
    same = np.allclose(lx, dx, equal_nan=True) and np.allclose(ly, dy, equal_nan=True)
    ok &= same
    print("live twin unchanged by duplicates:", same)

    # 1c. live twin never uses an older state than one it already has (late messages are ignored live)
    #     reference: at every tick the live twin holds the newest-generated state among those already arrived
    zx, zy = cloud_online(tr, msgs, t_arr, est="zoh")
    ex = np.full(len(tr["t"]), np.nan); ey = ex.copy()
    for k, tk in enumerate(tr["t"]):
        arrived = np.flatnonzero(t_arr <= tk)
        if arrived.size:
            j = arrived[np.argmax(msgs["t"][arrived])]
            ex[k], ey[k] = msgs["x"][j], msgs["y"][j]
    mono = np.array_equal(zx, ex, equal_nan=True) and np.array_equal(zy, ey, equal_nan=True)
    ok &= bool(mono)
    print("late messages:", int(late.sum()), "of", n, "; live twin always uses the newest-generated arrived state:",
          bool(mono))

    # 2. deployable cloud service with the real 28-byte wire format
    pk = [encode(7, i, {k: msgs[k][i] for k in msgs}) for i in range(n)]
    a, b = CloudTwin(), CloudTwin()
    for p in pk:
        a.ingest(p)
    for i in sel:
        b.ingest(pk[i])
    grid = np.arange(tr["t"][0], msgs["t"][-1], 0.02)
    ra, rb = a.reconstruct(7, grid), b.reconstruct(7, grid)
    eq = np.array_equal(ra, rb) and a.last[7] == b.last[7] and np.all(np.isfinite(rb))
    ok &= eq
    print("CloudTwin (wire format) unchanged by reordering + duplicates:", eq)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
