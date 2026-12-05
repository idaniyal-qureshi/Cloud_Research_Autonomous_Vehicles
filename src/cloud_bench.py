"""Cloud digital-twin service micro-benchmarks and a UDP loopback ingestion test.

Measures, on this machine: CPU time to ingest one telemetry message (decode + twin update),
to answer one real-time twin query (dead-reckoning to 'now'), and to reconstruct one second of
50 Hz trajectory; plus sustained UDP datagrams/s for a single-process ingestion server.
"""
import json
import os
import socket
import struct
import threading
import time

import numpy as np

from telemetry import WIRE_FMT, decode, encode, predict

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


class CloudTwin:
    def __init__(self):
        self.last = {}
        self.log = {}

    def ingest(self, buf):
        vid, seq, s = decode(buf)
        cur = self.last.get(vid)
        if cur is None or s["t"] >= cur["t"]:   # drop out-of-order states for the live twin
            self.last[vid] = s
        self.log.setdefault(vid, []).append(s)

    def query(self, vid, t_now):
        s = self.last[vid]
        x, y, _, _ = predict(s["x"], s["y"], s["psi"], s["v"], s["a"], s["omega"],
                             np.array([t_now - s["t"]]))
        return x[0], y[0]

    def reconstruct(self, vid, t_grid):
        L = self.log[vid]
        mt = np.array([s["t"] for s in L])
        # order by generation time, drop duplicates (out-of-order / duplicated / late packets, comment M5)
        o = np.argsort(mt, kind="stable")
        keep = np.ones(len(o), bool); keep[1:] = np.diff(mt[o]) > 0
        L = [L[i] for i in o[keep]]; mt = mt[o][keep]
        out = np.empty((len(t_grid), 2))
        seg = np.clip(np.searchsorted(mt, t_grid, side="right") - 1, 0, len(L) - 2)
        for k, tq in enumerate(t_grid):
            a, b = L[seg[k]], L[seg[k] + 1]
            h = b["t"] - a["t"]
            u = (tq - a["t"]) / h
            h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u
            h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
            out[k, 0] = h00 * a["x"] + h10 * h * a["v"] * np.cos(a["psi"]) + h01 * b["x"] + h11 * h * b["v"] * np.cos(b["psi"])
            out[k, 1] = h00 * a["y"] + h10 * h * a["v"] * np.sin(a["psi"]) + h01 * b["y"] + h11 * h * b["v"] * np.sin(b["psi"])
        return out


def _msgs(n, n_veh=1000):
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        s = dict(t=i * 0.001, x=rng.uniform(-1e4, 1e4), y=rng.uniform(-1e4, 1e4), psi=rng.uniform(-3, 3),
                 v=rng.uniform(0, 35), a=rng.uniform(-2, 2), omega=rng.uniform(-0.5, 0.5), steer=rng.uniform(-90, 90))
        out.append(encode(i % n_veh, i, s))
    return out


def micro(n=100_000):
    msgs = _msgs(n)
    tw = CloudTwin()
    t0 = time.process_time()
    for b in msgs:
        tw.ingest(b)
    ingest_us = (time.process_time() - t0) / n * 1e6
    vids = list(tw.last.keys())
    t0 = time.process_time()
    for k in range(20_000):
        tw.query(vids[k % len(vids)], 200.0)
    query_us = (time.process_time() - t0) / 20_000 * 1e6
    # reconstruct 1 s of 50 Hz states for one vehicle from a 1 Hz log
    tw2 = CloudTwin()
    for i in range(61):
        tw2.ingest(encode(1, i, dict(t=float(i), x=30.0 * i, y=0.0, psi=0.0, v=30.0, a=0.0, omega=0.0, steer=0.0)))
    grid = np.arange(0, 60, 0.02)
    t0 = time.process_time()
    tw2.reconstruct(1, grid)
    recon_us_per_s = (time.process_time() - t0) / 60 * 1e6
    return dict(ingest_us_per_msg=ingest_us, query_us=query_us, recon_us_per_vehicle_second=recon_us_per_s)


def udp_loopback(n=200_000, n_veh=1000):
    msgs = _msgs(20_000, n_veh)
    tw = CloudTwin()
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    got = [0]
    cpu = [0.0]
    stop = threading.Event()

    def server():
        srv.settimeout(0.5)
        t0 = time.thread_time()
        while not stop.is_set():
            try:
                b = srv.recv(64)
            except socket.timeout:
                continue
            tw.ingest(b)
            got[0] += 1
        cpu[0] = time.thread_time() - t0

    th = threading.Thread(target=server)
    th.start()
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.perf_counter()
    sent = 0
    rate = 20_000  # datagrams/s offered load (paced)
    while sent < n:
        burst = msgs[sent % len(msgs): sent % len(msgs) + 200]
        for b in burst:
            cli.sendto(b, ("127.0.0.1", port))
        sent += len(burst)
        lag = sent / rate - (time.perf_counter() - t0)
        if lag > 0:
            time.sleep(lag)
    time.sleep(1.0)
    stop.set()
    th.join()
    wall = time.perf_counter() - t0
    return dict(offered_dgram_per_s=rate, sent=sent, received=got[0], loss_frac=1 - got[0] / sent,
                wall_s=wall, server_cpu_s=cpu[0], server_cpu_us_per_msg=cpu[0] / max(got[0], 1) * 1e6,
                datagram_bytes=struct.calcsize(WIRE_FMT))


if __name__ == "__main__":
    res = dict(micro=micro(), udp=udp_loopback())
    import platform
    res["platform"] = dict(python=platform.python_version(), machine=platform.machine(),
                           processor=platform.processor(), cpus=os.cpu_count())
    with open(os.path.join(OUT, "cloud_bench.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
