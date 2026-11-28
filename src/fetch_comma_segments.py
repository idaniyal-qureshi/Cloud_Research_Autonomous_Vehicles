"""Fetch the pose and CAN-steering arrays of many comma2k19 segments without downloading the 9 GB chunk zips.

The public dataset (https://huggingface.co/datasets/commaai/comma2k19, MIT) stores each chunk as one large ZIP.
HTTP range requests are used to read the ZIP central directory and then only the five small arrays per segment that
the experiments need (global_pose/frame_times, frame_positions, frame_velocities, CAN steering_angle t/value).

Usage: python fetch_comma_segments.py <out_dir> <chunk_no> [<chunk_no> ...]
Writes <out_dir>/<chunk>/<route>/<segment>/... and <out_dir>/index.csv (one row per complete segment).
"""
import csv
import os
import struct
import sys
import urllib.request
import zlib

BASE = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_{}.zip"
NEED = ("global_pose/frame_times", "global_pose/frame_positions", "global_pose/frame_velocities",
        "processed_log/CAN/steering_angle/t", "processed_log/CAN/steering_angle/value")
UA = {"User-Agent": "etat-dt-reproduction/1.0"}


def rng(url, start, end):
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def size_of(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def central_directory(url):
    n = size_of(url)
    tail = rng(url, n - 65536 - 22, n - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:          # ZIP64
        j = tail.rfind(b"PK\x06\x06")
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    cd = rng(url, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        loff = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode("utf8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):                                 # ZIP64 extended information
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals = list(struct.unpack("<" + "Q" * (hlen // 8), extra[q + 4:q + 4 + 8 * (hlen // 8)]))
                if usize == 0xFFFFFFFF: usize = vals.pop(0)
                if csize == 0xFFFFFFFF: csize = vals.pop(0)
                if loff == 0xFFFFFFFF: loff = vals.pop(0)
            q += 4 + hlen
        out[name] = (meth, csize, usize, loff)
        p += 46 + nlen + elen + clen
    return out


def read_member(url, meth, csize, loff):
    hdr = rng(url, loff, loff + 29)
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = loff + 30 + nlen + elen
    data = rng(url, start, start + csize - 1) if csize else b""
    if meth == 0:
        return data
    if meth == 8:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported compression {meth}")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rows = []
    for chunk in sys.argv[2:]:
        url = BASE.format(chunk)
        cd = central_directory(url)
        segs = sorted({n.rsplit("/global_pose/frame_times", 1)[0] for n in cd if n.endswith("global_pose/frame_times")})
        print(f"Chunk_{chunk}: {len(segs)} segments", flush=True)

        def fetch(s):
            names = [f"{s}/{k}" for k in NEED]
            if not all(n in cd for n in names):
                return None
            parts = s.split("/")
            route, seg = parts[-2], parts[-1]
            dst = os.path.join(out, f"Chunk_{chunk}", route.replace("|", "_"), seg)
            if not os.path.exists(os.path.join(dst, NEED[-1])):
                for k, n in zip(NEED, names):
                    meth, csize, _, loff = cd[n]
                    blob = read_member(url, meth, csize, loff)
                    os.makedirs(os.path.dirname(os.path.join(dst, k)), exist_ok=True)
                    with open(os.path.join(dst, k), "wb") as f:
                        f.write(blob)
            return dict(chunk=chunk, route=route, segment=seg, path=os.path.relpath(dst, out))

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            rows += [r for r in ex.map(fetch, segs) if r]
        print(f"Chunk_{chunk}: fetched {sum(r['chunk'] == chunk for r in rows)} segments", flush=True)
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chunk", "route", "segment", "path"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
