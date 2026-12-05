"""Download the two urban-arterial sites of the NGSIM vehicle-trajectory dataset (US DOT, public domain).

Source: https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj
Only the columns the experiments need are requested, through the Socrata API, in pages.

Usage: python fetch_ngsim.py <out_dir>        -> <out_dir>/ngsim_<site>.csv for site in {lankershim, peachtree}
"""
import os
import sys
import time
import urllib.parse
import urllib.request

API = "https://data.transportation.gov/resource/8ect-6jqj.csv"
COLS = "vehicle_id,frame_id,global_time,global_x,global_y,v_vel,v_acc,v_class,int_id,section_id,direction,movement,location"
PAGE = 200_000


def fetch(site, out):
    path = os.path.join(out, f"ngsim_{site}.csv")
    if os.path.exists(path):
        print("exists", path); return
    tmp = path + ".part"
    offset, first = 0, True
    with open(tmp, "w", encoding="utf8", newline="") as f:
        while True:
            q = {"$select": COLS, "$where": f"location='{site}'", "$order": "vehicle_id,global_time,frame_id",
                 "$limit": str(PAGE), "$offset": str(offset)}
            url = API + "?" + urllib.parse.urlencode(q)
            for attempt in range(5):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "etat-dt-reproduction/1.0"})
                    body = urllib.request.urlopen(req, timeout=300).read().decode("utf8")
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", attempt, e, flush=True); time.sleep(5)
            else:
                raise RuntimeError("download failed")
            lines = body.splitlines()
            if len(lines) <= 1:
                break
            f.write("\n".join(lines if first else lines[1:]) + "\n")
            first = False
            offset += len(lines) - 1
            print(site, offset, flush=True)
            if len(lines) - 1 < PAGE:
                break
    os.replace(tmp, path)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for site in ("peachtree", "lankershim"):
        fetch(site, out)
