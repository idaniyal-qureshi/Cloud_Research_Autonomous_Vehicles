#!/usr/bin/env bash
# Regenerate every number, table and figure of the paper (CPU only).
# Works on Linux/macOS and on Windows (Git Bash). The first version took about 12 minutes on a 4-core laptop;
# the revisions add many more runs (the 16,434 NGSIM urban runs dominate the runtime).
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
EXT="$ROOT/ext"
mkdir -p "$EXT" results/tables figures
PY="${PYTHON:-python}"

# 1) External inputs at pinned commits
if [ ! -d "$EXT/CAM-model" ]; then git clone https://github.com/msepulcre/CAM-model "$EXT/CAM-model"; fi
(cd "$EXT/CAM-model" && git checkout -q 1570cdbafd94f9cef051cecca02a51231cf09f28)
if [ ! -d "$EXT/comma2k19" ]; then git clone --no-checkout https://github.com/commaai/comma2k19 "$EXT/comma2k19"; fi
# The comma2k19 segment folder name contains '|', which Windows cannot create, so the segment's files
# are extracted from the pinned commit into ext/comma_seg40 on every platform.
C=4c7f1a6e1957745beadc1def0e7225f559b09a2a
P='Example_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40'
if [ ! -f "$EXT/comma_seg40/global_pose/frame_positions" ]; then
  (cd "$EXT/comma2k19" && git ls-tree -r --name-only "$C" -- "$P" | while IFS= read -r f; do
     rel="${f#$P/}"; mkdir -p "$EXT/comma_seg40/$(dirname "$rel")"; git cat-file blob "$C:$f" > "$EXT/comma_seg40/$rel"; done)
fi
export CAM_MODEL_REPO="$EXT/CAM-model"
export COMMA_SEG="$EXT/comma_seg40"
if command -v cygpath >/dev/null 2>&1; then
  export CAM_MODEL_REPO="$(cygpath -w "$CAM_MODEL_REPO")"; export COMMA_SEG="$(cygpath -w "$COMMA_SEG")"
fi
export PYTHONIOENCODING=utf-8

$PY -m pip install -q -r requirements.txt
cd src
# 2) Reproduction of the base article's CAM models (5 seeds)
for s in 2020 2021 2022 2023 2024; do SEED=$s $PY reproduce_base.py > ../results/log_repro_seed$s.txt; done
$PY - <<'E'
import glob, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('../results/repro_table2_seed*.csv'))])
g = d.groupby(['m','profile','scenario'], sort=False).agg(
    paper_KL=('paper_KL','first'), KL_mean=('repro_KL','mean'), KL_sd=('repro_KL','std'),
    paper_delta=('paper_delta','first'), max_mean=('repro_maxabs','mean'), max_sd=('repro_maxabs','std'),
    rate=('cam_rate_hz','mean'), size=('mean_size_B','mean'), bps=('bitrate_Bps','mean'),
    p100=('p_interval_100ms','mean'), dead=('dead_ends','sum')).reset_index()
g.to_csv('../results/repro_table2_summary.csv', index=False)
E
# 3) Protocol experiments: main, ablation, sweeps, network (4,200 runs, first version) plus the revision's
#    channel profiles and look-ahead/rate-trigger sweeps (2,440 runs) on the synthetic suite, and the
#    real comma2k19 segments (2,805 runs). The real segments' pose/CAN arrays are fetched first (about 5 MB).
[ -f "$EXT/comma_more/index.csv" ] || $PY fetch_comma_segments.py "$EXT/comma_more" 1
export COMMA_MORE="$EXT/comma_more"
if command -v cygpath >/dev/null 2>&1; then export COMMA_MORE="$(cygpath -w "$COMMA_MORE")"; fi
# Second revision (R2): measured LTE traces (Mahimahi, pinned commit) and NGSIM urban tracks (about 0.4 GB CSV).
MMC=524fe6bda7ebe94de98d00fdbe5bf61df7a3b2d4
mkdir -p "$EXT/mahimahi"
for t in Verizon TMobile ATT; do for d in up down; do
  f="$EXT/mahimahi/$t-LTE-driving.$d"
  [ -f "$f" ] || curl -sSfL -o "$f" "https://raw.githubusercontent.com/ravinet/mahimahi/$MMC/traces/$t-LTE-driving.$d"
done; done
[ -f "$EXT/ngsim/ngsim_lankershim.csv" ] && [ -f "$EXT/ngsim/ngsim_peachtree.csv" ] || $PY fetch_ngsim.py "$EXT/ngsim"
export MAHIMAHI_DIR="$EXT/mahimahi" NGSIM_DIR="$EXT/ngsim"
if command -v cygpath >/dev/null 2>&1; then
  export MAHIMAHI_DIR="$(cygpath -w "$MAHIMAHI_DIR")"; export NGSIM_DIR="$(cygpath -w "$NGSIM_DIR")"
fi
# 'all' runs the first version, the first revision and the second revision (trace, trace_b, sens, urban).
# The urban runs need several GB of RAM per worker; lower N_PROC if memory is short.
N_PROC="${N_PROC:-4}" $PY experiments.py all > ../results/log_experiments.txt
$PY ../tests/test_message_handling.py   # message ordering / duplicate handling (must print PASS)
# 4) Cloud twin micro-benchmark and UDP loopback test
$PY cloud_bench.py > ../results/log_cloud_bench.txt
# 5) Tables and figures
$PY analyze.py
$PY analyze_revision.py   # per-trajectory CIs, paired tests, revision tables (results/tables/R*.csv)
$PY analyze_r2.py         # drive-level, trace, urban and sensitivity tables (results/tables/R14-R21)
cd ..
# 6) Paper tables and the responses to the reviewers (paper/main_filled.tex, R1_filled.tex, R2_filled.tex)
$PY paper/build_paper.py results paper/bibitems.tex,paper/bibitems_revision.tex
echo "done"
