#!/usr/bin/env bash
# Per-family sample: pick models, run every volume engine + the camera check on them, then build the table.
# Run from mmcad_vol/:  bash tools/run_family_sample.sh   (after the full Quiddity run and family_report.py)
set -euo pipefail
PY=.venv/bin/python; S=out/sample; J=${JOBS:-24}
$PY tools/family_sample.py pick --n 100 --top 40
U=$(tr '\n' ' ' < $S/uids.txt)
$PY data_engine/removal_volumes.py --step data/step --out $S/volumes --jobs $J --uids $U
$PY data_engine/param_volumes.py   --step data/step --holes $S/volumes --out $S/param --jobs $J --uids $U
$PY data_engine/modifier_volumes.py --step data/step --out $S/modifiers --jobs $J --uid-file $S/uids.txt --timeout 240
$PY data_engine/pattern_units.py   --step data/step --out $S/patterns  --jobs $J --uid-file $S/uids.txt
$PY tools/camera_check.py          --uid-file $S/uids.txt --out $S/camera.csv --jobs $J
$PY tools/family_sample.py report
