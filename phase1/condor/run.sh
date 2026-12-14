#!/bin/bash
# Runs inside the image (container_image) in the job sandbox.  run.sh pp|testb_cloud|cadence|foreground|area_lead|area_lead_cloud|pp_hi|pp_amis|pp_redist|pp_final|pp_final_mc INDEX N_PROC
# The sandbox holds localizer.py, the driver and cache/ (distance table); the result is returned as out.npz.
set -euo pipefail
export HOME=$PWD MPLCONFIGDIR=$PWD NUMBA_CACHE_DIR=$PWD/numba_cache MPLBACKEND=Agg \
       OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 \
       NUMBA_THREADING_LAYER=workqueue   # GNU OpenMP (picked when present) hangs in fork()ed workers; workqueue is what runs locally
PY=/opt/lisa/src/venv/bin/python
case "$1" in
  pp)          $PY pp.py run "$2" 1 "$3" ;;
  testb_cloud) $PY testb_cloud.py run "$2" "$3" ;;
  cadence)     NUMBA_NUM_THREADS="$3" $PY cadence.py run "$2" "$3" ;;
  foreground)  NUMBA_NUM_THREADS="$3" $PY foreground.py run "$2" ;;
  area_lead)   NUMBA_NUM_THREADS="$3" $PY area_lead.py run "$2" ;;
  area_lead_cloud) NUMBA_NUM_THREADS=1 $PY area_lead.py cloud "$2" "$3" ;;
  pp_hi)       NUMBA_NUM_THREADS="$3" $PY pp_hi.py run "$2" ;;
  pp_amis)     NUMBA_NUM_THREADS=1 $PY pp_amis.py run "$2" "$3" ;;
  pp_redist)   NUMBA_NUM_THREADS="$3" $PY pp.py redist "$2" ;;
  pp_final)    NUMBA_NUM_THREADS=1 $PY pp_final.py run "$2" "$3" ;;
  pp_final_mc) NUMBA_NUM_THREADS=1 $PY pp_final.py run "$2" "$3" mc ;;
esac
mv results/"$1"/ev_*.npz out.npz
