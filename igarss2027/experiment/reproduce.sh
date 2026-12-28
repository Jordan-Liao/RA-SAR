#!/usr/bin/env bash
set -euo pipefail
run=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
cd "$run"
PY=/myfile/envs/clsipc_air_ship_20261129/bin/python
mkdir -p cache tmp figures logs
export CUDA_VISIBLE_DEVICES=0 CUDA_CACHE_PATH="$run/cache" MPLCONFIGDIR="$run/cache" TMPDIR="$run/tmp"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
case "${1:-vehicle}" in
  vehicle)
    "$PY" -B scripts/paired_factorial.py --self-test
    "$PY" -B -u scripts/audit.py
    "$PY" -B scripts/check_xml.py
    "$PY" -B scripts/wall_setup.py
    "$PY" -B scripts/evaluate.py calibration
    for seed in 1701 1702 1703; do
      "$PY" -B -u scripts/train.py "$seed" | tee "logs/train_$seed.log"
    done
    "$run/reproduce.sh" vehicle-eval
    ;;
  vehicle-eval)
    "$PY" -B scripts/evaluate.py freeze
    "$PY" -B -u scripts/evaluate.py test | tee logs/vehicle_evaluation.log
    for mask in main box_union smooth; do
      "$PY" -B scripts/paired_factorial.py "scores_$mask.npz" --out "estimates_$mask.csv" --bootstrap 10000 --seed 20270111
    done
    "$PY" -B scripts/summarize.py vehicle
    ;;
  aircraft)
    "$PY" -B -u scripts/aircraft_prepare.py | tee logs/aircraft_prepare.log
    "$run/reproduce.sh" aircraft-run
    ;;
  aircraft-run)
    for scale in 150 188; do
      "$PY" -B -u scripts/aircraft.py train "$scale" | tee "logs/aircraft_train_$scale.log"
      "$PY" -B scripts/aircraft.py freeze "$scale"
      "$PY" -B -u scripts/aircraft.py test "$scale" | tee "logs/aircraft_eval_$scale.log"
    done
    "$PY" -B scripts/summarize.py aircraft
    ;;
  *) exit 2 ;;
esac
