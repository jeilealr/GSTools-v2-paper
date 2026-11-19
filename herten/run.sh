#!/usr/bin/env bash
# Herten 3D example -- single entry point.
#
#   ./run.sh download            fetch PANGAEA 844167 (Herten-analog.zip) into input_data/
#   ./run.sh check               software versions, input data and a small 3D smoke test
#   ./run.sh prepare [--big]     training image and holdout statistics (--big: also sim-big)
#   ./run.sh run CASE            simulate the realizations of CASE on this machine
#   ./run.sh submit CASE         the same, one SLURM job per realization
#   ./run.sh validate CASE       compare CASE with the holdout (and with sim-big for 'big')
#   ./run.sh figures CASE        figures of CASE
#   ./run.sh test                unit tests
#
# CASE: quick (320x200x140, 2 seeds, ~14 GiB) or
#       big (1000x1000x140, 10 seeds, ~206 GiB). run/submit accept --seed S [S ...] and --threads N.
# Site settings (Python, sbatch flags) live in site.env. Output goes to output/.
set -eo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=site.env
source "$ROOT/site.env"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
cli() { "$PYTHON_EXEC" -m herten3d.cli "$@"; }

# SLURM resources per realization: threads, memory per CPU, time limit.
declare -A THREADS=([quick]=32 [big]=20)
declare -A MEM_PER_CPU=([quick]=1G [big]=12G)
declare -A TIME_LIMIT=([quick]=01:00:00 [big]=12:00:00)

submit() {
  local case=$1; shift
  [[ -n "${THREADS[$case]:-}" ]] || { echo "unknown case: $case" >&2; exit 2; }
  local seeds=() threads=${THREADS[$case]}
  while [[ $# -gt 0 ]]; do
    case $1 in
      --seed) shift; while [[ $# -gt 0 && $1 != --* ]]; do seeds+=("$1"); shift; done ;;
      --threads) threads=$2; shift 2 ;;
      *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
  done
  if [[ ${#seeds[@]} -eq 0 ]]; then
    mapfile -t seeds < <("$PYTHON_EXEC" -c "import json,sys; print(*json.load(open(sys.argv[1]))['cases'][sys.argv[2]]['seeds'], sep='\n')" "$ROOT/config/herten_v4.json" "$case")
  fi
  mkdir -p "$ROOT/output/logs"
  for seed in "${seeds[@]}"; do
    # shellcheck disable=SC2086
    sbatch $SBATCH_ARGS --parsable --nodes=1 --ntasks=1 --cpus-per-task="$threads" \
      --mem-per-cpu="${MEM_PER_CPU[$case]}" --time="${TIME_LIMIT[$case]}" \
      --job-name="herten-$case-$seed" --output="$ROOT/output/logs/%x-%j.out" \
      --export=ALL,ROOT="$ROOT",PYTHON_EXEC="$PYTHON_EXEC",CASE="$case",SEED="$seed",THREADS="$threads" \
      "$ROOT/slurm/run_one.sh"
  done
}

cmd=${1:-help}
shift || true
case "$cmd" in
  download) exec bash "$ROOT/input_data/download.sh" ;;
  check) cli check "$@" ;;
  prepare) cli prepare "$@" ;;
  run) cli run "$@" ;;
  submit) submit "$@" ;;
  validate) cli validate "$@" ;;
  figures) cli figures "$@" ;;
  test) cd "$ROOT" && "$PYTHON_EXEC" -m pytest -q -p no:cacheprovider tests ;;
  help | -h | --help) usage ;;
  *) echo "Unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
