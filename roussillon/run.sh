#!/usr/bin/env bash
# Roussillon aquifer workflow -- single entry point.
#
#   ./run.sh download               fetch the published Zenodo archive into input_data/
#   ./run.sh check                  check software, input and SLURM; submit nothing
#   ./run.sh pilot                  submit 6 bottom-layer tests + GO/NO-GO scoring
#   ./run.sh status [BATCH]         progress of the newest (or given) batch
#   ./run.sh ensemble [--pilot DIR] submit the 100 full models (needs a GO pilot)
#
# pilot/ensemble/check also accept: --threads N  --concurrency N
#   --sbatch-args 'FLAGS'  --archive ZIP   (see: ./run.sh pilot --help)
# Site settings (Python, partition) live in site.env next to this file.
# Everything is written to output/<stage>_<timestamp>/.
set -euo pipefail
BUNDLE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export BUNDLE_ROOT

# shellcheck source=site.env
source "$BUNDLE_ROOT/site.env"
export PYTHON_EXEC SBATCH_ARGS
if [[ -n "${REFERENCE_RUNS:-}" && ! -d "$REFERENCE_RUNS" ]]; then
  echo "REFERENCE_RUNS not found, ignoring: $REFERENCE_RUNS" >&2
  unset REFERENCE_RUNS
fi
[[ -n "${REFERENCE_RUNS:-}" ]] && export REFERENCE_RUNS
[[ -n "${ARCHIVE:-}" ]] && export ARCHIVE
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
command -v "$PYTHON_EXEC" >/dev/null || { echo "Python not found: $PYTHON_EXEC (edit site.env)" >&2; exit 1; }

cmd=${1:-help}
shift || true
scripts="$BUNDLE_ROOT/scripts"
case "$cmd" in
  download) exec bash "$BUNDLE_ROOT/input_data/download.sh" ;;
  check)    exec "$PYTHON_EXEC" "$scripts/submit_workflow.py" pilot --check-only "$@" ;;
  pilot)    exec "$PYTHON_EXEC" "$scripts/submit_workflow.py" pilot "$@" ;;
  ensemble) exec "$PYTHON_EXEC" "$scripts/submit_workflow.py" ensemble "$@" ;;
  status)   exec "$PYTHON_EXEC" "$scripts/status.py" "$@" ;;
  help | -h | --help) usage ;;
  *) echo "Unknown command: $cmd" >&2; usage >&2; exit 2 ;;
esac
