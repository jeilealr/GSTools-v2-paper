#!/usr/bin/env bash
# One realization as a SLURM job. Submitted by './run.sh submit CASE'; not for direct use.
# Environment: ROOT, PYTHON_EXEC, CASE, SEED, THREADS.
set -eo pipefail
export PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "case=$CASE seed=$SEED threads=$THREADS host=$(hostname) start=$(date -Is)"
cd "$ROOT"
"$PYTHON_EXEC" -m herten3d.cli run "$CASE" --seed "$SEED" --threads "$THREADS"
echo "end=$(date -Is)"
