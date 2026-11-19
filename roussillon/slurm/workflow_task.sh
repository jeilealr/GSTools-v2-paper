#!/usr/bin/env bash
# One SLURM task of the workflow. Submitted by scripts/submit_workflow.py; do
# not run by hand. Required environment (set by the submitter):
#   STAGE        pilot | ensemble | score | analyze
#   BUNDLE_ROOT  roussillon/ folder           BATCH_ROOT  output/<stage>_<stamp>
#   PYTHON_EXEC  interpreter                  ARCHIVE     published ZIP
#   THREADS      DS threads (= --cpus-per-task of simulation jobs)
#
# Array task -> run mapping (index = task / 2):
#   pilot     even task RAW, odd task INV1; bottom layer only, no vertical sampling
#   ensemble  even task with_vertical_sampling, odd task without; full volume, INV1
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="$BATCH_ROOT/cache/matplotlib-${SLURM_JOB_ID}"
export TMPDIR="$BATCH_ROOT/cache/tmp-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR"

if [[ "$STAGE" == score ]]; then
  exec "$PYTHON_EXEC" "$BUNDLE_ROOT/scripts/validate_pilot.py" \
    --root "$BATCH_ROOT" --archive "$ARCHIVE" --threads "$THREADS"
elif [[ "$STAGE" == analyze ]]; then
  "$PYTHON_EXEC" "$BUNDLE_ROOT/scripts/analyze.py" \
    --runs "$BATCH_ROOT/runs" --archive "$ARCHIVE" --output "$BATCH_ROOT/analysis"
  "$PYTHON_EXEC" "$BUNDLE_ROOT/scripts/plot_results.py" \
    --results "$BATCH_ROOT/analysis" --output "$BATCH_ROOT/plots"
  # Independent recheck from the raw fields (+ optional bit-identity reference).
  exec "$PYTHON_EXEC" "$BUNDLE_ROOT/scripts/verify_ensemble.py" "$BATCH_ROOT" \
    ${REFERENCE_RUNS:+--reference "$REFERENCE_RUNS"}
fi

task=${SLURM_ARRAY_TASK_ID:?}
index=$((task / 2))
variant=INV1
mode=volume
if [[ "$STAGE" == pilot ]]; then
  mode=layer
  strategy=without_vertical_sampling
  if ((task % 2 == 0)); then variant=RAW; fi
  printf -v runid '%s_i%03d_z0_t%s' "${variant,,}" "$index" "$THREADS"
else
  if ((task % 2 == 0)); then strategy=with_vertical_sampling; else strategy=without_vertical_sampling; fi
  printf -v runid 'i%03d_%s_t%s' "$index" "$strategy" "$THREADS"
fi
out="$BATCH_ROOT/runs/$runid"
echo "run=$runid host=$(hostname) job=${SLURM_JOB_ID} start=$(date -Is)"

# Peak memory/CPU of the simulation process, kept outside the run folder
# (run_ds.py refuses to write into an existing folder).
timer=()
if [[ -x /usr/bin/time ]]; then timer=(/usr/bin/time -v -o "$BATCH_ROOT/logs/time-v_${runid}.txt"); fi

# run_ds creates a fresh output directory; never reuse a prior result.
srun --nodes=1 --ntasks=1 --cpus-per-task="$THREADS" --cpu-bind=cores --exact \
  "${timer[@]}" "$PYTHON_EXEC" "$BUNDLE_ROOT/scripts/run_ds.py" \
  --archive "$ARCHIVE" --output "$out" --index "$index" --strategy "$strategy" \
  --trend-variant "$variant" --threads "$THREADS" --mode "$mode" --layer 0 --execute

# Seed 0 of the ensemble gates the other 98 models (afterok dependency):
# reject a failed or unexpectedly costly full volume before releasing them.
if [[ "$STAGE" == ensemble && "$index" == 0 ]]; then
  "$PYTHON_EXEC" - "$out/record.json" <<'CHECK'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['success'] and r['hard_mismatches']==0 and r['trend_hook_calls']==110
assert r['elapsed_seconds_end_to_end']<=3600,'Full-volume pilot exceeded 60-minute review limit'
CHECK
fi
echo "run=$runid end=$(date -Is)"
