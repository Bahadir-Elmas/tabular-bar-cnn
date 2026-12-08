#!/bin/bash
# Starts the chain jobs. Usage (from the repository root):  bash scripts/slurm/submit.sh c2_ kt_
# Each argument is a prefix: every scripts/slurm/jobs/<prefix>*.args file is submitted once.
# A job that is already in the queue is skipped.
mkdir -p logs
for prefix in "$@"; do
  for f in scripts/slurm/jobs/${prefix}*.args; do
    [ -f "$f" ] || { echo "[none] scripts/slurm/jobs/${prefix}*.args"; continue; }
    JOB=$(basename "$f" .args)
    if squeue -u "$USER" -h -o "%j" | grep -qx "tb_${JOB}"; then
      echo "[skip] tb_${JOB} is already queued"
      continue
    fi
    no=$(sbatch --parsable -J "tb_${JOB}" -o "logs/${JOB}_%j.out" -e "logs/${JOB}_%j.err" \
         --export=ALL,JOB=$JOB scripts/slurm/chain_job.sh)
    echo "[submitted] tb_${JOB}: job $no  ($(cat $f))"
  done
done
