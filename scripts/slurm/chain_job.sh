#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
# Self-resubmitting chain job used on the TRUBA cluster (partition with a 4-hour limit).
# JOB names an argument file jobs/${JOB}.args; arch_cv.py stops cleanly before the time limit
# (--sure-siniri, exit code 3) after saving everything, and the job then resubmits itself.
# Submit with:  bash submit.sh c2_ kt_      (run from the repository root)

# Environment (cluster-specific; adapt): e.g. module load <python module>; conda activate <env>
cd "${SLURM_SUBMIT_DIR:-.}"

echo "start : $(date)"
echo "node  : $(hostname)"
echo "job   : $JOB  ->  $(cat scripts/slurm/jobs/${JOB}.args)"
python -u arch_cv.py $(cat "scripts/slurm/jobs/${JOB}.args") --sure-siniri 12600
code=$?
echo "exit code: $code  ($(date))"

if [ $code -eq 3 ]; then
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    new=$(sbatch --parsable -J "tb_${JOB}" -o "logs/${JOB}_%j.out" -e "logs/${JOB}_%j.err" \
          --export=ALL,JOB=$JOB scripts/slurm/chain_job.sh 2>&1)
    if [[ "$new" =~ ^[0-9]+$ ]]; then echo "continuation job: $new"; exit 0; fi
    echo "could not submit (attempt $attempt): $new"
    sleep 120
  done
  echo "ERROR: chain broken"
  exit 1
elif [ $code -eq 0 ]; then
  echo "CHAIN FINISHED"
else
  echo "ERROR: program exited with code $code (see the .err file)"
fi
