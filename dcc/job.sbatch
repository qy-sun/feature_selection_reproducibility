#!/bin/bash
# Prepare step or final run of a script (submitted by dcc/submit.py)
# Arguments: dcc/run_task.py or a script, and its options
#SBATCH --cpus-per-task=1
#SBATCH --output=dcc/logs/%x_%j.out

set -eo pipefail

file=$1
shift

source dcc/env.sh

echo "$(date '+%F %T') $(hostname): ${file} $*"
if [ "$file" = dcc/run_task.py ]; then
	python "$file" "$@"
else
	module=${file%.py}
	python -m "${module//\//.}" "$@" --n_workers "$SLURM_CPUS_PER_TASK"
fi
echo "$(date '+%F %T') done"
