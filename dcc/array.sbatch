#!/bin/bash
# Job array task of dcc/run_task.py (submitted by dcc/submit.py)
# Arguments: number of tasks, script and its options
#SBATCH --cpus-per-task=1
#SBATCH --output=dcc/logs/%x_%A_%a.out

set -eo pipefail

n_tasks=$1
script=$2
shift 2

source dcc/env.sh

echo "$(date '+%F %T') $(hostname): task ${SLURM_ARRAY_TASK_ID} of ${n_tasks}, ${script} $*"
python dcc/run_task.py "$script" "$@" --n_workers "$SLURM_CPUS_PER_TASK" \
	--task_index "$SLURM_ARRAY_TASK_ID" --n_tasks "$n_tasks"
echo "$(date '+%F %T') done"
