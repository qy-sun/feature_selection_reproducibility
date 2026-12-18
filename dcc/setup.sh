#!/bin/bash
# Cluster setup: conda environment, R packages and version check
# Run once on a compute node (about 30 minutes)
# Environment variables: DCC_CONDA_ENV and DCC_CONDA_MODULE (see dcc/env.sh)

set -eo pipefail
cd "$(dirname "$0")/.."

env_name=${DCC_CONDA_ENV:-reproducibility}

#--------------------------------
# Conda environment
#--------------------------------
if [ -n "${DCC_CONDA_MODULE:-}" ]; then
	module load "$DCC_CONDA_MODULE"
fi
# create the conda environment unless it exists
exists=no
if [[ "$env_name" == */* ]]; then
	target=(--prefix "$env_name")
	if [ -d "$env_name/conda-meta" ]; then exists=yes; fi
else
	target=(--name "$env_name")
	if conda env list | awk '{print $1}' | grep -Fx -- "$env_name" > /dev/null; then exists=yes; fi
fi
if [ "$exists" = yes ]; then
	echo "conda environment $env_name exists"
else
	conda env create "${target[@]}" --file dcc/environment.yml
fi

source dcc/env.sh

#--------------------------------
# R packages and version check
#--------------------------------
Rscript dcc/install_r_packages.R
python dcc/check_env.py

echo "setup finished: conda environment $env_name, R_HOME $R_HOME"
