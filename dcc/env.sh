# Job environment: conda environment and one thread per process
# Environment variables: DCC_CONDA_ENV (default reproducibility), DCC_CONDA_MODULE (module that provides conda)

#--------------------------------
# Conda environment
#--------------------------------
if [ -n "${DCC_CONDA_MODULE:-}" ]; then
	module load "$DCC_CONDA_MODULE"
fi
if ! command -v conda > /dev/null 2>&1; then
	echo "conda not found: install conda or set DCC_CONDA_MODULE" >&2
	return 1
fi
# activate with set -e off
case $- in *e*) errexit=yes; set +e ;; *) errexit= ;; esac
eval "$(conda shell.bash hook)"
conda activate "${DCC_CONDA_ENV:-reproducibility}"
activated=$?
if [ -n "$errexit" ]; then set -e; fi
if [ "$activated" -ne 0 ]; then
	echo "cannot activate the conda environment ${DCC_CONDA_ENV:-reproducibility}" \
		"(export the DCC_CONDA_ENV used for dcc/setup.sh, or run dcc/setup.sh first)" >&2
	return 1
fi

#--------------------------------
# R of the conda environment
#--------------------------------
# R home and package library for rpy2
export R_HOME="$(R_HOME= R RHOME)"
export R_LIBS_USER="$R_HOME/library"

#--------------------------------
# Threads, user packages and display
#--------------------------------
# one BLAS / OpenMP thread per process
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# BLAS kernels
export OPENBLAS_CORETYPE=Haswell
# no Python or R settings from the login environment
unset PYTHONPATH R_LIBS
export PYTHONNOUSERSITE=1 R_PROFILE_USER=/dev/null R_ENVIRON_USER=/dev/null
# no display
export MPLBACKEND=Agg
