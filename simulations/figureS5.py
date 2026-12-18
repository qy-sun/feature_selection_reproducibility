# Code to reproduce Figure S5 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure (Section S6.3) shows the stability of five of the methods of Figure S2 against the target FDR
across datasets (read from the results of simulations/figureS2.py, so run that script first),
across R = 20 runs with different seeds on the same dataset (not for Benjamini-Hochberg, which uses
no random numbers), and across the run on the dataset and the n runs that each delete one
observation. The methods are Benjamini-Hochberg, knockoffs, derandomized knockoffs, CPSS and IPSS at
every target FDR 0, 0.01, ..., 0.5. The simulation design consists of M = 100 datasets with n = 250
samples, d = 200 features drawn from a multivariate Gaussian with Toeplitz covariance matrix and
correlation strength 0.5, and a linear response with s = 10 signals and SNR 2.

Runtime: About 400 CPU hours, 350 of them for the derandomized knockoffs.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

import numpy as np

from bagging.plotting import handle, legend_column, panel_grid, plot_curve, save_figure, set_style
from simulations.figureS2_function import call_of, empty_fraction, shown
from simulations.figureS5_function import kinds, method_kinds, run_simulation

################################
save_results = True
################################

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS5')

simulation_name = 'figureS5'

# Set random seed
random_seed = 1

#--------------------------------
# Simulation parameters
#--------------------------------
# Design (population, n)
designs = [('toeplitz_0.5', 250)]

# Methods to run
methods_to_run = ['bh', 'ko', 'derandom_knock', 'cpss', 'ipss']

# List of target FDR values
fdr_list = np.linspace(0, 0.5, 51)

# Number of trials to run (M datasets)
n_trials = 100

# Number of runs R with different seeds
n_reruns = 20

# Number of leave-one-out runs L = n
n_deletions = designs[0][1]

# Number of worker processes
n_workers = 6

# Store simulation details
def make_config(n_workers=n_workers):
	return {
		'simulation_name':simulation_name,
		'designs':designs,
		'methods_to_run':methods_to_run,
		'fdr_list':np.asarray(fdr_list),
		'n_trials':n_trials,
		'n_reruns':n_reruns,
		'n_deletions':n_deletions,
		'n_copies':n_copies,
		'ss_args':dict(ss_args, efp_list=np.sort(ss_args['efp_list'])),
		'random_seed':random_seed,
		'n_workers':n_workers,
	}

#--------------------------------
# Method specifications
#--------------------------------
# stability selection
ss_args = {'B':50, 'n_alphas':25, 'tau':0.75, 'efp_list':np.linspace(0, 10, 41)}

# Number of knockoff copies of derandomized knockoffs
n_copies = 50

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Stability at the same target FDR under reruns and leave-one-out')
	parser.add_argument('--plot_only', action='store_true', help='redraw the figure from the saved results')
	parser.add_argument('--n_workers', type=int, default=n_workers, help='worker processes (0 or 1: run in this process)')
	args = parser.parse_args()

	simulation_config = make_config(args.n_workers)
	file_name = os.path.join(results_dir, simulation_name + '.pkl')

	if args.plot_only:
		with open(file_name, 'rb') as f:
			results = pickle.load(f)
	else:
		results = run_simulation(simulation_config)
		if save_results:
			with open(file_name, 'wb') as f:
				pickle.dump(results, f)
	simulation_config = results['simulation_config']

	#--------------------------------
	# Plot results
	#--------------------------------
	scenario, n = simulation_config['designs'][0]
	methods_to_run = simulation_config['methods_to_run']
	fdr_list = simulation_config['fdr_list']

	# load results of simulations/figureS2.py (stability across datasets)
	with open(os.path.join(repo_root, 'results', 'figureS2', 'figureS2.pkl'), 'rb') as f:
		comparison = pickle.load(f)
	settings = comparison['simulation_config']
	same_copies = 'derandom_knock' not in methods_to_run or settings['n_copies'] == simulation_config['n_copies']
	same_ss = all(call_of[method] != 'ss' for method in methods_to_run) or all(
		np.array_equal(settings['ss_args'][key], value) for key, value in simulation_config['ss_args'].items())
	if dict(settings['designs']).get(scenario) != n or not (same_copies and same_ss):
		raise ValueError('results/figureS2/figureS2.pkl must have the design, n, ss_args and n_copies of Figure S5')

	set_style()

	# plot the stability for each method
	fig, ax = panel_grid(1, 1 + len(kinds), col_titles=['Across datasets', 'Reruns', 'Leave-one-out'],
		row_labels=['Stability'], xlabel='Target FDR', sharey='row', legend_column=True)
	for method in reversed(methods_to_run):
		record = comparison[f'{scenario}_{method}']
		plot_curve(ax[0, 0], settings['fdr_list'], shown(record['summary']['phi'], empty_fraction(record)), method)
		for j, kind in enumerate(kinds, start=1):
			if kind not in method_kinds(method):
				continue
			summary = results[f'{scenario}_{kind}_{method}']['summary']
			plot_curve(ax[0, j], fdr_list, shown(summary['phi'], summary['empty_fraction']), method)
	legend_column(fig, [handle(method) for method in methods_to_run])
	save_figure(fig, os.path.join(results_dir, simulation_name + '.png'))
