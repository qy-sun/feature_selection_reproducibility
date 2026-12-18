# Code to reproduce Figure S2 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure shows the stability, TPR and empirical FDR against the target FDR of six methods (Section S6.1): BH,
knockoffs, derandomized knockoffs, MB, CPSS and IPSS (simulations/methods.py). The methods select at every target FDR
0, 0.01, ..., 0.5 on M = 100 datasets of four designs that differ only in the features (independent, Toeplitz 0.5,
Toeplitz 0.8 and yeast genotypes), each with n = 250, d = 200, s = 10 signals and the linear response
y = X beta + sigma eps with SNR 2. Stability is not shown at the targets where more than half of the datasets give an
empty selection.

Runtime: About 8 CPU hours, 7 of them for the derandomized knockoffs.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

import numpy as np

from bagging.plotting import (four_column_wspace, handle, legend_row, legend_row_height, panel_grid, plot_curve,
	row_height, save_figure, set_style, width)
from simulations.generate_data import scenarios
from simulations.figureS2_function import empty_fraction, run_simulation, shown

################################
save_results = True
################################

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS2')

simulation_name = 'figureS2'

# Set random seed
random_seed = 1

#--------------------------------
# Simulation parameters
#--------------------------------
# Feature designs (population, n)
designs = [('independent', 250), ('toeplitz_0.5', 250), ('toeplitz_0.8', 250), ('genotypes', 250)]

# Methods to run
methods_to_run = ['bh', 'ko', 'derandom_knock', 'mb', 'cpss', 'ipss']

# List of target FDR values
fdr_list = np.linspace(0, 0.5, 51)

# Number of trials to run
n_trials = 100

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
		'ss_args':dict(ss_args, efp_list=np.sort(ss_args['efp_list'])),
		'n_copies':n_copies,
		'random_seed':random_seed,
		'n_workers':n_workers,
	}

#--------------------------------
# Method specifications
#--------------------------------
# stability selection
"""
B = number of complementary pairs of half-samples
n_alphas = number of lasso penalties
tau = threshold on the estimated conditional selection probabilities
efp_list = target E(FP) values
"""
ss_args = {'B':50, 'n_alphas':25, 'tau':0.75, 'efp_list':np.linspace(0, 10, 41)}

# Number of knockoff copies of derandomized knockoffs
n_copies = 50

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Stability, TPR and empirical FDR of feature selection methods at the same target FDR')
	parser.add_argument('--plot_only', action='store_true', help='redraw the figure from the saved results')
	parser.add_argument('--n_workers', type=int, default=n_workers, help='worker processes (0 or 1: run in this process)')
	args = parser.parse_args()

	simulation_config = make_config(args.n_workers)
	file_name = os.path.join(results_dir, simulation_name + '.pkl')

	if args.plot_only:
		# load results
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
	designs = simulation_config['designs']
	methods_to_run = simulation_config['methods_to_run']
	fdr_list = simulation_config['fdr_list']
	metrics = ['phi', 'tpr', 'fdr']

	# stability, TPR and FDR per target
	def curves(record):
		values = {metric:record['summary'][metric] for metric in metrics}
		values['phi'] = shown(values['phi'], empty_fraction(record))
		return values

	def design_title(scenario):
		features = scenarios[scenario]['features']
		if isinstance(features, str):
			return 'Yeast genotypes'
		return 'Independent' if features == 0 else f'Toeplitz ($\\rho={features:g}$)'

	# plot specifications
	set_style()

	# plot stability, TPR and FDR (rows) for each design (columns)
	fig, ax = panel_grid(len(metrics), len(designs), col_titles=[design_title(scenario) for scenario, _ in designs],
		row_labels=['Stability', 'TPR', 'FDR'], xlabel='Target FDR', sharey='row',
		figsize=(width, row_height * len(metrics) + legend_row_height))
	fig.wspace = four_column_wspace
	for j, (scenario, _) in enumerate(designs):
		for method in reversed(methods_to_run):
			values = curves(results[f'{scenario}_{method}'])
			for i, metric in enumerate(metrics):
				plot_curve(ax[i, j], fdr_list, values[metric], method)
		# plot target FDR
		plot_curve(ax[2, j], fdr_list, fdr_list, 'reference')
	# legend
	legend_row(fig, [handle(method) for method in methods_to_run])
	save_figure(fig, os.path.join(results_dir, simulation_name + '.png'))
