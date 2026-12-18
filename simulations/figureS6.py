# Code to reproduce Figure S6 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure (Section S6.4) shows the selection frequency of each signal feature over independent datasets
against its signal strength for every base selector, fitted once on the full data and bagged. The value
at 0 is the mean over the null features. The simulation design consists of M = 500 datasets with n = 250
samples, d = 200 features drawn from a standard normal distribution, and a linear response
y = X beta + sigma eps with sigma = 1, where beta has s = 20 nonzero entries with signal strengths
sqrt(n) |beta_f| / sigma = 0.5, 1, 1.5, ..., 10. The base selectors are lasso and elastic net with 5-fold
CV and random forest, bagged with m = n/2, B = 100 and tau = 0.6.

Runtime: About 30 CPU hours, 22 of them for the random forests.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

import numpy as np

from bagging.helpers import unpack_selected
from bagging.plotting import handle, legend, panel_grid, plot_curve, plot_level, save_figure, selector_specs, set_style
from simulations.generate_data import get_population, scenarios
from simulations.figureS6_function import frequency_profile, near_ties, run_simulation, signal_strengths

################################
save_results = True
################################

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS6')

simulation_name = 'figureS6'

#--------------------------------
# Simulation parameters
#--------------------------------
# Population of simulations/generate_data.py
scenario = 'graded'

# Number of trials to run (M datasets)
n_trials = 500

# Number of worker processes
n_workers = 6

# Level delta of the near-ties
delta = 0.1

# Store simulation details
def make_config(n_workers=n_workers):
	return {
		'simulation_name':simulation_name,
		'scenario':scenario,
		'n':scenarios[scenario]['n_effect'],
		'methods_to_run':methods_to_run,
		'bagging_args':bagging_args,
		'delta':delta,
		'n_trials':n_trials,
		'n_workers':n_workers,
	}

#--------------------------------
# Method specifications
#--------------------------------
# Base selectors (bagging/base_selectors.py)
methods_to_run = ['lasso_cv', 'enet_cv', 'rf']

# bagging args
"""
m_frac = subsample size m = m_frac * n
B = number of subsamples
tau = selected iff pihat_f >= tau
standardize = standardize X and center y inside every (sub)sample (lasso and elastic net)
"""
bagging_args = {'m_frac':0.5, 'B':100, 'tau':0.6, 'standardize':True}

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Selection frequency against the signal strength for every selector')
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
	methods_to_run = simulation_config['methods_to_run']
	delta = simulation_config['delta']
	pop = get_population(simulation_config['scenario'])
	keys = [f'{s}_{version}' for s in methods_to_run for version in ['base', 'bagged']]

	# x axis: null features at strength 0, then signals by strength
	strength = signal_strengths(pop, simulation_config['n'])
	order = pop.support[np.argsort(strength[pop.support])]
	null = ~pop.is_signal
	x = np.concatenate([[0.0], strength[order]])
	selected = {key:unpack_selected(results[key])[:, 0, :] for key in keys}
	frequency = {key:selected[key].mean(0) for key in keys}
	profiles = {key:frequency_profile(frequency[key], order, null) for key in keys}

	# print the near-ties of each selector
	for key in keys:
		ties = near_ties(selected[key], frequency[key], delta)
		print(f'{key:18s} {delta:g}-near-ties {ties.sum():3d} ({(ties & null).sum():3d} nulls)')

	set_style()

	# plot the selection frequencies for each base selector
	fig, ax = panel_grid(1, len(methods_to_run), col_titles=[selector_specs[s]['name'] for s in methods_to_run],
		row_labels=['Frequency'], xlabel='Signal strength', sharey=True)
	for j, selector in enumerate(methods_to_run):
		for version in ['base', 'bagged']:
			plot_curve(ax[0, j], x, profiles[f'{selector}_{version}'], version)
		for level in (delta, 1 - delta):
			plot_level(ax[0, j], level, 'reference')
	legend(ax[0, 0], [handle('bagged'), handle('base')], loc='center right')
	save_figure(fig, os.path.join(results_dir, simulation_name + '.png'))
