# The simulation function of Figure S6
"""
This is the simulation function used to run the simulations in figureS6.py (Figure S6 in Section
S6.4). On every dataset of one design, it runs every base selector, fitted once on the full data and
bagged over B subsamples of size m.
"""

import os
import time

from joblib import Parallel, delayed
import numpy as np

from bagging.helpers import load_checkpoint, make_record, save_atomic
from bagging.main import bagged_select, base_selection, subsample_selections
from simulations.generate_data import get_population

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS6')

# base selectors from the most to the least expensive
cost_order = ['rf', 'lasso_cv', 'enet_cv']

#--------------------------------
# Simulation function
#--------------------------------
def run_simulation(simulation_config):

	start = time.time()

	config = simulation_config
	outputs = run_units(config, work_units(config))
	results = build_records(config, outputs)

	runtime = time.time() - start
	print(f'Simulation time: {runtime:.1f} seconds', flush=True)

	results['simulation_config'] = config
	return results

#--------------------------------
# Seeds and subsample size
#--------------------------------
def subsample_seed(pop, n, k, m):
	return [pop.seed, n, k, 7, m]

def selector_seed(pop, n, k, m):
	return [pop.seed, n, k, 8, m]

def base_seed(pop, n, k):
	return int(np.random.default_rng([pop.seed, n, k, 9]).integers(0, 2 ** 31 - 1))

def subsample_size(config):
	return round(config['bagging_args']['m_frac'] * config['n'])

#--------------------------------
# Work units
#--------------------------------
# one work unit per base selector and dataset
def work_units(config):
	return [(selector, k) for selector in cost_order if selector in config['methods_to_run'] for k in range(config['n_trials'])]

def unit_file(selector, k):
	return os.path.join(results_dir, 'checkpoints', selector, f'k{k:03d}.npz')

# run a work unit, or load it from its checkpoint
def run_unit(unit, config):
	selector, k = unit
	file = unit_file(selector, k)
	stored = load_checkpoint(file)
	if stored:
		return stored
	pop, n = get_population(config['scenario']), config['n']
	X, y = pop.draw(n, k)
	# fit base selector on the full data and estimate conditional selection probabilities
	bag = config['bagging_args']
	m = subsample_size(config)
	stored['selected_base'], stored['runtime_base'] = base_selection(X, y, selector, seed=base_seed(pop, n, k),
		standardize=bag['standardize'])
	S, runtime = subsample_selections(X, y, selector, m, bag['B'], seed=subsample_seed(pop, n, k, m),
		selector_seed=selector_seed(pop, n, k, m), standardize=bag['standardize'])
	stored['pihat'], stored['runtime_bagged'] = S.sum(0) / bag['B'], runtime.sum()
	save_atomic(file, lambda f: np.savez_compressed(f, **stored))
	return stored

# run every work unit
def run_units(config, units):
	n_workers = config['n_workers']
	done = sum(os.path.exists(unit_file(*unit)) for unit in units)
	print(f'{len(units)} work units ({done} with a checkpoint), {n_workers} worker(s)', flush=True)
	if n_workers <= 1:
		output = [run_unit(unit, config) for unit in units]
	else:
		output = Parallel(n_jobs=n_workers, batch_size=1, verbose=5)(delayed(run_unit)(unit, config) for unit in units)
	return dict(zip(units, output))

#--------------------------------
# Records
#--------------------------------
# two records per base selector
def build_records(config, outputs):
	pop = get_population(config['scenario'])
	datasets = np.arange(config['n_trials'])
	params = {'scenario':config['scenario'], 'n':config['n'], 'd':pop.d, 'n_signals':int(pop.is_signal.sum())}
	results = {}
	bag = config['bagging_args']
	m = subsample_size(config)
	for selector in config['methods_to_run']:
		rows = [outputs[(selector, int(k))] for k in datasets]
		selector_params = dict(params, selector=selector)
		results[f'{selector}_base'] = make_record(dict(selector_params, version='base'), pop.is_signal,
			selected=np.stack([r['selected_base'] for r in rows]), runtime=[float(r['runtime_base']) for r in rows],
			keep_selected=True)
		pihat = np.stack([r['pihat'] for r in rows])
		results[f'{selector}_bagged'] = make_record(dict(selector_params, version='bagged', m=m, p=m / config['n'],
			B=bag['B'], tau=bag['tau']), pop.is_signal, selected=bagged_select(pihat, bag['tau']),
			runtime=[float(r['runtime_bagged']) for r in rows], keep_selected=True)
	return results

#--------------------------------
# Summaries
#--------------------------------
# delta-near-ties: features selected and omitted on at least a fraction delta of the datasets
def near_ties(selected, frequency, delta):
	return (frequency >= delta) & ((~selected).mean(0) >= delta)

# signal strength of every feature
def signal_strengths(pop, n):
	return np.sqrt(n) * np.abs(pop.beta) / pop.sigma

# selection frequencies: null mean first, then the features in order
def frequency_profile(theta, order, null):
	return np.concatenate([[theta[null].mean()], theta[order]])
