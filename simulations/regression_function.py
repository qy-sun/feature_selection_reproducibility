# The main simulation function of the regression simulations
"""
This is the simulation function used to run simulations/regression.py (Table 2 and Figure 5 in
Section 5.1, Figures S3 and S4 in Section S6.2 and Tables S1 and S2 in Section S6.5 of the
Supplement). It compares each base selector with its bagged version on the designs of
simulations/generate_data.py. On every dataset, each base selector runs once on the full data and on
the first B subsamples of size m of one seeded stream (Algorithm 1), for every m and B of the
subsample plan.
"""

import os
import time

from joblib import Parallel, delayed
import numpy as np

from bagging.helpers import load_checkpoint, make_record, save_atomic
from bagging.main import base_selection, subsample_selections
from simulations.generate_data import get_population

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
checkpoint_dir = os.path.join(repo_root, 'results', 'regression', 'checkpoints')

# order of the selectors in the work units, the most costly first
cost_order = {'rf':0, 'lasso_cv':1, 'enet_cv':2}

#--------------------------------
# Simulation function
#--------------------------------
def run_simulation(simulation_config):

	start = time.time()

	units = work_units(simulation_config)
	outputs = run_units(units, simulation_config)
	results = build_records(simulation_config, outputs)

	runtime = time.time() - start
	print(f'Simulation time: {runtime:.1f} seconds')

	results['simulation_config'] = simulation_config
	return results

#--------------------------------
# Work units
#--------------------------------
def work_units(simulation_config):
	units = []
	for scenario, n in simulation_config['designs']:
		plan = subsample_plan(simulation_config, n)
		for selector in simulation_config['methods_to_run']:
			for k in range(simulation_config['n_trials']):
				units.append((scenario, n, k, selector, plan))
	# costly selectors and large n first
	return sorted(units, key=lambda u: (cost_order[u[3]], -u[1]))

def run_units(units, simulation_config):
	n_workers = simulation_config['n_workers']
	standardize = simulation_config['standardize']
	done = sum(unit_complete(unit) for unit in units)
	print(f'{len(units)} work units ({done} with a complete checkpoint), {n_workers} worker(s)', flush=True)
	if n_workers <= 1:
		output = [run_unit(unit, standardize) for unit in units]
	else:
		output = Parallel(n_jobs=n_workers, batch_size=1, verbose=5)(delayed(run_unit)(unit, standardize) for unit in units)
	return {unit[:4]:out for unit, out in zip(units, output)}

# run a work unit, extending its checkpoint
def run_unit(unit, standardize):
	scenario, n, k, selector, plan = unit
	file = unit_file(scenario, n, k, selector)
	stored = load_checkpoint(file)
	data = None

	# base selector on the full data
	if 'base' not in stored:
		pop = get_population(scenario)
		data = pop.draw(n, k)
		stored['base'], stored['base_runtime'] = base_selection(*data, selector, seed=base_seed(pop, n, k),
			standardize=standardize)

	# estimate conditional selection probabilities
	for m, B_list in plan.items():
		B_max = max(B_list)
		S_key, t_key = f'S_m{m}', f'runtime_m{m}'
		have = stored[S_key].shape[0] if S_key in stored else 0
		if have < B_max:
			if data is None:
				pop = get_population(scenario)
				data = pop.draw(n, k)
			S, runtime = subsample_selections(*data, selector, m, B_max, seed=subsample_seed(pop, n, k, m),
				selector_seed=selector_seed(pop, n, k, m), first=have, standardize=standardize)
			stored[S_key] = np.concatenate([stored[S_key], S]) if have else S
			stored[t_key] = np.concatenate([stored[t_key], runtime]) if have else runtime

	if data is not None:
		save_atomic(file, lambda f: np.savez_compressed(f, **stored))

	out = {'base':stored['base'], 'base_runtime':float(stored['base_runtime']), 'counts':{}, 'runtime':{}}
	for m, B_list in plan.items():
		S, runtime = stored[f'S_m{m}'], stored[f'runtime_m{m}']
		out['counts'][m] = np.stack([S[:B].sum(0) for B in B_list]).astype(np.int32)
		out['runtime'][m] = np.array([runtime[:B].sum() for B in B_list])
	return out

# True when the checkpoint holds all subsamples of every m
def unit_complete(unit):
	scenario, n, k, selector, plan = unit
	stored = load_checkpoint(unit_file(scenario, n, k, selector))
	return all(f'S_m{m}' in stored and stored[f'S_m{m}'].shape[0] >= max(B_list) for m, B_list in plan.items())

def unit_file(scenario, n, k, selector):
	return os.path.join(checkpoint_dir, f'{scenario}_n{n}', selector, f'k{k:03d}.npz')

#--------------------------------
# Records
#--------------------------------
def build_records(simulation_config, outputs):
	results = {}
	datasets = np.arange(simulation_config['n_trials'])
	tau = simulation_config['tau']
	for scenario, n in simulation_config['designs']:
		pop = get_population(scenario)
		plan = subsample_plan(simulation_config, n)
		for selector in simulation_config['methods_to_run']:
			rows = [outputs[(scenario, n, int(k), selector)] for k in datasets]
			params = {'scenario':scenario, 'n':n, 'd':pop.d, 'n_signals':int(pop.is_signal.sum()), 'selector':selector}

			# base selector on the full data
			base = np.stack([r['base'] for r in rows])
			results[setting_key(scenario, n, selector)] = make_record(dict(params, version='base'), pop.is_signal, selected=base,
				runtime=[r['base_runtime'] for r in rows], keep_counts=True)

			# bagged selector at every (m, B) of the plan
			for m, B_list in plan.items():
				counts = np.stack([r['counts'][m] for r in rows])
				runtime = np.stack([r['runtime'][m] for r in rows])
				for g, B in enumerate(B_list):
					results[setting_key(scenario, n, selector, m, B)] = make_record(dict(params, version='bagged', m=m, p=m / n,
						B=B, tau=tau), pop.is_signal, selected=counts[:, g, :] / B >= tau, runtime=runtime[:, g], keep_counts=True)
	return results

# stability, TPR or FDR with its standard error
def metric(record, name):
	if name == 'phi':
		return record['summary']['phi'][0], record['summary']['phi_se'][0]
	tp, fp, size = record['tp'][:, 0], record['fp'][:, 0], record['size'][:, 0]
	if name == 'tpr':
		return mean_se(tp / record['params']['n_signals'])
	return mean_se(fp / np.maximum(size, 1))

def mean_se(x):
	return x.mean(), x.std(ddof=1) / np.sqrt(len(x))

#--------------------------------
# Helpers
#--------------------------------
def subsample_size(n, m_frac):
	return round(m_frac * n)

# subsample plan at sample size n (B_list and the B of the tables and figures)
def subsample_plan(simulation_config, n):
	sizes = [subsample_size(n, m_frac) for m_frac in simulation_config['m_fracs']]
	if simulation_config.get('fixed_m'):
		sizes.append(simulation_config['fixed_m'])
	B_list = simulation_config['B_list']
	if simulation_config['B'] not in B_list:
		B_list = [*B_list, simulation_config['B']]
	return {m:B_list for m in sizes}

def subsample_seed(pop, n, k, m):
	return [pop.seed, n, k, 7, m]

def selector_seed(pop, n, k, m):
	return [pop.seed, n, k, 8, m]

def base_seed(pop, n, k):
	return int(np.random.default_rng([pop.seed, n, k, 9]).integers(0, 2 ** 31 - 1))

# record key of a base or bagged selector
def setting_key(scenario, n, selector, m=None, B=None):
	if m is None:
		return f'{scenario}_n{n}_{selector}_base'
	return f'{scenario}_n{n}_{selector}_m{m}_B{B}'
