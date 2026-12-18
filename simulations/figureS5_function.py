# The simulation function of Figure S5
"""
This is the simulation function used to run the simulations in figureS5.py (Figure S5 in Section
S6.3). For every dataset of a design and every method, it runs the method on the dataset, R - 1
reruns with other seeds (not for Benjamini-Hochberg), and n runs that each delete one observation.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
import pickle
import time
import traceback

import numpy as np

from bagging.helpers import phi_hat, save_atomic
from simulations.figureS2_function import (call_kwargs, call_of, config_ss_assumptions, describe_unit, design_n,
	design_names, method_codes, run_call, scenario_codes, unit_selected)
from simulations.generate_data import get_covariance, get_population
from simulations.methods import compute_q_list, knockoff_sdp

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS5')

# sources of randomness: reruns and deletions of one observation
kinds = ['rerun', 'deletion']

# calls that use no random numbers
no_rerun_calls = ('bh',)

# calls from most to least expensive
cost_order = ['derandom_knock', 'ipss', 'ss', 'ko', 'bh']

# seed offset of the leave-one-out runs
deletion_seed = 1000

# deletion runs per work unit (one checkpoint file)
deletion_block = 25

#--------------------------------
# Simulation function
#--------------------------------
def run_simulation(simulation_config):

	start = time.time()

	config = simulation_config
	run_units(config, simulation_units(config))
	results = build_records(config)

	runtime = time.time() - start
	print(f'Simulation time: {runtime:.1f} seconds', flush=True)

	results['simulation_config'] = config
	return results

#--------------------------------
# Seeds
#--------------------------------
def call_seed(config, scenario, k, call, r):
	return np.random.SeedSequence([config['random_seed'], scenario_codes[scenario], k, method_codes[call],
		r]).generate_state(4)

#--------------------------------
# Checkpoints
#--------------------------------
def unit_path(scenario, call, tag):
	return os.path.join(results_dir, 'checkpoints', scenario, call, tag + '.pkl')

def load_unit(scenario, call, tag):
	with open(unit_path(scenario, call, tag), 'rb') as f:
		return pickle.load(f)

#--------------------------------
# Design quantities, computed once and saved
#--------------------------------
def design_path(scenario, name):
	return os.path.join(results_dir, 'design', f'{scenario}_{name}.pkl')

# compute and save the knockoff SDP or the q lists
def save_design_quantity(config, scenario, name):
	pop = get_population(scenario)
	if name == 'diag_s':
		value = knockoff_sdp(get_covariance(scenario))
	else:
		ss_args = config['ss_args']
		value = {method:compute_q_list(ss_args['efp_list'], ss_args['tau'], assumption, pop.d, ss_args['B'])
			for method, assumption in config_ss_assumptions(config).items()}
	save_atomic(design_path(scenario, name), lambda f: pickle.dump(value, f))

# load the design quantities (computed first when missing)
def design_quantities(config, scenario, calls):
	design = {}
	for name in design_names(calls):
		path = design_path(scenario, name)
		if not os.path.exists(path):
			save_design_quantity(config, scenario, name)
		with open(path, 'rb') as f:
			design[name] = pickle.load(f)
	return design

#--------------------------------
# Work units and driver
#--------------------------------
# blocks of deleted observations, one work unit per block
def deletion_blocks(config):
	L = config['n_deletions']
	return [tuple(range(first, min(first + deletion_block, L))) for first in range(0, L, deletion_block)]

def deletion_tag(k, rows):
	return f'k{k:03d}_d{rows[0]:03d}-{rows[-1]:03d}'

# sources of randomness of a method
def method_kinds(method):
	return [kind for kind in kinds if not (kind == 'rerun' and call_of[method] in no_rerun_calls)]

# checkpoint tags of dataset k that enter a source of randomness
def run_tags(config, k, kind):
	if kind == 'rerun':
		return [f'k{k:03d}_r{r:02d}' for r in range(config['n_reruns'])]
	return [f'k{k:03d}_r00'] + [deletion_tag(k, rows) for rows in deletion_blocks(config)]

# work units of a call: the reruns, then the deletion blocks
def work_units(config, scenario, call):
	n_runs = 1 if call in no_rerun_calls else config['n_reruns']
	units = []
	for k in range(config['n_trials']):
		units += [(scenario, call, k, f'k{k:03d}_r{r:02d}', r, None) for r in range(n_runs)]
		units += [(scenario, call, k, deletion_tag(k, rows), 0, rows) for rows in deletion_blocks(config)]
	return units

# run a work unit and save its checkpoint
def run_unit(unit, config, design):
	scenario, call, k, tag, r, deleted = unit
	start = time.time()
	try:
		pop = get_population(scenario)
		X, y = pop.draw(design_n(config, scenario), k)
		fdr_list = config['fdr_list']
		kwargs = call_kwargs(config, call, scenario, design)
		if deleted is None:
			np.random.seed(call_seed(config, scenario, k, call, r))
			selected = run_call(call, X, y, fdr_list, kwargs)
			runtime = time.time() - start
		else:
			runs, runtime = [], []
			for row in deleted:
				row_start = time.time()
				np.random.seed(call_seed(config, scenario, k, call, deletion_seed + row))
				runs.append(run_call(call, np.delete(X, row, 0), np.delete(y, row), fdr_list, kwargs))
				runtime.append(time.time() - row_start)
			selected = {m:np.stack([run[m] for run in runs]) for m in runs[0]}
		out = {'shape':(len(fdr_list), pop.d), 'selected':{m:np.packbits(S, axis=-1) for m, S in selected.items()},
			'runtime':runtime}
		save_atomic(unit_path(scenario, call, tag), lambda f: pickle.dump(out, f))
		return {'unit':unit, 'wall':time.time() - start, 'error':None}
	except Exception:
		return {'unit':unit, 'wall':time.time() - start, 'error':traceback.format_exc()}

# calls of the methods to run, most expensive first
def config_calls(config):
	return [c for c in cost_order if any(call_of[m] == c for m in config['methods_to_run'])]

# run the units without a checkpoint
def run_units(config, units):
	pending = [u for u in units if not os.path.exists(unit_path(u[0], u[1], u[3]))]
	n_workers = config['n_workers']
	print(f'{len(units)} work units ({len(units) - len(pending)} with a checkpoint), {n_workers} worker(s)', flush=True)
	if not pending:
		return
	start = time.time()
	calls = {}
	for u in pending:
		calls.setdefault(u[0], set()).add(u[1])
	errors = []
	def report(info, i):
		if info['error'] is not None:
			errors.append(info)
			print(f"{describe_unit(info['unit'])} FAILED:\n{info['error']}", flush=True)
		else:
			print(f"{describe_unit(info['unit'])} done in {info['wall']:.1f} s; {i}/{len(pending)}, "
				f'{(time.time() - start) / 60:.1f} min', flush=True)
	if n_workers <= 1:
		design = {scenario:design_quantities(config, scenario, unit_calls) for scenario, unit_calls in calls.items()}
		print(f'design quantities (knockoff SDP, stability selection q lists) in {time.time() - start:.0f} s', flush=True)
		for i, u in enumerate(pending):
			report(run_unit(u, config, design[u[0]]), i + 1)
	else:
		with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context('spawn')) as ex:
			# compute the missing design quantities in parallel first
			missing = [(scenario, name) for scenario, unit_calls in calls.items() for name in design_names(unit_calls)
				if not os.path.exists(design_path(scenario, name))]
			for future in [ex.submit(save_design_quantity, config, scenario, name) for scenario, name in missing]:
				future.result()
			design = {scenario:design_quantities(config, scenario, unit_calls) for scenario, unit_calls in calls.items()}
			print(f'design quantities (knockoff SDP, stability selection q lists) in {time.time() - start:.0f} s', flush=True)
			futures = [ex.submit(run_unit, u, config, design[u[0]]) for u in pending]
			for i, future in enumerate(as_completed(futures)):
				report(future.result(), i + 1)
	print(f'units finished in {(time.time() - start) / 60:.1f} min', flush=True)
	if errors:
		raise RuntimeError(f'{len(errors)} work unit(s) failed (see above); rerun to retry them')

# all work units, most expensive call first
def simulation_units(config):
	if len(config['designs']) != 1:
		raise ValueError('Figure S5 needs exactly one design')
	return sorted([u for scenario, _ in config['designs'] for call in config_calls(config) for u in work_units(config, scenario, call)],
		key=lambda u: (cost_order.index(u[1]), -(1 if u[5] is None else len(u[5]))))

#--------------------------------
# Records
#--------------------------------
# mean over datasets of the finite values and its SE
def mean_se(x):
	n = np.isfinite(x).sum(0)
	mean = np.where(n > 0, np.nansum(x, 0) / np.maximum(n, 1), np.nan)
	centered = np.where(np.isfinite(x), x - mean, 0.0)
	se = np.where(n > 1, np.sqrt((centered ** 2).sum(0) / np.maximum(n - 1, 1) / np.maximum(n, 1)), np.nan)
	return mean, se

# record of one method and source of randomness
def conditional_record(scenario, n, pop, method, units):
	# selections of every run
	S = np.stack([np.concatenate([unit_selected(u, method).reshape((-1,) + u['shape']) for u in runs])
		for runs in units])
	M, R, G = S.shape[:3]
	phi = np.array([[phi_hat(S[i, :, g]) for g in range(G)] for i in range(M)])
	summary = {}
	summary['phi'], summary['phi_se'] = mean_se(phi)
	summary['empty_fraction'] = (S.sum(3) == 0).mean((0, 1))
	return {
		'params':{'scenario':scenario, 'n':n, 'd':pop.d, 'n_signals':int(pop.is_signal.sum()), 'runs_per_dataset':R},
		'summary':summary,
		'runtime':np.array([np.concatenate([np.atleast_1d(u['runtime']) for u in runs]) for runs in units])}

def build_records(config):
	results = {}
	for scenario, n in config['designs']:
		pop = get_population(scenario)
		for method in config['methods_to_run']:
			for kind in method_kinds(method):
				units = [[load_unit(scenario, call_of[method], tag) for tag in run_tags(config, k, kind)]
					for k in range(config['n_trials'])]
				results[f'{scenario}_{kind}_{method}'] = conditional_record(scenario, n, pop, method, units)
	return results
