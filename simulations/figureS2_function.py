# The simulation function of Figure S2
"""
This is the simulation function used by simulations/figureS2.py (Figure S2 in Section S6.1). It runs every method once
on the datasets of each design.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
import pickle
import time
import traceback

import numpy as np

from bagging.helpers import make_record, save_atomic
from simulations.generate_data import get_covariance, get_population, scenarios
from simulations.methods import compute_q_list, knockoff_sdp, run_method, ss_assumptions

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS2')

# call of each method
call_of = {'bh':'bh', 'ko':'ko', 'derandom_knock':'derandom_knock', 'mb':'ss', 'cpss':'ss', 'ipss':'ipss'}

# calls from the most to the least expensive
cost_order = ['derandom_knock', 'ko', 'ipss', 'ss', 'bh']

# codes of the designs and the method calls in the seeds
scenario_codes = {'independent':1, 'toeplitz_0.5':2, 'toeplitz_0.8':3, 'genotypes':4}
method_codes = {'bh':1, 'ipss':2, 'ss':3, 'ko':4, 'derandom_knock':5}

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
# Sample size and seeds
#--------------------------------
def design_n(config, scenario):
	return dict(config['designs'])[scenario]

def call_seed(config, scenario, k, call):
	return np.random.SeedSequence([config['random_seed'], scenario_codes[scenario], k,
		method_codes[call]]).generate_state(4)

#--------------------------------
# Method calls
#--------------------------------
# error bound of the stability selection methods to run
def config_ss_assumptions(config):
	return {method:assumption for method, assumption in ss_assumptions.items() if method in config['methods_to_run']}

# keyword arguments of a call of simulations.methods.run_method
def call_kwargs(config, call, scenario, design):
	if call == 'ss':
		return dict(config['ss_args'], q_lists=design['q_lists'])
	if call == 'ko':
		return {'Sigma':get_covariance(scenario), 'diag_s':design['diag_s']}
	if call == 'derandom_knock':
		return {'Sigma':get_covariance(scenario), 'diag_s':design['diag_s'], 'n_copies':config['n_copies']}
	return {}

# selections of every method of a call
def run_call(call, X, y, fdr_list, kwargs):
	selected = run_method(X, y, fdr_list, call, kwargs)
	return selected if call == 'ss' else {call:selected}

#--------------------------------
# Checkpoints
#--------------------------------
def unit_path(scenario, call, tag):
	return os.path.join(results_dir, 'checkpoints', scenario, call, tag + '.pkl')

def load_unit(scenario, call, tag):
	with open(unit_path(scenario, call, tag), 'rb') as f:
		return pickle.load(f)

# selections of a method stored in a unit
def unit_selected(unit, method):
	d = unit['shape'][1]
	return np.unpackbits(unit['selected'][method], axis=-1, count=d).astype(bool)

#--------------------------------
# Design quantities, computed once and saved
#--------------------------------
# design quantities and the calls that use them
design_calls = {'diag_s':('ko', 'derandom_knock'), 'q_lists':('ss',)}

# file of a design quantity
def design_path(scenario, name):
	if name == 'q_lists':
		return os.path.join(results_dir, 'design', f"q_lists_d{scenarios[scenario]['d']}.pkl")
	return os.path.join(results_dir, 'design', f'{scenario}_{name}.pkl')

# the design quantities that the given calls use
def design_names(calls):
	return [name for name, users in design_calls.items() if any(call in calls for call in users)]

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

# load the design quantities of the given calls (computed if missing)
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
# run one call on dataset k and save its checkpoint
def run_unit(unit, config, design):
	scenario, call, k, tag = unit
	start = time.time()
	try:
		# Generate data
		pop = get_population(scenario)
		X, y = pop.draw(design_n(config, scenario), k)
		fdr_list = config['fdr_list']
		seed = call_seed(config, scenario, k, call)
		kwargs = call_kwargs(config, call, scenario, design)
		# set random seed
		np.random.seed(seed)
		selected = run_call(call, X, y, fdr_list, kwargs)
		runtime = time.time() - start
		out = {'shape':(len(fdr_list), pop.d), 'selected':{m:np.packbits(S, axis=-1) for m, S in selected.items()},
			'runtime':runtime}
		save_atomic(unit_path(scenario, call, tag), lambda f: pickle.dump(out, f))
		return {'unit':unit, 'wall':time.time() - start, 'error':None}
	except Exception:
		return {'unit':unit, 'wall':time.time() - start, 'error':traceback.format_exc()}

# calls of the methods to run, most expensive first
def config_calls(config):
	return [c for c in cost_order if any(call_of[m] == c for m in config['methods_to_run'])]

# short description of a unit (scenario, call, checkpoint tag)
def describe_unit(unit):
	return f'{unit[0]} {unit[1]} {unit[3]}'

# run the units without a checkpoint
def run_units(config, units):
	pending = [u for u in units if not os.path.exists(unit_path(u[0], u[1], u[3]))]
	n_workers = config['n_workers']
	print(f'{len(units)} work units ({len(units) - len(pending)} with a checkpoint), {n_workers} worker(s)', flush=True)
	if not pending:
		return
	start = time.time()
	# calls with pending units in each design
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
			# compute the missing design quantities in parallel
			missing = {}
			for scenario, unit_calls in calls.items():
				for name in design_names(unit_calls):
					path = design_path(scenario, name)
					if not os.path.exists(path):
						missing[path] = (scenario, name)
			for future in [ex.submit(save_design_quantity, config, scenario, name) for scenario, name in missing.values()]:
				future.result()
			design = {scenario:design_quantities(config, scenario, unit_calls) for scenario, unit_calls in calls.items()}
			print(f'design quantities (knockoff SDP, stability selection q lists) in {time.time() - start:.0f} s', flush=True)
			futures = [ex.submit(run_unit, u, config, design[u[0]]) for u in pending]
			for i, future in enumerate(as_completed(futures)):
				report(future.result(), i + 1)
	print(f'units finished in {(time.time() - start) / 60:.1f} min', flush=True)
	if errors:
		raise RuntimeError(f'{len(errors)} work unit(s) failed (see above); rerun to retry them')

# every work unit, most expensive call first
def simulation_units(config):
	if len(dict(config['designs'])) < len(config['designs']):
		raise ValueError('each population can appear only once in designs')
	return [(scenario, call, k, dataset_tag(k)) for call in config_calls(config) for scenario, _ in config['designs']
		for k in range(config['n_trials'])]

#--------------------------------
# Records
#--------------------------------
# largest fraction of empty selections at which stability is shown
max_empty_fraction = 0.5

def dataset_tag(k):
	return f'k{k:03d}'

def build_records(config):
	results = {}
	for scenario, n in config['designs']:
		pop = get_population(scenario)
		for method in config['methods_to_run']:
			units = [load_unit(scenario, call_of[method], dataset_tag(k)) for k in range(config['n_trials'])]
			params = {'scenario':scenario, 'n':n, 'd':pop.d, 'n_signals':int(pop.is_signal.sum()), 'call':call_of[method]}
			results[f'{scenario}_{method}'] = make_record(params, pop.is_signal,
				selected=np.stack([unit_selected(u, method) for u in units]), runtime=[u['runtime'] for u in units])
	return results

# per target: fraction of the datasets whose selection is empty
def empty_fraction(record):
	return record['summary']['n_empty'] / len(record['runtime'])

# values with NaN where stability is not shown
def shown(values, fraction_empty):
	return np.where(fraction_empty > max_empty_fraction, np.nan, values)
