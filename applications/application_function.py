# The main application function
"""
This is the application function used to run the real data analyses described in Section 5.2
and Section S7 of the Supplement (applications/bbqtl.py and applications/tcga.py). The results
of these analyses are shown in Figures 6 and 7 in the main text and Figure S8 and Tables S3
through S6 in the Supplement. On the datasets of each size n0, from one or more partitions of the
pool into disjoint datasets, every base selector is fitted once and bagged with m = n0/2 and
m = fixed_m, and the selections on the datasets of the largest n0 are evaluated by their held-out
mean squared error.
"""

import os
import time

from joblib import Parallel, delayed
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from bagging.helpers import load_checkpoint, make_record, save_atomic, unpack_selected
from bagging.main import base_selection, subsample_selections

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# codes of the seed streams
streams = {'rows':0, 'subsamples':1, 'selector_seeds':2, 'base_seed':3, 'holdout':4, 'prediction':5}

# predictive models of the held-out MSE
predictors = ['linear', 'random_forest', 'gradient_boosting']

#--------------------------------
# Application function
#--------------------------------
def run_application(simulation_config):

	# start timer
	start = time.time()

	# Store simulation details
	data = load_data(simulation_config)
	simulation_config.update({
		'd':data['d'],
		'N':data['N'],
		'N_pool':data['N_pool'],
		'n_datasets':{n0:n_datasets(simulation_config, n0) for n0 in simulation_config['n0_list']},
	})

	# run the work units and build the records
	outputs = run_tasks(simulation_config, make_tasks(simulation_config))
	results = build_records(simulation_config, outputs)
	add_predictions(simulation_config, results)

	runtime = time.time() - start
	print(f'Application time: {runtime:.1f} seconds')

	results['simulation_config'] = simulation_config
	return results

#--------------------------------
# Data, subsample sizes and seeds
#--------------------------------
# seed of the random forest for the held-out MSE
def prediction_seed(config, n0, k):
	return int(np.random.default_rng(seed_key(config, n0, k, 'prediction')).integers(0, 2 ** 31 - 1))

def seed_key(config, n, k, stream):
	return [config['random_seed'], n, k, streams[stream]]

def base_seed(config, n0, k):
	return int(np.random.default_rng(seed_key(config, n0, k, 'base_seed')).integers(0, 2 ** 31 - 1))

# pool and held-out rows (whole groups of identical feature vectors)
def holdout_split(X, fraction, seed):
	groups = np.unique(X, axis=0, return_inverse=True)[1]
	order = np.random.default_rng(seed).permutation(groups.max() + 1)
	last = np.searchsorted(np.cumsum(np.bincount(groups)[order]), fraction * len(groups))
	held_out = np.isin(groups, order[:last + 1])
	return np.flatnonzero(~held_out), np.flatnonzero(held_out)

data_cache = {}

# load data (pool and held-out rows, centered within stratum when given)
def load_data(config):
	key = (config['data_file'], config['holdout_fraction'], config['random_seed'])
	if key not in data_cache:
		with np.load(os.path.join(repo_root, 'data', config['data_file'])) as data:
			y = data['y']
			X = np.unpackbits(data['X_packed'], axis=1, count=len(data['names'])) if 'X_packed' in data.files else data['X']
			X = X.astype(float)
			stratum = data['stratum'] if 'stratum' in data.files else None
		pool, held_out = holdout_split(X, config['holdout_fraction'], seed_key(config, len(y), 0, 'holdout'))
		X_pool, y_pool, X_test, y_test = X[pool], y[pool], X[held_out], y[held_out]
		if stratum is not None:
			for s in np.unique(stratum):
				in_pool, in_test = stratum[pool] == s, stratum[held_out] == s
				x_mean, y_mean = X_pool[in_pool].mean(0), y_pool[in_pool].mean()
				X_pool[in_pool] -= x_mean
				y_pool[in_pool] -= y_mean
				X_test[in_test] -= x_mean
				y_test[in_test] -= y_mean
		data_cache[key] = {'X':X_pool, 'y':y_pool, 'X_test':X_test, 'y_test':y_test, 'N':len(y), 'N_pool':len(pool),
			'd':X.shape[1]}
	return data_cache[key]

# K datasets per partition and R partitions for size n0
def partition_plan(config, n0):
	K = load_data(config)['N_pool'] // n0
	if config['datasets_per_partition'] is not None:
		K = min(K, config['datasets_per_partition'])
	return K, 1 if config['M'] is None else -(-config['M'] // K)

# number of datasets of size n0
def n_datasets(config, n0):
	K, R = partition_plan(config, n0)
	return K * R

# draw dataset k of size n0 from its partition
def draw_dataset(config, n0, k):
	data = load_data(config)
	r, j = divmod(k, partition_plan(config, n0)[0])
	rows = np.random.default_rng(seed_key(config, n0, r, 'rows')).permutation(data['N_pool'])[j * n0:(j + 1) * n0]
	return data['X'][rows], data['y'][rows]

# subsample sizes of the bagged selectors
def subsample_sizes(config, n0):
	return [n0 // 2, config['fixed_m']]

#--------------------------------
# Held-out prediction
#--------------------------------
# held-out MSE of each predictive model
def prediction_errors(config, X, y, selected, seed):
	data = load_data(config)
	mean, sd = y.mean(), y.std()
	y_train, y_test = (y - mean) / sd, (data['y_test'] - mean) / sd
	if not selected.any():
		return dict.fromkeys(predictors, float(np.mean(y_test ** 2)))
	scaler = StandardScaler().fit(X[:, selected])
	X_train, X_test = scaler.transform(X[:, selected]), scaler.transform(data['X_test'][:, selected])
	p = X_train.shape[1]
	models = {
		'linear':LassoCV() if p > X_train.shape[0] else LinearRegression(),
		'random_forest':RandomForestRegressor(max_features=1/3, random_state=seed, n_jobs=1),
		'gradient_boosting':XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.3 if p > 100 else 0.1, n_jobs=1),
	}
	errors = {}
	for name, model in models.items():
		model.fit(X_train, y_train)
		errors[name] = float(np.mean((y_test - model.predict(X_test)) ** 2))
	return errors

#--------------------------------
# Work units and checkpoints
#--------------------------------
# checkpoint file of a work unit
def task_file(config, task):
	method, n0, k = task
	return os.path.join(repo_root, 'results', config['simulation_name'], 'checkpoints', method, f'n{n0}', f'k{k:03d}.npz')

# run a work unit, or load it from its checkpoint
def run_task(config, task):
	method, n0, k = task
	file = task_file(config, task)
	stored = load_checkpoint(file)
	if not stored:
		X, y = draw_dataset(config, n0, k)
		stored['base'], stored['base_runtime'] = base_selection(X, y, method, seed=base_seed(config, n0, k),
			standardize=config['standardize'])
		for m in subsample_sizes(config, n0):
			stored[f'S_m{m}'], stored[f'runtime_m{m}'] = subsample_selections(X, y, method, m, config['B'],
				seed=seed_key(config, n0, k, 'subsamples'), selector_seed=seed_key(config, n0, k, 'selector_seeds'),
				standardize=config['standardize'])
		save_atomic(file, lambda f: np.savez_compressed(f, **stored))

	out = {'base':stored['base'], 'base_runtime':float(stored['base_runtime']), 'm':{}}
	for m in subsample_sizes(config, n0):
		out['m'][m] = {'counts':stored[f'S_m{m}'].sum(0).astype(np.int32),
			'runtime':float(stored[f'runtime_m{m}'].sum())}
	return out

# list of work units, largest n0 of every selector first
def make_tasks(config):
	return [(method, n0, k) for method in config['methods_to_run'] for n0 in sorted(config['n0_list'], reverse=True)
		for k in range(n_datasets(config, n0))]

def run_tasks(config, tasks):
	n_workers = config['n_workers']
	done = sum(os.path.exists(task_file(config, t)) for t in tasks)
	print(f'{len(tasks)} work units ({done} with a checkpoint), {n_workers} worker(s)', flush=True)
	if n_workers <= 1:
		output = [run_task(config, t) for t in tasks]
	else:
		output = Parallel(n_jobs=n_workers, batch_size=1, verbose=5)(delayed(run_task)(config, t) for t in tasks)
	return dict(zip(tasks, output))

#--------------------------------
# Records
#--------------------------------
# key of a record
def record_key(method, n0, version, m=None):
	return f'{method}_n{n0}_{version}' if m is None else f'{method}_n{n0}_m{m}_{version}'

def build_records(config, outputs):
	tau, B = config['tau'], config['B']
	params = {'application':config['simulation_name'], 'N':config['N'], 'N_pool':config['N_pool'], 'd':config['d']}
	results = {}
	for method in config['methods_to_run']:
		for n0 in config['n0_list']:
			K, R = partition_plan(config, n0)
			datasets = np.arange(K * R)
			groups = datasets // K
			rows = [outputs[(method, n0, int(k))] for k in datasets]
			design = dict(params, n=n0, datasets_per_partition=K, partitions=R)

			# base selector results
			base = np.stack([r['base'] for r in rows])
			results[record_key(method, n0, 'base')] = make_record(dict(design, version='base'), None, selected=base,
				runtime=[r['base_runtime'] for r in rows], groups=groups, keep_selected=True)

			for m in subsample_sizes(config, n0):
				# bagged selector results
				pihat = np.stack([r['m'][m]['counts'] for r in rows]) / B
				results[record_key(method, n0, 'bagged', m)] = make_record(dict(design, version='bagged', m=m, p=m / n0, B=B,
					tau=tau), None, selected=pihat >= tau, runtime=[r['m'][m]['runtime'] for r in rows], groups=groups,
					extra={'pihat':pihat}, keep_selected=True)
	return results

# mean pihat_f over the datasets of a record, from the vote counts
def mean_pihat(record):
	pihat, B = record['pihat'], record['params']['B']
	return np.rint(B * pihat).sum(0) / (B * len(pihat))

# held-out MSEs of the records at the largest n0
def add_predictions(config, results):
	n0 = max(config['n0_list'])
	M = config['n_datasets'][n0]
	keys = [key for key in results if results[key]['params']['n'] == n0]
	selected = {key:unpack_selected(results[key])[:, 0] for key in keys}
	units = [(k, key) for k in range(M) for key in keys + [None]]

	def errors(k, key):
		X, y = draw_dataset(config, n0, k)
		return prediction_errors(config, X, y, np.ones(config['d'], bool) if key is None else selected[key][k], prediction_seed(config, n0, k))

	if config['n_workers'] <= 1:
		output = [errors(k, key) for k, key in units]
	else:
		output = Parallel(n_jobs=config['n_workers'], batch_size=1)(delayed(errors)(k, key) for k, key in units)
	table = dict(zip(units, output))
	mse_all = {name:np.array([table[(k, None)][name] for k in range(M)]) for name in predictors}
	for key in keys:
		results[key]['mse'] = {name:np.array([table[(k, key)][name] for k in range(M)]) for name in predictors}
		results[key]['mse_all'] = mse_all

# smallest mean held-out MSE over the predictive models
def best_mse(errors):
	return min(float(np.mean(errors[name])) for name in predictors)
