# The simulation function of Figure S7
"""
This is the simulation function used to run the simulations in figureS7.py (Figure S7 in Section
S6.4). The bagged decisions depend on the data only through the subsample sums, which are drawn from
their joint normal distribution given the subsamples.
"""

import os
import time

from joblib import Parallel, delayed
import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import norm

from bagging.helpers import k_min, load_checkpoint, make_record, save_atomic

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS7')

# columns per block of the overlap counts
column_block = 8192

#--------------------------------
# Simulation function
#--------------------------------
def run_simulation(simulation_config):

	start = time.time()

	config = simulation_config
	tau = config['tau']
	M = config['n_trials']

	results = {'simulation_config':config}

	for unit in work_units(config):
		setting, n, stream, pop, m, B_list = (unit[key] for key in ['setting', 'n', 'stream', 'pop', 'm', 'B_list'])
		t0 = time.time()
		counts, runtime = run_unit(n, m, B_list, unit['thresholds'], unit['seed_key'], M, unit['dtype'], config,
			unit['checkpoint_file'])
		for scheme, B in unit['schemes'].items():
			results[f'{setting}_{scheme}_n{n}'] = make_cell_record(setting, tau, pop, scheme, n, m, B, counts[B], runtime)
		print(f"{setting:6s} n={n:8d} stream={stream} m={m:7d} B={B_list} M={M} d={pop['b'].size}: "
			f"{time.time() - t0:7.1f} s", flush=True)

	runtime = time.time() - start
	print(f'Simulation time: {runtime:.1f} seconds')
	return results

#--------------------------------
# Subsampling and subsample sums
#--------------------------------
# overlap counts of the subsamples
def overlap_matrix(n, m, B, rng):
	if m <= 0.05 * n:
		idx = np.concatenate([rng.choice(n, m, replace=False) for _ in range(B)])
		W = csr_matrix((np.ones(B * m), idx, np.arange(0, B * m + 1, m)), shape=(B, n))
		return (W @ W.T).toarray()
	W = np.zeros((B, n), bool)
	for b in range(B):
		W[b, rng.choice(n, m, replace=False)] = True
	# overlap counts in blocks of columns
	G = np.zeros((B, B))
	for start in range(0, n, column_block):
		W_c = W[:, start:start + column_block].astype(np.float32)
		G += W_c @ W_c.T
	return G

# generate standardized subsample sums of the noise
def standardized_sums(n, m, B, d, rng, dtype, chunk):
	G = overlap_matrix(n, m, B, rng) / m
	# square root of G (from the eigendecomposition when Cholesky fails)
	try:
		L = np.linalg.cholesky(G)
	except np.linalg.LinAlgError:
		values, vectors = np.linalg.eigh(G)
		L = vectors * np.sqrt(np.maximum(values, 0))
	L = L.astype(dtype)
	for start in range(0, d, chunk):
		width = min(chunk, d - start)
		xi = rng.standard_normal((B, width), dtype=dtype)
		yield start, L @ xi

#--------------------------------
# One block of datasets
#--------------------------------
# vote counts at every B for a block of datasets
def run_block(n, m, B_list, thresholds, seed_key, ks, dtype, chunk):
	d = len(thresholds)
	B_max = max(B_list)
	counts = {B: np.zeros((len(ks), d), np.int16) for B in B_list}
	runtime = np.zeros(len(ks))
	for row, k in enumerate(ks):
		t0 = time.time()
		rng = np.random.default_rng(list(seed_key) + [n, k])
		for start, T in standardized_sums(n, m, B_max, d, rng, dtype, chunk):
			sel = T >= thresholds[None, start:start + T.shape[1]]
			for B in B_list:
				counts[B][row, start:start + T.shape[1]] = sel[:B].sum(axis=0)
		runtime[row] = time.time() - t0
	return counts, runtime

#--------------------------------
# Population and schemes
#--------------------------------
# population P_n at sample size n
def population(n, i_n, groups, tau):
	m_n = round(np.sqrt(n))
	names = list(groups)
	sizes = np.array([groups[g]['size'][i_n] for g in names])
	mus = np.array([groups[g]['mu'] for g in names])
	labels = np.repeat(np.arange(len(names)), sizes)
	b = norm.ppf(mus)[labels] / np.sqrt(m_n)
	return {'m_n':m_n, 'b':b, 'is_signal':mus[labels] > tau}

# subsample size
def scheme_m(rule, n, m_n):
	if rule == 'sqrt':
		return m_n
	return n // 2

# number of subsamples
def scheme_B(rule, n, m_n):
	if rule == 'sqrt':
		return n // m_n
	return rule

# group the schemes at n by subsample stream
def stream_plan(schemes, n, m_n):
	plan = {}
	for name, scheme in schemes.items():
		m = scheme_m(scheme['m'], n, m_n)
		B = scheme_B(scheme['B'], n, m_n)
		entry = plan.setdefault(scheme['stream'], {'m':m, 'schemes':{}})
		if entry['m'] != m:
			raise ValueError(f"the schemes of stream {scheme['stream']} must have the same m")
		entry['schemes'][name] = B
	return plan

#--------------------------------
# Records
#--------------------------------
# one record for (setting, scheme, n)
def make_cell_record(setting, tau, pop, scheme, n, m, B, counts, runtime):
	b, is_signal = pop['b'], pop['is_signal']
	A = counts >= k_min(tau, B)
	params = {'setting':setting, 'scheme':scheme, 'n':n, 'm':m, 'B':B, 'p':m / n, 'tau':tau, 'm_n':pop['m_n'], 'd':b.size,
		's_n':int(is_signal.sum())}
	return make_record(params, is_signal, selected=A, runtime=runtime)

#--------------------------------
# Work units
#--------------------------------
# joblib workers
def n_jobs(n_workers):
	return 1 if n_workers == 0 else n_workers

# run a work unit, or load it from its checkpoint
def run_unit(n, m, B_list, thresholds, seed_key, M, dtype, config, checkpoint_file):
	stored = load_checkpoint(checkpoint_file)
	if stored:
		return {B: stored[f'counts_B{B}'] for B in B_list}, stored['runtime']
	ks = np.arange(M)
	block = config['block_size']
	blocks = [ks[j:j + block] for j in range(0, M, block)]
	outs = Parallel(n_jobs=n_jobs(config['n_workers']))(delayed(run_block)(n, m, B_list, thresholds, seed_key, kb,
		dtype, config['feature_chunk']) for kb in blocks)
	counts = {B: np.concatenate([o[0][B] for o in outs]) for B in B_list}
	runtime = np.concatenate([o[1] for o in outs])
	save_atomic(checkpoint_file, lambda f: np.savez_compressed(f, runtime=runtime, **{f'counts_B{B}': c for B, c in counts.items()}))
	return counts, runtime

# all work units with the inputs of run_unit
def work_units(config):
	units = []
	for setting, setup in config['settings'].items():
		for i_n, n in enumerate(config['n_list']):

			pop = population(n, i_n, setup['groups'], config['tau'])
			plan = stream_plan(setup['schemes'], n, pop['m_n'])

			for stream, entry in plan.items():
				m = entry['m']
				units.append({
					'setting':setting, 'n':n, 'stream':stream, 'pop':pop, 'm':m, 'schemes':entry['schemes'],
					'B_list':sorted(set(entry['schemes'].values())),
					'thresholds':-np.sqrt(m) * pop['b'],
					'seed_key':(config['random_seed'], stream),
					'dtype':setup['dtype'],
					'checkpoint_file':os.path.join(results_dir, 'checkpoints',
						f'{setting}_stream{stream}_n{n}.npz'),
				})
	return units
