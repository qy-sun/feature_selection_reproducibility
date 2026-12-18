# Implement bagged feature selection (Algorithm 1)
"""
The main function is bagged_selection.

Several values of B use nested subsamples of one seeded stream.
"""

import time

from joblib import Parallel, delayed
import numpy as np

from bagging.base_selectors import get_selector

#--------------------------------
# Main function
#--------------------------------
def bagged_selection(X, y, base_selector, m, B_list, seed, selector_seed=None, tau=None, standardize=True, n_jobs=1,
	return_selections=False):
	B_list = sorted({int(B) for B in np.atleast_1d(B_list)})
	n = np.asarray(X).shape[0]
	S, runtime = subsample_selections(X, y, base_selector, m, B_list[-1], seed, selector_seed=selector_seed,
		standardize=standardize, n_jobs=n_jobs)
	pihat = selection_frequencies(S, B_list)
	out = {'B_list':np.array(B_list), 'pihat':pihat, 'runtime':runtime, 'm':m, 'p':m / n, 'standardize':standardize}
	if tau is not None:
		out['tau'] = tau
		out['selected'] = bagged_select(pihat, tau)
	if return_selections:
		out['selections'] = S
	return out

#--------------------------------
# Subsamples and seeds
#--------------------------------
# B subsamples of size m without replacement
def subsample_indices(n, m, B, seed):
	if not 1 <= m <= n:
		raise ValueError(f'subsample size m = {m} must be in [1, n = {n}]')
	rng = np.random.default_rng(seed)
	return np.stack([rng.permutation(n)[:m] for _ in range(B)])

# seeds xi_b of the base selector on the subsamples
def selector_seeds(B, seed):
	return np.random.default_rng(seed).integers(0, 2 ** 31 - 1, size=B)

# default seed stream of the base selector
def default_selector_seed(seed):
	ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
	return np.random.SeedSequence(ss.entropy, spawn_key=ss.spawn_key + (2 ** 32 - 1,))

#--------------------------------
# Selections
#--------------------------------
# base selector on the full data, with its runtime
def base_selection(X, y, base_selector, seed, standardize):
	t0 = time.time()
	selected = get_selector(base_selector, standardize)(X, y, seed=seed)
	return selected, time.time() - t0

# base selector on one subsample, with its runtime
def fit_one(select, X, y, rows, seed):
	t0 = time.time()
	selected = select(X[rows], y[rows], seed=seed)
	return np.asarray(selected, bool), time.time() - t0

# subsampler for estimating conditional selection probabilities
def subsample_selections(X, y, base_selector, m, B, seed, selector_seed, standardize, first=0, n_jobs=1):
	X, y = np.asarray(X, float), np.asarray(y)
	n = X.shape[0]
	idx = subsample_indices(n, m, B, seed)[first:]
	select = get_selector(base_selector, standardize)
	if selector_seed is None:
		selector_seed = default_selector_seed(seed)
	xi = selector_seeds(B, selector_seed)[first:]
	out = Parallel(n_jobs=n_jobs)(delayed(fit_one)(select, X, y, idx[b], int(xi[b])) for b in range(B - first))
	return np.stack([s for s, _ in out]), np.array([r for _, r in out])

# estimated conditional selection probabilities at every B
def selection_frequencies(selections, B_list):
	return np.stack([selections[:B].sum(0) / B for B in B_list])

# bagged selection
def bagged_select(pihat, tau):
	return pihat >= tau
