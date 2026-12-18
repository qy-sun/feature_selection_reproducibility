# Feature selection methods at a target FDR
"""
The feature selection methods of simulations/figureS2.py and simulations/figureS5.py. The main
function is run_method. Every method returns its selections at each target FDR of fdr_list.
Knockoffs and derandomized knockoffs run the R code of simulations/methods.r.
"""

import os
import warnings

from ipss import ipss
import numpy as np
from rpy2 import robjects
from rpy2.robjects import numpy2ri
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr
from rpy2.robjects.vectors import IntVector, FloatVector, StrVector, BoolVector, NULL
from sklearn.linear_model import Lasso, lasso_path
from sklearn.preprocessing import StandardScaler
from statsmodels.api import OLS, add_constant
from statsmodels.stats.multitest import multipletests

stabs = importr('stabs')

r_file = os.path.join(os.path.dirname(__file__), 'methods.r')
robjects.r.source(r_file)

#--------------------------------
# Main function
#--------------------------------
def run_method(X, y, fdr_list, method_name, kwargs):
	method_list = {
		'bh':run_bh,
		'derandom_knock':run_derandomized_knockoffs,
		'ipss':run_ipss,
		'ko':run_knockoffs,
		'ss':run_ss,
	}
	return method_list[method_name](X, y, fdr_list, **kwargs)

#--------------------------------
# Benjamini-Hochberg
#--------------------------------
# OLS p-values (1 for a constant column)
def run_bh(X, y, fdr_list):
	varying = np.ptp(X, axis=0) > 0
	p_values = np.ones(X.shape[1])
	fit = OLS(y, add_constant(X[:, varying])).fit()
	if fit.df_resid <= 0 or fit.model.rank < fit.model.exog.shape[1]:
		raise ValueError('BH requires a full-rank design with positive residual degrees of freedom')
	p_values[varying] = fit.pvalues[1:]
	# BH selection at each target FDR (none at 0)
	return np.array([multipletests(p_values, alpha=target_fdr, method='fdr_bh')[0] if target_fdr > 0
		else np.zeros(p_values.size, bool) for target_fdr in fdr_list])

#--------------------------------
# CPSS and MB
#--------------------------------
# error bound of each method (R stabs assumption)
ss_assumptions = {'cpss':'r-concave', 'mb':'none'}

def compute_alphas(X, y, n_alphas, max_features):
	n, p = X.shape
	alpha_max = 2 * np.max(np.abs(np.dot(X.T,y))) / n
	selector = Lasso(warm_start=True)
	if np.isnan(alpha_max):
		alpha_max = 100
	alpha_min = alpha_max * 1e-10
	test_alphas = np.logspace(np.log10(alpha_max/2), np.log10(alpha_min), 100)
	for alpha in test_alphas:
		selector.set_params(alpha=alpha)
		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			selector.fit(X,y)
		num_selected = np.sum(selector.coef_ != 0)
		if num_selected >= max_features:
			alpha_min = alpha
			break
	alphas = np.logspace(np.log10(alpha_max), np.log10(alpha_min), n_alphas)
	return alphas

# l1-regularized linear regression (lasso)
def fit_l1_regressor(X, y, alphas):
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		_, coefs, _ = lasso_path(X, y, alphas=alphas)
	return (coefs.T != 0).astype(int)

# subsampler for estimating selection probabilities
def selection(X, y, alphas, selector):
	n, p = X.shape
	indices = np.arange(n)
	np.random.shuffle(indices)
	n_split = int(len(indices) / 2)
	indicators = np.empty((len(alphas), 2, p))
	for half in range(2):
		idx = indices[:n_split] if half == 0 else indices[n_split:]
		indicators[:, half, :] = np.array(selector(X[idx,:], y[idx], alphas))
	return indicators

def compute_stability_paths(X, y, B, n_alphas):

	# reshape response
	if len(y.shape) > 1:
		y = y.ravel()

	# standardize and center data
	X = StandardScaler().fit_transform(X)
	y = y - np.mean(y)

	# dimensions
	n, p = X.shape

	# maximum number of features for l1 regularized selectors (to avoid computational issues)
	max_features = 0.75 * p

	# alphas
	alphas = compute_alphas(X, y, n_alphas, max_features)

	# estimate selection probabilities
	results = np.array([selection(X, y, alphas, fit_l1_regressor) for _ in range(B)])

	# aggregate results
	Z = np.zeros((n_alphas, 2*B, p))
	for b in range(B):
		Z[:, 2*b:2*(b + 1), :] = results[b,:,:,:]

	# average number of features selected (q)
	average_selected = np.array([np.mean(np.sum(Z[i,:,:], axis=1)) for i in range(n_alphas)])

	# stability paths
	stability_paths = np.empty((n_alphas,p))
	for i in range(n_alphas):
		stability_paths[i] = Z[i].mean(axis=0)

	# stop if all stability paths stop changing (after burn-in period where mean selection probability < 0.01)
	stop_index = n_alphas
	for i in range(2,len(alphas)):
		if np.isclose(stability_paths[i,:], np.zeros(p)).all():
			continue
		else:
			diff = stability_paths[i,:] - stability_paths[i-2,:]
			mean = np.mean(stability_paths[i,:])
			if np.isclose(diff, np.zeros(p)).all() and mean > 0.01:
				stop_index = i
				break

	# truncate stability paths at stop index
	stability_paths = stability_paths[:stop_index,:]
	alphas = alphas[:stop_index]
	average_selected = average_selected[:stop_index]

	return {'stability_paths':stability_paths, 'average_selected':average_selected, 'alphas':alphas}

# construct list of average number of features selected cutoffs
def compute_q_list(efp_list, tau, method, p, B, sampling_type='SS'):
	q_list = []
	for efp in efp_list:
		if efp == 0:
			q_list.append(0)
		else:
			q = stabsel_q(p, cutoff=tau, PFER=efp, B=B, assumption=method, sampling_type=sampling_type)
			q_list.append(q)
	return q_list

def stabsel_q(p, cutoff, PFER, B=50, assumption='unimodal', sampling_type='SS', verbose=False):
	p_r = IntVector([p])
	cutoff_r = FloatVector([cutoff])
	PFER_r = FloatVector([PFER])
	B_r = IntVector([B]) if B is not None else NULL
	assumption_r = StrVector([assumption])
	sampling_type_r = StrVector([sampling_type])
	verbose_r = BoolVector([verbose])

	# Call the stabsel_parameters function with PFER and cutoff, letting it find q
	result = stabs.stabsel_parameters(
		p=p_r, cutoff=cutoff_r, PFER=PFER_r,
		B=B_r, assumption=assumption_r,
		sampling_type=sampling_type_r, verbose=verbose_r
	)

	# Extract the value of q from the result
	q = int(result.rx2('q')[0])

	return q

def compute_qvalues(efp_scores):
	T = list(efp_scores.values())
	fdrs = []
	for t in T:
		efp_scores_leq_t = [score for score in efp_scores.values() if score <= t]
		FP = max(efp_scores_leq_t)
		S = len(efp_scores_leq_t)
		fdrs.append((t, FP/S))
	q_values = {
		feature: min(fdr for t, fdr in fdrs if score <= t)
		for feature, score in efp_scores.items()
	}
	return q_values

# CPSS and MB from the same lasso stability paths
def run_ss(X, y, fdr_list, q_lists, efp_list, tau, B, n_alphas):

	output = compute_stability_paths(X, y, B, n_alphas)
	stability_paths = output['stability_paths']
	average_selected = output['average_selected']

	p = stability_paths.shape[1]

	selected = {}
	for method, q_list in q_lists.items():
		# E(FP) scores (smallest target E(FP) at which a feature is selected)
		efp_scores = p * np.ones(p)
		already_selected = []
		for idx, efp in enumerate(efp_list):
			if efp == 0:
				continue
			q = q_list[idx]
			stop_index = max(np.argmin(np.abs(average_selected - q)), 1)
			stability_scores = np.max(stability_paths[:stop_index, :], axis=0)
			for j in range(p):
				if stability_scores[j] >= tau and j not in already_selected:
					efp_scores[j] = efp
					already_selected.append(j)
		# q-values from the E(FP) scores
		q_values = compute_qvalues(dict(zip(np.arange(p), efp_scores)))
		q_values = np.array([q_values[j] for j in range(p)])
		selected[method] = q_values[None, :] <= fdr_list[:, None]
	return selected

#--------------------------------
# IPSS
#--------------------------------
def run_ipss(X, y, fdr_list):
	p = X.shape[1]
	result = ipss(X, y, selector='l1')
	q_values = np.array([result['q_values'][j] for j in range(p)])
	return q_values[None, :] <= fdr_list[:, None]

#--------------------------------
# Knockoffs and derandomized knockoffs
#--------------------------------
# diagonal s of the knockoff construction
def knockoff_sdp(Sigma):
	solve_sdp_r = robjects.r['create.solve_sdp']
	with localconverter(robjects.default_converter + numpy2ri.converter):
		return solve_sdp_r(Sigma)

# knockoff statistics W, one row per knockoff copy
def knockoff_statistics(X, y, Sigma, diag_s, n_copies):
	ko_statistics_r = robjects.globalenv['ko_statistics']
	with localconverter(robjects.default_converter + numpy2ri.converter):
		return ko_statistics_r(X, y, Sigma, diag_s, n_copies)

# candidate thresholds t and the knockoff ratio at each t
def threshold_tables(W, offset):
	p = len(W)
	ts = np.sort(np.concatenate([[0.0], np.abs(W)]))
	Ws = np.sort(W)
	n_neg = np.searchsorted(Ws, -ts, side='right')
	n_pos = p - np.searchsorted(Ws, ts, side='left')
	ratio = (offset + n_neg) / np.maximum(1, n_pos)
	return ts, ratio

# knockoff threshold
def knockoff_threshold(ts, ratio, fdr):
	ok = np.nonzero(ratio <= fdr)[0]
	return ts[ok[0]] if len(ok) > 0 else np.inf

# e-BH selections of derandomized knockoffs
def ebh_selections(stat_mat, fdr_list, offset=1.0):
	M, p = stat_mat.shape
	tables = [threshold_tables(W, offset) for W in stat_mat]
	pos_desc = [np.sort(W[W > 0])[::-1] for W in stat_mat]
	S = np.zeros((len(fdr_list), p), bool)
	for g, alpha in enumerate(fdr_list):
		if alpha <= 0:
			continue
		gamma = alpha / 2
		# e-values of every copy at its early-stopped knockoff+ threshold
		E_mat = np.zeros((M, p))
		for m in range(M):
			W = stat_mat[m]
			tau0 = knockoff_threshold(*tables[m], gamma)
			if np.sum(W > 0) >= 1 / gamma:
				kk = int(np.ceil(1 / gamma)) - 1
				tau = min(tau0, pos_desc[m][kk - 1])
			else:
				tau = min(tau0, 0.0)
			E_mat[m] = (W >= tau) / (1 + np.sum(W <= -tau))
		# e-BH on the averaged e-values
		E = p * E_mat.mean(0)
		order = np.argsort(-E, kind='stable')
		comp = E[order] >= (p / alpha / np.arange(1, p + 1))
		if comp.any():
			S[g, order[:np.nonzero(comp)[0].max() + 1]] = True
	return S

# seed R from the numpy global stream
def seed_r_from_numpy():
	robjects.r(f'set.seed({np.random.randint(1, 2**31 - 1)})')

# knockoffs with one copy and the knockoff+ threshold
def run_knockoffs(X, y, fdr_list, Sigma, diag_s):
	seed_r_from_numpy()
	W = knockoff_statistics(X, y, Sigma, diag_s, 1)[0]
	ts, ratio = threshold_tables(W, 1.0)
	return np.array([W >= knockoff_threshold(ts, ratio, target_fdr) for target_fdr in fdr_list])

def run_derandomized_knockoffs(X, y, fdr_list, Sigma, diag_s, n_copies):
	seed_r_from_numpy()
	W = knockoff_statistics(X, y, Sigma, diag_s, n_copies)
	return ebh_selections(W, fdr_list)
