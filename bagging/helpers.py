# Helper functions for result records, the stability estimate and files
"""
Helper functions of the simulations and applications: the Nogueira stability estimate Phi-hat
with its jackknife standard error, the smallest vote count k_min of a threshold, the result records
of the selections of a method (make_record), and saving and loading the checkpoint files.
"""

import os
import uuid

import numpy as np

#--------------------------------
# Stability index
#--------------------------------
# Nogueira stability estimator
def phi_hat(A, groups=None):
	A = np.asarray(A, float)
	M, d = A.shape
	theta = A.mean(0)
	theta_bar = theta.mean()
	denominator = theta_bar * (1 - theta_bar)
	if groups is None:
		if denominator <= 0:
			return np.nan
		return 1 - (M / (M - 1) * theta * (1 - theta)).mean() / denominator
	labels, sizes = np.unique(groups, return_counts=True)
	pairs = (sizes * (sizes - 1) / 2).sum()
	# squared differences over the pairs within each group
	sums = np.stack([A[groups == g].sum(0) for g in labels])
	return 1 - ((sizes[:, None] * sums - sums ** 2).sum(0) / (2 * pairs)).mean() / denominator

# Nogueira stability estimator and its jackknife standard error
def phi_hat_jackknife(A, groups):
	A = np.asarray(A, float)
	if groups is not None:
		labels = np.unique(groups)
		if len(labels) > 1:
			full = phi_hat(A, groups)
			loo = np.array([phi_hat(A[groups != g], groups[groups != g]) for g in labels])
			return full, np.sqrt((len(labels) - 1) / len(labels) * ((loo - loo.mean()) ** 2).sum())
	M = A.shape[0]
	full = phi_hat(A)
	# all M leave-one-out estimates at once
	theta = (A.sum(0)[None, :] - A) / (M - 1)
	theta_bar = theta.mean(1)
	denominator = theta_bar * (1 - theta_bar)
	if (denominator <= 0).any():
		return full, np.nan
	loo = 1 - ((M - 1) / (M - 2) * theta * (1 - theta)).mean(1) / denominator
	se = np.sqrt((M - 1) / M * ((loo - loo.mean()) ** 2).sum())
	return full, se

#--------------------------------
# Thresholding
#--------------------------------
# minimum vote count
def k_min(tau, B):
	k = int(tau * B)
	return k if k / B >= tau else k + 1

#--------------------------------
# Records
#--------------------------------
# record of the selections of one method and setting
def make_record(params, is_signal, selected, runtime, extra=None, groups=None, keep_selected=False, keep_counts=False):
	S = selected[:, None, :] if selected.ndim == 2 else selected
	G = S.shape[1]
	size = S.sum(2)

	phi, phi_se = np.empty(G), np.empty(G)
	for g in range(G):
		phi[g], phi_se[g] = phi_hat_jackknife(S[:, g, :], groups)

	summary = {
		'mean_size':size.mean(0),
		'phi':phi,
		'phi_se':phi_se,
		'n_empty':(size == 0).sum(0),
	}

	record = {
		'params':params,
		'runtime':np.asarray(runtime, float),
		'summary':summary,
	}

	if is_signal is not None:
		tp = S[:, :, is_signal].sum(2)
		fp = S[:, :, ~is_signal].sum(2)
		fdp = fp / np.maximum(size, 1)
		summary.update({'mean_tp':tp.mean(0), 'mean_fp':fp.mean(0), 'tpr':tp.mean(0) / is_signal.sum(), 'fdr':fdp.mean(0)})
		if keep_counts:
			record.update({'tp':tp, 'fp':fp, 'size':size})
	if extra:
		record.update(extra)
	if keep_selected:
		record['selected'] = np.packbits(S, axis=-1)
	return record

# boolean selections of a record
def unpack_selected(record):
	return np.unpackbits(record['selected'], axis=-1, count=record['params']['d']).astype(bool)

#--------------------------------
# Files
#--------------------------------
# save a file
def save_atomic(path, write):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	tmp = f'{path}.{uuid.uuid4().hex}.tmp'
	with open(tmp, 'wb') as f:
		write(f)
	os.replace(tmp, path)

# load a checkpoint
def load_checkpoint(file):
	if not os.path.exists(file):
		return {}
	with np.load(file) as f:
		return {key:f[key] for key in f.files}
