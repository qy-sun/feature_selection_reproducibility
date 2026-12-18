# Generate data for the regression simulations
"""
Fixed populations of the regression simulations in Section 5 and the Supplement. A population fixes the feature
design, the signal locations, signs and magnitudes, and the noise level once; get_population(name).draw(n, k)
gives dataset k of size n, so every method is run on the same datasets. The designs independent, toeplitz_0.5,
toeplitz_0.8 and genotypes (segregants of the yeast cross of data/bbqtl_30c.npz) have d = 200 features,
s = 10 signals with magnitudes Uniform(1/2, 1) and random signs, and the linear response
y = X beta + sigma * eps with SNR 2. The settings _t3 (Student t noise with 3 degrees of freedom) and
_d1000 (d = 1000 and s = 20, not for genotypes) change the noise and the dimension, and
simulations/figureS6.py uses the population graded with s = 20 signals of strengths 1/2, 1, ..., 10 at
n = 250.
"""

from functools import lru_cache
import os

import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

#--------------------------------
# Main data generator
#--------------------------------
class Population:

	# fixed population (graded magnitudes: sigma given)
	def __init__(self, features, d, s, snr, noise, magnitudes, seed, sigma=None, n_effect=None):
		self.noise, self.seed = noise, seed
		# Toeplitz correlation rho, or genotypes of a data file
		self.genotypes = isinstance(features, str)
		if self.genotypes:
			# d loci chosen once at random, in genome order
			G, mean, sd = genotype_pool(features)
			self.loci = np.sort(np.random.default_rng([seed, d]).choice(G.shape[1], size=d, replace=False))
			self.pool, self.pool_mean, self.pool_sd = G[:, self.loci], mean[self.loci], sd[self.loci]
		else:
			self.rho = features
		self.d = d
		rng = np.random.default_rng(seed)
		self.support, self.beta = generate_signal(d, s, magnitudes, rng)
		if magnitudes == 'graded':
			self.sigma = sigma
			self.beta *= self.sigma / np.sqrt(n_effect)
		else:
			self.sigma = float(np.sqrt(self.signal_variance() / snr))
		self.is_signal = np.zeros(d, bool)
		self.is_signal[self.support] = True

	# covariance of the features in index (default: all)
	def covariance(self, index=None):
		index = np.arange(self.d) if index is None else index
		if self.genotypes:
			return np.corrcoef(self.pool[:, index], rowvar=False)
		return self.rho ** np.abs(index[:, None] - index[None, :])

	# variance of the signal X beta
	def signal_variance(self):
		if self.genotypes:
			w = self.beta / self.pool_sd
			eta = np.concatenate([self.pool[i:i + 10000] @ w for i in range(0, self.pool.shape[0], 10000)])
			return float(np.var(eta))
		b = self.beta[self.support]
		return float(b @ self.covariance(self.support) @ b)

	def draw(self, n, k):
		rng = np.random.default_rng([self.seed, n, k])
		if self.genotypes:
			X = (self.pool[rng.choice(self.pool.shape[0], size=n, replace=False)] - self.pool_mean) / self.pool_sd
		else:
			X = generate_features(n, self.d, self.rho, rng)
		# signal
		eta = X @ self.beta
		# add noise
		if self.noise == 't3':
			y = eta + self.sigma * rng.standard_t(3, size=n) / np.sqrt(3)
		else:
			y = eta + self.sigma * rng.standard_normal(n)
		return X, y

# feature designs and settings
features = {'independent':0.0, 'toeplitz_0.5':0.5, 'toeplitz_0.8':0.8, 'genotypes':'bbqtl_30c'}
settings = {'':{}, '_t3':{'noise':'t3'}, '_d1000':{'d':1000, 's':20}}

scenarios = {}
for name, design in features.items():
	for suffix, change in settings.items():
		# no _d1000 setting for genotypes
		if name == 'genotypes' and suffix == '_d1000':
			continue
		scenarios[name + suffix] = dict({'features':design, 'd':200, 's':10, 'snr':2.0,
			'noise':'gaussian', 'magnitudes':'uniform', 'seed':1}, **change)
# graded signals of simulations/figureS6.py
scenarios['graded'] = dict(scenarios['independent'], s=20, magnitudes='graded', sigma=1.0, n_effect=250)

# population and its covariance, each computed once per process
@lru_cache(maxsize=None)
def get_population(name):
	return Population(**scenarios[name])

@lru_cache(maxsize=None)
def get_covariance(name):
	return get_population(name).covariance()

#--------------------------------
# Helpers
#--------------------------------
# s signals with random locations, signs and magnitudes
def generate_signal(d, s, magnitudes, rng):
	support = np.sort(rng.choice(d, size=s, replace=False))
	beta = np.zeros(d)
	size = rng.uniform(1/2, 1, size=s) if magnitudes == 'uniform' else rng.permutation(np.arange(1, s + 1) / 2)
	beta[support] = size * rng.choice([-1, 1], size=s)
	return support, beta

# Gaussian features with Toeplitz covariance (stationary AR(1) columns)
def generate_features(n, p, rho, rng):
	Z = rng.standard_normal((n, p))
	X = np.empty_like(Z)
	X[:, 0] = Z[:, 0]
	c = np.sqrt(1 - rho ** 2)
	for j in range(1, p):
		X[:, j] = rho * X[:, j - 1] + c * Z[:, j]
	return X

# genotypes of every segregant, with the mean and sd of every locus
def genotype_pool(name):
	with np.load(os.path.join(repo_root, 'data', name + '.npz')) as data:
		G = np.unpackbits(data['X_packed'], axis=1, count=len(data['names']))
	mean = G.mean(0)
	return G, mean, np.sqrt(mean * (1 - mean))
