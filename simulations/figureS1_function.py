# Functions for Figure S1
"""
This is the function file used by figureS1.py. It gives the boundary of the guarantee of
Theorem 4.2, the stability of the construction of Theorem 4.3 as n -> infinity with p = m/n
and B fixed, and the subsampling fractions above which that stability is below the level.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc, betaincinv, log_ndtr, ndtr, ndtri

from bagging.helpers import k_min

#--------------------------------
# Guarantee of Theorem 4.2
#--------------------------------
# boundary of the guarantee
def guarantee_scale(Delta, level, theta_bar):
	return 2 * Delta ** 2 / np.log(1 / ((1 - level) * theta_bar * (1 - theta_bar)))

#--------------------------------
# Construction of Theorem 4.3 as n -> infinity
#--------------------------------
# Phi of two equal groups of features
def two_group_phi(theta0, theta1):
	theta_bar = (theta0 + theta1) / 2
	return 1 - (theta0 * (1 - theta0) + theta1 * (1 - theta1)) / 2 / (theta_bar * (1 - theta_bar))

# integration grid and weights for the selection probabilities
def vote_grid(k, B, n_cells, tail, width=np.inf):
	lo, hi = ndtri(betaincinv(k, B - k + 1, np.array([tail, 1 - tail])))
	g = np.linspace(lo, hi, max(n_cells, int(np.ceil((hi - lo) / width))) + 1)
	log_density = (k - 1) * log_ndtr(g) + (B - k) * log_ndtr(-g) - g ** 2 / 2
	weights = np.exp(log_density - log_density.max())
	return g, weights / weights.sum()

# selection probabilities theta_f of the bagged selector at p and B
def selection_probability(mu, p, B, tau, grid, n_cells, tail):
	k = k_min(tau, B)
	if p == 0:
		return betainc(k, B - k + 1, mu)
	a, s = np.sqrt(1 - p), np.sqrt(p)
	g, weights = grid
	if s / a < 2 * (g[1] - g[0]):
		g, weights = vote_grid(k, B, n_cells, tail, width=s / (2 * a))
	return ndtr((ndtri(mu)[:, None] - a * g[None, :]) / s) @ weights

# Phi of the construction with gap Delta at p and B
def construction_phi(tau, Delta, p, B, grid, n_cells, tail):
	return two_group_phi(*selection_probability(np.array([tau - Delta, tau + Delta]), p, B, tau, grid, n_cells, tail))

#--------------------------------
# Region boundaries
#--------------------------------
# boundary of the construction
def construction_boundary(tau, Delta, level, B_max, n_cells, tail, p_min, p_max, xtol):
	p_B = np.zeros(B_max)
	for B in range(1, B_max + 1):
		grid = vote_grid(k_min(tau, B), B, n_cells, tail)
		if construction_phi(tau, Delta, 0, B, grid, n_cells, tail) >= level:
			gap = lambda log_p: construction_phi(tau, Delta, 10 ** log_p, B, grid, n_cells, tail) - level
			p_B[B - 1] = 10 ** brentq(gap, np.log10(p_min), np.log10(p_max), xtol=xtol)
	return p_B
