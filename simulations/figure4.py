# Code to reproduce Figure 4 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure shows, for each of d = 6 features, the distribution over M = 1000 independent datasets of the estimated
conditional selection probability pihat_f of bagged marginal screening, at a smaller (n = 2,400) and a larger
(n = 120,000) sample size with the same subsample size m = 60 and B = 5000 subsamples. The features X_1, X_5, X_6 are
independent N(0, 1), X_3 and X_4 are correlated 0.5 and 0.25 with X_6, X_2 = X_3 + 0.4 U_2, and
Y = 2 X_4 + 4 X_5 + 7 X_6 + 10 epsilon, so f_1, f_2, f_3 are nulls and f_4, f_5, f_6 signals. The base selector is the
marginal t-test of each feature at level 0.05, f is selected iff pihat_f >= tau = 0.6, and the band is tau +- omega with
delta = 0.1 and eta = 0.05.

Runtime: About 20 seconds with figure4_cache.npz; about 1 minute with --simulate (2 numba threads).
"""

import argparse
from math import log, sqrt
import os
from pathlib import Path
import subprocess
import tempfile

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, t

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Set random seed
random_seed = 1

#--------------------------------
# Simulation parameters
#--------------------------------
# Smaller and larger sample size n
sample_sizes = (2_400, 120_000)

# Subsample size m, number of subsamples B and of datasets M
m = 60
B = 5_000
M = 1_000

# Coefficients of X_1, ..., X_6 and noise standard deviation
beta = np.array([0.0, 0.0, 0.0, 2.0, 4.0, 7.0])
sigma = 10.0

# simulate n rows (X_1, ..., X_6, Y)
def simulate_data(rng, n):
	u = rng.standard_normal((n, 7))
	data = np.empty((n, 7))
	data[:, 0] = u[:, 0]
	data[:, 2] = 0.5 * u[:, 5] + sqrt(1 - 0.5**2) * u[:, 2]
	data[:, 3] = 0.25 * u[:, 5] + sqrt(1 - 0.25**2) * u[:, 3]
	data[:, 4] = u[:, 4]
	data[:, 5] = u[:, 5]
	data[:, 1] = data[:, 2] + 0.4 * u[:, 1]
	data[:, 6] = data[:, :6] @ beta + sigma * u[:, 6]
	return data

#--------------------------------
# Method specifications
#--------------------------------
# Level of the marginal t-tests
level = 0.05

# Selection threshold tau
tau = 0.6

# Band parameters
delta, eta = 0.1, 0.05

# Number of parallel chunks of the B subsamples
n_chunks = 40

def selection_kernel():
	from numba import njit, prange

	# estimate conditional selection probabilities
	@njit(parallel=True)
	def selection_frequencies(data, n, m, critical, n_resamples, seeds):
		p = data.shape[1] - 1
		n_chunks = seeds.shape[0]
		per_chunk, extra = divmod(n_resamples, n_chunks)
		counts = np.zeros((n_chunks, p))
		for chunk in prange(n_chunks):
			np.random.seed(seeds[chunk])
			taken = np.zeros(n, np.uint8)
			rows = np.empty(m, np.int64)
			sx = np.zeros(p)
			sxx = np.zeros(p)
			sxy = np.zeros(p)
			for _ in range(per_chunk + (chunk < extra)):
				k = 0
				while k < m:
					r = np.random.randint(0, n)
					if taken[r] == 0:
						taken[r] = 1
						rows[k] = r
						k += 1
				sy = 0.0
				syy = 0.0
				sx[:] = 0.0
				sxx[:] = 0.0
				sxy[:] = 0.0
				for k in range(m):
					r = rows[k]
					taken[r] = 0
					y = data[r, p]
					sy += y
					syy += y * y
					for j in range(p):
						x = data[r, j]
						sx[j] += x
						sxx[j] += x * x
						sxy[j] += x * y
				cyy = syy - sy * sy / m
				for j in range(p):
					cxx = sxx[j] - sx[j] * sx[j] / m
					cxy = sxy[j] - sx[j] * sy / m
					corr = cxy / np.sqrt(cxx * cyy)
					if abs(corr) * np.sqrt(m - 2.0) / np.sqrt(1.0 - corr * corr) >= critical:
						counts[chunk, j] += 1.0
		return counts.sum(axis=0) / n_resamples

	return selection_frequencies

# half-width omega of the band tau +- omega
def half_width(m, n, B, delta, eta):
	return sqrt((m / n + 1 / B) / 2) * (sqrt(log(1 / delta)) + sqrt(log(2 / eta)))

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Reproduce Figure 4.')
	parser.add_argument('--simulate', action='store_true', help='recompute figure4_cache.npz (needs numba)')
	args = parser.parse_args()

	# cached estimates
	cache_file = Path(__file__).parent / 'figure4_cache.npz'

	if args.simulate:
		selection_frequencies = selection_kernel()
		critical = t.ppf(1 - level / 2, m - 2)
		estimates = np.empty((len(sample_sizes), M, len(beta)))
		# estimate pihat on dataset i at both sample sizes
		for i, dataset_seed in enumerate(np.random.SeedSequence(random_seed).spawn(M)):
			data_seed, subsample_seed = dataset_seed.spawn(2)
			# Generate data
			data = simulate_data(np.random.default_rng(data_seed), max(sample_sizes))
			seeds = subsample_seed.generate_state(len(sample_sizes) * n_chunks).astype(np.int64)
			for k, n in enumerate(sample_sizes):
				estimates[k, i] = selection_frequencies(data, n, m, critical, B, seeds[k * n_chunks:(k + 1) * n_chunks])
		np.savez_compressed(cache_file, estimates=estimates, sample_sizes=sample_sizes, m=m, B=B, beta=beta)

	# load results and the settings that produced them
	with np.load(cache_file) as saved:
		estimates, sample_sizes, m, B, beta = (saved[name] for name in ('estimates', 'sample_sizes', 'm', 'B', 'beta'))
	means = estimates.mean(axis=1)

	widths = np.array([half_width(m, n, B, delta, eta) for n in sample_sizes])
	print('Selected counts', (estimates >= tau).sum(axis=1))
	print('Below band', (estimates < tau - widths[:, None, None]).sum(axis=1))
	print('Above band', (estimates > tau + widths[:, None, None]).sum(axis=1))

	#--------------------------------
	# Plot results
	#--------------------------------
	# plot specifications
	ink = '#171717'
	band = '#efefef'
	band_edge = '#b9b9b9'
	selected = '#777777'

	# kernel density of the M values of pihat_f
	def density_curve(values, tau):
		spread = values.std()
		low, high = values.min() - 0.5 * spread, values.max() + 0.5 * spread
		grid = np.linspace(low, min(1, high), 500)
		if grid[0] < tau < grid[-1]:
			grid = np.sort(np.append(grid, tau))
		density = gaussian_kde(values, bw_method=0.5)(grid)
		return grid, 0.65 * density / density.max()

	plt.rcParams.update({
		'font.family': 'serif',
		'axes.spines.top': False,
		'axes.spines.right': False,
		'axes.spines.left': False,
		'axes.linewidth': 0.49,
		'text.color': ink,
		'xtick.color': ink,
		'pgf.texsystem': 'pdflatex',
	})
	fig = plt.figure(figsize=(6.24, 3.33))
	panels = [
		fig.add_axes([0.146, 0.165, 0.381, 0.754]),
		fig.add_axes([0.590, 0.165, 0.381, 0.754]),
	]
	rows = np.arange(len(beta) - 1, -1, -1)
	row_centers = rows + 0.20
	axis_xlim = (-0.008, 1.008)
	axis_ylim = (-0.19, len(rows) - 0.19)

	# the panel titles need increasing sample sizes
	if np.any(np.diff(sample_sizes) <= 0):
		raise ValueError('sample_sizes must be increasing')
	for ax, width, votes, panel_means, title in zip(panels, widths, estimates, means,
		('Smaller sample size', 'Larger sample size'), strict=True):
		low, high = tau - width, tau + width
		ax.set(xlim=axis_xlim, ylim=axis_ylim)
		ax.axvspan(low, high, facecolor=band, zorder=-4)
		for edge in (low, high):
			ax.axvline(edge, color=band_edge, linewidth=0.42, zorder=-3)

		for row, mean, values in zip(rows, panel_means, votes.T):
			x, density = density_curve(values, tau)
			ax.hlines(row, 0, 1, color='#c9c9c9', linewidth=0.33, zorder=-2)
			ax.fill_between(x, row, row + density, color='white', linewidth=0, zorder=1)
			ax.fill_between(x, row, row + density, where=x >= tau, color=selected, linewidth=0, zorder=2)
			ax.plot(x, row + density, color=ink, linewidth=0.78, zorder=3)
			ax.vlines(mean, row - 0.052, row + 0.052, color=ink, linewidth=0.57, zorder=5)

		ax.axvline(tau, color=ink, linewidth=0.58, linestyle=(0, (4, 3)), zorder=4)
		ax.set_title(title, fontsize=9.35, pad=5.6)
		ax.set_xticks([0, tau, 1], ['0', r'$\tau$', '1'], fontsize=9.3)
		ax.spines['bottom'].set_bounds(0, 1)
		ax.set_yticks([])
		ax.tick_params(length=2.1, width=0.46, pad=2.0)

	ys = fig.transFigure.inverted().transform(
		panels[0].transData.transform(np.column_stack((np.zeros(len(rows)), row_centers))))[:, 1]
	for f, y in enumerate(ys, start=1):
		fig.text(0.130, y, rf'$f_{{{f}}}$', ha='right', va='center')

	# the brackets need the nulls and the signals in two blocks
	if np.count_nonzero(np.diff(beta != 0)) != 1:
		raise ValueError('beta must list the nulls and the signals in two blocks')
	for mask, label in ((beta == 0, 'Nulls'), (beta != 0, 'Signals')):
		group = ys[mask]
		fig.text(0.071, np.mean(group), label, ha='right', va='center', fontsize=8.0, color='#515151')
		x, cap = 0.081, 0.092
		top, bottom = group.max() + 0.021, group.min() - 0.021
		fig.add_artist(Line2D([cap, x, x, cap], [top, top, bottom, bottom], color='#a2a2a2', linewidth=0.50))

	center = (panels[0].get_position().x0 + panels[-1].get_position().x1) / 2
	fig.text(center, 0.090, r'Estimated conditional selection probability $\hat{\pi}_f$', ha='center', va='center',
		fontsize=9.25)
	# legend
	fig.legend(
		handles=[
			Patch(facecolor='white', edgecolor='#616161', linewidth=0.44, label='Omitted'),
			Patch(facecolor=selected, edgecolor='#616161', linewidth=0.44, label='Selected'),
			Patch(facecolor=band, edgecolor=band_edge, linewidth=0.44, label='Uncertainty band'),
		],
		loc='center', bbox_to_anchor=(center, 0.030), frameon=False, ncol=3,
		handlelength=1.0, handletextpad=0.42, columnspacing=1.40, fontsize=8.2,
	)

	# typeset with pdfLaTeX, then convert to PNG with pdftoppm
	tex = '\n'.join([
		r'\documentclass[border=0pt]{standalone}',
		r'\usepackage{tikz}',
		'',
		r'\begin{document}',
		r'  \input{figure4.pgf}',
		r'\end{document}',
	]) + '\n'
	out_png = Path(repo_root) / 'results' / 'figure4' / 'figure4.png'
	out_png.parent.mkdir(parents=True, exist_ok=True)
	with tempfile.TemporaryDirectory(prefix='figure4-') as folder:
		folder = Path(folder)
		fig.savefig(folder / 'figure4.pgf')
		(folder / 'figure4.tex').write_text(tex)
		run = subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
			'figure4.tex'], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
		if run.returncode:
			raise RuntimeError(run.stdout.decode(errors='replace'))
		subprocess.run(['pdftoppm', '-r', '600', '-singlefile', '-png', str(folder / 'figure4.pdf'), str(out_png.with_suffix(''))],
			check=True)
	plt.close(fig)
