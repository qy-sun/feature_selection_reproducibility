# Code to reproduce Figure 1 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure shows the selected sets of three feature selectors on M = 25 independent datasets drawn from one fixed
population, together with the stability estimate Phi-hat of each panel. The population has n = 200 samples, d = 300
Toeplitz(0.2) Gaussian features and a linear response y = Xb + epsilon, where b has 8 nonzero entries equal to +-1
and the noise variance gives a signal-to-noise ratio of 2. The selectors are lasso and elastic net (l1_ratio = 0.5)
tuned by 5-fold cross-validation, and a random forest that keeps the features with impurity importance at least 1/d.
Top row: the base selector fitted once on each dataset. Bottom row: the bagged selector (Algorithm 1) with B = 200
subsamples of size n/2 and tau = 0.6.

Runtime: About 10 seconds with figure1_cache.npz; about 20 minutes on 6 cores without it.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
from pathlib import Path
import subprocess
import tempfile
import warnings

from joblib import Parallel, delayed
from matplotlib.backends.backend_pgf import RendererPgf
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, LassoCV

from bagging.helpers import phi_hat

# ignore convergence warnings of coordinate descent
warnings.filterwarnings('ignore', category=ConvergenceWarning)

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Set random seed
random_seed = 7
rng = np.random.default_rng(random_seed)

#--------------------------------
# Simulation parameters
#--------------------------------
# data parameters
d = 300
s = 8
n = 200
rho = 0.2
snr = 2.0

# Number of independent datasets
M = 25

# bagging parameters
B = 200
tau = 0.6

# signal
true_features = np.sort(rng.choice(d, size=s, replace=False))
beta = np.zeros(d)
beta[true_features] = rng.choice([-1, 1], size=s)

# noise variance for the population SNR
Sigma_pop = rho ** np.abs(np.arange(d)[:, None] - np.arange(d))
sigma2 = float(beta @ Sigma_pop @ beta) / snr

# one dataset (X, y) from the fixed population
def draw_dataset(seed):
	np.random.seed(seed)
	# multivariate Gaussian features with Toeplitz covariance
	X = np.random.multivariate_normal(np.zeros(d), Sigma_pop, size=n)
	signal = X @ beta
	# add noise
	y = signal + np.random.normal(0.0, np.sqrt(sigma2), size=n)
	return X, y

#--------------------------------
# Method specifications
#--------------------------------
# lasso and elastic net parameters
cv_folds = 5
cv_n_alphas = 100
cv_max_iter = 5000

# Elastic net mixing parameter
l1_ratio = 0.5

# Tolerance defining a nonzero coefficient
coef_tol = 1e-10

# lasso tuned by cross-validation
def lasso_selection(X, y):
	fit = LassoCV(cv=cv_folds, n_alphas=cv_n_alphas, max_iter=cv_max_iter).fit(X, y)
	return (np.abs(fit.coef_) > coef_tol).astype(int)

# elastic net tuned by cross-validation
def enet_selection(X, y):
	fit = ElasticNetCV(l1_ratio=l1_ratio, cv=cv_folds, n_alphas=cv_n_alphas, max_iter=cv_max_iter).fit(X, y)
	return (np.abs(fit.coef_) > coef_tol).astype(int)

# random forest
def rf_selection(X, y):
	fit = RandomForestRegressor(random_state=0, n_jobs=1).fit(X, y)
	return (fit.feature_importances_ >= 1.0 / d).astype(int)

selectors = [
	('Lasso', lasso_selection, '#7E2F8E'),
	('Elastic net', enet_selection, '#2CA02C'),
	('Random forest', rf_selection, '#1F9FD8'),
]

# bagged selection over n_iter subsamples of size n/2
def bagged_selection(X, y, select, tau, n_iter, seed):
	n_loc = X.shape[0]
	half = n_loc // 2
	local_rng = np.random.default_rng(seed)
	# estimate selection probabilities
	pihat = np.zeros(d)
	for _ in range(n_iter):
		A = local_rng.choice(n_loc, size=half, replace=False)
		XA, yA = X[A], y[A]
		pihat += select(XA, yA)
	pihat /= n_iter
	return (pihat >= tau).astype(int)

# base and bagged selections of every selector on dataset k
def run_dataset(k):
	warnings.filterwarnings('ignore', category=ConvergenceWarning)
	X, y = draw_dataset(seed=1000 + k)
	out = {}
	for name, select, _ in selectors:
		out[name] = (select(X, y), bagged_selection(X, y, select, tau, B, seed=2000 + k))
	return out

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Reproduce Figure 1.')
	parser.add_argument('--n_workers', type=int, default=-1, help='number of worker processes (default: all cores)')
	args = parser.parse_args()

	# cached selections
	cache_file = Path(__file__).parent / 'figure1_cache.npz'

	base_sel = {name: np.zeros((M, d), dtype=np.int64) for name, _, _ in selectors}
	bag_sel = {name: np.zeros((M, d), dtype=np.int64) for name, _, _ in selectors}

	if cache_file.exists():
		cache = np.load(cache_file, allow_pickle=False)
		for i, (name, _, _) in enumerate(selectors):
			base_sel[name] = cache[f'base_{i}']
			bag_sel[name] = cache[f'bag_{i}']
	else:
		results = Parallel(n_jobs=args.n_workers, verbose=10)(delayed(run_dataset)(k) for k in range(M))
		for k, out in enumerate(results):
			for name, _, _ in selectors:
				base_sel[name][k], bag_sel[name][k] = out[name]
		np.savez(cache_file,
			**{f'base_{i}': base_sel[name] for i, (name, _, _) in enumerate(selectors)},
			**{f'bag_{i}': bag_sel[name] for i, (name, _, _) in enumerate(selectors)})

	#--------------------------------
	# Plot results
	#--------------------------------
	# signal features first, then nulls by selection frequency
	noise = np.array([j for j in range(d) if j not in set(true_features)])
	total_sel = sum(base_sel[name].sum(0) + bag_sel[name].sum(0) for name, _, _ in selectors)
	noise_sorted = noise[np.argsort(-total_sel[noise])]
	order = np.concatenate([true_features, noise_sorted])

	# number of columns shown and x tick spacing
	show = 100
	xtick_step = 20

	# plot specifications
	plt.rcParams.update({
		'font.size': 13,
		'axes.titlesize': 15,
		'axes.labelsize': 14,
		'xtick.labelsize': 13,
		'ytick.labelsize': 13,
		'font.family': 'serif',
		'font.serif': ['cmr10'],
		'mathtext.fontset': 'cm',
		'axes.unicode_minus': False,
		'axes.formatter.use_mathtext': True,
		'pgf.texsystem': 'pdflatex',
		'pgf.rcfonts': False,
		'pgf.preamble': r'\usepackage{amsmath,amssymb}',
	})

	def draw_panel(ax, Z, color, title):
		Z = Z[:, order[:show]]
		cmap = ListedColormap(['white', color])
		ax.imshow(Z, cmap=cmap, aspect='auto', interpolation='nearest', extent=[0, show, M, 0], vmin=0, vmax=1)
		# signal | null separator
		ax.axvline(s, color='black', lw=2.0)
		ax.set_xticks(np.arange(0, show + 1, xtick_step))
		ax.set_yticks(np.arange(0, M + 1, 5))
		ax.tick_params(which='minor', length=0)
		ax.set_title(title, pad=8)

	fig, axes = plt.subplots(2, len(selectors), figsize=(14, 8.2), sharex=True, sharey=True)

	for col, (name, _, color) in enumerate(selectors):
		phi_base = phi_hat(base_sel[name])
		phi_bag = phi_hat(bag_sel[name])
		draw_panel(axes[0, col], base_sel[name], color, rf'{name}' + '\n' + rf'$\widehat{{\Phi}} = {phi_base:.2f}$')
		draw_panel(axes[1, col], bag_sel[name], color, rf'$\widehat{{\Phi}} = {phi_bag:.2f}$')
		axes[1, col].set_xlabel('Feature')

	for row in range(2):
		axes[row, 0].set_ylabel('Dataset')

	axes[0, 0].text(-0.34, 0.5, 'Base selector', transform=axes[0, 0].transAxes,
		rotation=90, ha='center', va='center', fontsize=14, fontweight='bold')
	axes[1, 0].text(-0.34, 0.5, 'Bagged selector', transform=axes[1, 0].transAxes,
		rotation=90, ha='center', va='center', fontsize=14, fontweight='bold')

	axes[0, 0].text(s / 2, -1.4, 'signal', ha='center', va='bottom', fontsize=12, fontstyle='italic')
	axes[0, 0].annotate('', xy=(0, -0.8), xytext=(s, -0.8), arrowprops=dict(arrowstyle='<->', color='black', lw=1.0),
		annotation_clip=False)

	# crop to the titles without hats, then restore the hats
	titles = [ax.get_title() for ax in axes.flat]
	for ax, title in zip(axes.flat, titles):
		ax.set_title(title.replace(r'\widehat{\Phi}', r'\Phi'), pad=8)
	fig.tight_layout()
	renderer = RendererPgf(fig, None)
	with renderer._draw_disabled():
		fig.draw(renderer)
	original_bbox = fig.get_tightbbox(renderer).padded(plt.rcParams['savefig.pad_inches'])
	for ax, title in zip(axes.flat, titles):
		plain_lines = ax.title._get_layout(renderer)[1]
		ax.set_title(title, pad=8)
		if len(plain_lines) == 2:
			hat_lines = ax.title._get_layout(renderer)[1]
			plain_gap = plain_lines[0][3] - plain_lines[1][3]
			hat_gap = hat_lines[0][3] - hat_lines[1][3]
			ax.title.set_linespacing(ax.title._linespacing * plain_gap / hat_gap)

	# typeset with pdfLaTeX, then convert to PNG with pdftoppm
	out_png = Path(repo_root) / 'results' / 'figure1' / 'figure1.png'
	out_png.parent.mkdir(parents=True, exist_ok=True)
	with tempfile.TemporaryDirectory(prefix='figure1-') as folder:
		intermediate = Path(folder) / 'figure1.pdf'
		fig.savefig(intermediate, backend='pgf', bbox_inches=original_bbox)
		subprocess.run(['pdftoppm', '-r', '300', '-singlefile', '-png', str(intermediate), str(out_png.with_suffix(''))],
			check=True)
	plt.close(fig)
