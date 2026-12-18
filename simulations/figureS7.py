# Code to reproduce Figure S7 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure (Section S6.4) shows the stability and the mean selected-set size over the number s_n of
signal features against n, for bagged Gaussian mean thresholding, the base selector of the construction
of Theorem 4.3, in a dense and a sparse setting. The simulation design consists of M = 500 datasets with
n = 100 * 4^k samples, k = 0, ..., 6, Z_i iid N_d(b, I_d), and a base selector that keeps feature f on a
subsample A iff sum_{i in A} Z_if >= 0. Bagging uses B simple random subsamples of size m and selects f
iff pihat_f >= tau = 0.6, with m = sqrt(n) or n/2 and B = sqrt(n) or 10. The dense setting has d = 1000
features and gap Delta = 0.1; the sparse setting has d_n = 500 * 2^k features, r_n = 4 of them with
mu_f = tau and the others with gap Delta_n = 0.2.

Runtime: About 2 CPU hours.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

from matplotlib import ticker

from bagging.plotting import handle, legend_column, log_axis, panel_grid, plot_curve, plot_level, save_figure, set_style, width
from simulations.figureS7_function import run_simulation

################################
save_results = True
################################

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS7')

simulation_name = 'figureS7'

# Set random seed
random_seed = 1

#--------------------------------
# Simulation parameters
#--------------------------------
"""
tau = bagging threshold
Delta_dense = gap Delta of the dense setting; d_dense = its number of features
Delta_sparse = gap Delta_n of the sparse setting
n_sizes = number of sample sizes; n_list = sample sizes
n_trials = number of independent datasets per n
settings = dense and sparse settings (groups of features with a common mu)
"""
tau = 0.6
Delta_dense, d_dense = 0.1, 1000
Delta_sparse = 0.2

n_sizes = 7
n_list = [100 * 4 ** k for k in range(n_sizes)]
n_trials = 500

# Number of worker processes
n_workers = 6

# Store simulation details
def make_config(n_workers=n_workers):
	if d_dense % 2:
		raise ValueError('d_dense must be even to split into two groups of equal size')
	d_sparse = [round(50 * n ** 0.5) for n in n_list]
	s_sparse = [round(25 * (n / 100) ** 0.25) for n in n_list]
	r_sparse = [4] * len(n_list)

	settings = {
		'dense':{
			'Delta_n':Delta_dense,
			'groups':{
				'below':{'mu':tau - Delta_dense, 'size':[d_dense // 2] * len(n_list)},
				'above':{'mu':tau + Delta_dense, 'size':[d_dense // 2] * len(n_list)},
			},
			'schemes':schemes,
			'dtype':'float64',
		},
		'sparse':{
			'Delta_n':Delta_sparse,
			'groups':{
				'below':{'mu':tau - Delta_sparse, 'size':[d - s - r for d, s, r in zip(d_sparse, s_sparse, r_sparse)]},
				'above':{'mu':tau + Delta_sparse, 'size':s_sparse},
				'tie':{'mu':tau, 'size':r_sparse},
			},
			'schemes':schemes,
			'dtype':'float32',
		},
	}

	return {
		'simulation_name':simulation_name,
		'n_list':n_list,
		'n_trials':n_trials,
		'random_seed':random_seed,
		'tau':tau,
		'settings':settings,
		'feature_chunk':4096,
		'block_size':25,
		'n_workers':n_workers,
	}

#--------------------------------
# Method specifications
#--------------------------------
"""
schemes = resampling schemes of Algorithm 1, the same in both settings
	- 'm' is 'sqrt' (round(sqrt(n))) or 'half' (n // 2)
	- 'B' is 'sqrt' (n // m_n) or an integer
	- schemes with the same 'stream' share one subsample stream
"""
schemes = {
	'growing':{'stream':0, 'm':'sqrt', 'B':'sqrt'},
	'fixed_B':{'stream':0, 'm':'sqrt', 'B':10},
	'half':{'stream':1, 'm':'half', 'B':'sqrt'},
	'half_fixed_B':{'stream':1, 'm':'half', 'B':10},
}

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Gaussian mean thresholding (Figure S7)')
	parser.add_argument('--n_workers', type=int, default=n_workers, help='worker processes (0 or 1: run in this process)')
	parser.add_argument('--plot_only', action='store_true', help='redraw the figure from the saved results')
	args = parser.parse_args()

	simulation_config = make_config(args.n_workers)
	file_name = os.path.join(results_dir, simulation_name + '.pkl')

	if args.plot_only:
		with open(file_name, 'rb') as f:
			results = pickle.load(f)
	else:
		results = run_simulation(simulation_config)
		if save_results:
			with open(file_name, 'wb') as f:
				pickle.dump(results, f)
	simulation_config = results['simulation_config']

	# records of one setting and scheme along n
	def records(setting, scheme):
		return [results[f'{setting}_{scheme}_n{n}'] for n in simulation_config['n_list']]

	# mean selected-set size over s_n
	size_ratio = {(setting, scheme):[r['summary']['mean_size'][0] / r['params']['s_n'] for r in records(setting, scheme)]
		for setting, setup in simulation_config['settings'].items() for scheme in setup['schemes']}

	# print stability and mean set size over s_n of each scheme
	for setting, setup in simulation_config['settings'].items():
		for scheme in setup['schemes']:
			print(f'\n{setting}, {scheme}:')
			for r, ratio in zip(records(setting, scheme), size_ratio[setting, scheme]):
				params, summary = r['params'], r['summary']
				print(f"  n={params['n']:7d} m={params['m']:6d} B={params['B']:4d} Phi-hat={summary['phi'][0]:.4f} "
					f"({summary['phi_se'][0]:.4f}) |S|/s_n={ratio:.3f}")

	#--------------------------------
	# Plot results
	#--------------------------------
	set_style()

	# column titles with the parameters of each setting
	sparse = simulation_config['settings']['sparse']
	r_n = sparse['groups']['tie']['size'][0]
	if any(r != r_n for r in sparse['groups']['tie']['size']):
		raise ValueError('the column title needs the same r_n at every n')
	fig, ax = panel_grid(2, 2, col_titles=[rf"Dense ($\Delta={simulation_config['settings']['dense']['Delta_n']:g}$)",
		rf"Sparse ($\Delta_n={sparse['Delta_n']:g}$, $r_n={r_n}$)"], row_labels=['Stability', r'Set size / $s_n$'],
		xlabel=r'Sample size $n$', legend_column=0.1, figsize=(width, 9))
	fig.wspace = 0.15
	ax[0, 1].sharey(ax[0, 0])
	ax[0, 1].tick_params(labelleft=False)

	n = simulation_config['n_list']
	for j, (setting, setup) in enumerate(simulation_config['settings'].items()):
		for scheme in reversed(setup['schemes']):
			plot_curve(ax[0, j], n, [r['summary']['phi'][0] for r in records(setting, scheme)], scheme)
			plot_curve(ax[1, j], n, size_ratio[setting, scheme], scheme)
		plot_level(ax[1, j], 1, 'reference')
		log_axis(ax[1, j], n)

	# log y axis for the sparse set sizes
	ax[1, 1].set_yscale('log')
	ax[1, 1].yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
	ax[1, 1].yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
	ax[1, 1].yaxis.set_minor_locator(ticker.NullLocator())

	# legend labels (m, B) of the schemes
	symbols = {'sqrt':r'\sqrt{n}', 'half':'n/2'}
	legend_column(fig, [handle(name, label=f"$({symbols[s['m']]},{symbols.get(s['B'], s['B'])})$")
		for name, s in sparse['schemes'].items()])
	save_figure(fig, os.path.join(results_dir, simulation_name + '.png'))
