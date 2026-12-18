# Base selectors and their bagged versions
"""
Run the regression simulations, as described in Section 5.1. This is the base code used to produce
Table 2 and Figure 5 in the main text and Figures S3 and S4 and Tables S1 and S2 in Section S6 of the
Supplement. Each base selector (lasso and elastic net with 5-fold CV, and random forest) is fitted
once and bagged by Algorithm 1 with m = n/2, B = 100 and tau = 0.6 on M = 100 datasets with n = 250,
d = 200, s = 10 and SNR 2, with independent, Toeplitz (rho = 0.5 and 0.8) or yeast genotype features.
One setting (--sensitivity) runs at a time: main (Table 2 and Figure S3, B = 10 to 500), m (Figure S4,
m/n = 0.2 to 0.9), fixed_m (Figure 5, independent features, n = 250 to 4000, also m = 200), t3
(Table S1, t3 residuals) and d1000 (Table S2, Gaussian features, n = 500, d = 1000, s = 20).

Runtime: Running 100 trials takes about 120 CPU hours (main), 280 (m), 290 (fixed_m), 22 (t3) and 180 (d1000).
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

from bagging.plotting import (caption, four_column_wspace, handle, legend, log_axis, max_se, panel_grid, plot_curve,
	plot_level, save_figure, selector_specs, set_style, tex_bold, tex_num, write_table)
from simulations.generate_data import scenarios
from simulations.regression_function import metric, run_simulation, setting_key, subsample_size

################################
save_results = True
################################

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'regression')

#--------------------------------
# Simulation parameters
#--------------------------------
# Settings (--sensitivity)
"""
simulation_name = name of the results file
designs = list of (population, n)
methods_to_run = base selectors of bagging/base_selectors.py
n_trials = number of datasets M
"""
designs = [('independent', 250), ('toeplitz_0.5', 250), ('toeplitz_0.8', 250), ('genotypes', 250)]
selectors = ['lasso_cv', 'enet_cv', 'rf']
settings = {
	'main':{
		'simulation_name':'regression',
		'designs':designs,
		'methods_to_run':selectors,
		'n_trials':100,
	},
	'm':{
		'simulation_name':'regression_m',
		'designs':designs,
		'methods_to_run':selectors,
		'n_trials':100,
	},
	'fixed_m':{
		'simulation_name':'regression_fixed_m',
		'designs':[('independent', n) for n in [250, 500, 1000, 2000, 4000]],
		'methods_to_run':selectors,
		'n_trials':100,
	},
	't3':{
		'simulation_name':'regression_t3',
		'designs':[(scenario + '_t3', n) for scenario, n in designs],
		'methods_to_run':selectors,
		'n_trials':100,
	},
	'd1000':{
		'simulation_name':'regression_d1000',
		'designs':[(scenario + '_d1000', 500) for scenario, _ in designs if scenario + '_d1000' in scenarios],
		'methods_to_run':selectors,
		'n_trials':100,
	},
}

#--------------------------------
# Method specifications
#--------------------------------
# Threshold of every bagged selector
tau = 0.6

# Standardize and center data for the lasso and elastic net
standardize = True

# bagging args for each setting
"""
m_fracs = bagging with m = round(m_frac * n) for every m_frac
fixed_m = bagging also with this fixed subsample size m at every n
B_list = numbers of subsamples B for every m
B = B of the tables and of the figures with one B
"""
bagging_args = {
	'main':{'m_fracs':[0.5], 'B_list':[10, 20, 50, 100, 200, 500], 'B':100},
	'm':{'m_fracs':[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 'B_list':[100], 'B':100},
	'fixed_m':{'m_fracs':[0.5], 'fixed_m':200, 'B_list':[100], 'B':100},
	't3':{'m_fracs':[0.5], 'B_list':[100], 'B':100},
	'd1000':{'m_fracs':[0.5], 'B_list':[100], 'B':100},
}

# Number of worker processes
n_workers = 6

# Store simulation details
def make_config(setting, n_workers=n_workers):
	simulation_config = dict(settings[setting], **bagging_args[setting])
	if setting == 'fixed_m' and len({scenario for scenario, _ in simulation_config['designs']}) != 1:
		raise ValueError('Figure 5 needs one population in the fixed_m designs')
	if setting == 'd1000' and len({n for _, n in simulation_config['designs']}) != 1:
		raise ValueError('Table S2 needs one sample size in the d1000 designs')
	simulation_config.update({
		'setting':setting,
		'tau':tau,
		'standardize':standardize,
		'n_workers':n_workers,
	})
	return simulation_config

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Base selectors and their bagged versions')
	parser.add_argument('--sensitivity', default='main', choices=list(settings), help='setting to run (default main)')
	parser.add_argument('--n_workers', type=int, default=n_workers, help='worker processes (0 or 1: run in this process)')
	parser.add_argument('--plot_only', action='store_true', help='redraw the tables and figures of the setting from the saved results')
	args = parser.parse_args()
	setting = args.sensitivity

	simulation_config = make_config(setting, args.n_workers)
	file_name = os.path.join(results_dir, simulation_config['simulation_name'] + '.pkl')

	if args.plot_only:
		with open(file_name, 'rb') as f:
			results = pickle.load(f)
		simulation_config = results['simulation_config']
	else:
		results = run_simulation(simulation_config)
		if save_results:
			with open(file_name, 'wb') as f:
				pickle.dump(results, f)

	#--------------------------------
	# Plot results
	#--------------------------------
	set_style()
	designs, methods_to_run = simulation_config['designs'], simulation_config['methods_to_run']
	B = simulation_config['B']
	metrics, row_labels = ['phi', 'tpr', 'fdr'], ['Stability', 'TPR', 'FDR']

	# name of a feature design (column titles and table blocks)
	def table_label(scenario):
		features = scenarios[scenario]['features']
		if isinstance(features, str):
			return 'Yeast genotypes'
		return 'Independent' if features == 0 else f'Toeplitz ($\\rho={features:g}$)'

	# record of the selector bagged with m = n/2
	def bagged_half(scenario, n, selector):
		return results[setting_key(scenario, n, selector, subsample_size(n, 0.5), B)]

	# value of a metric for every record
	def metric_values(records, name):
		return [metric(record, name)[0] for record in records]

	# table of the base and bagged selectors for every design
	if setting in ('main', 't3', 'd1000'):
		lines = ['\\begin{tabular}{lcccc}', '\\toprule',
			' & \\multicolumn{2}{c}{Base} & \\multicolumn{2}{c}{Bagged} \\\\',
			'\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}',
			'Selector & Stability & FDR / TPR & Stability & FDR / TPR \\\\']
		ses = []
		for scenario, n in designs:
			lines += ['\\midrule', f'\\multicolumn{{5}}{{l}}{{\\textit{{{table_label(scenario)}}}}} \\\\']
			for selector in methods_to_run:
				pair = [results[setting_key(scenario, n, selector)], bagged_half(scenario, n, selector)]
				best = max(float(tex_num(metric(record, 'phi')[0]).strip('$')) for record in pair)
				cells = [selector_specs[selector]['name']]
				for record in pair:
					(phi, phi_se), (fdr, fdr_se), (tpr, tpr_se) = (metric(record, name) for name in ('phi', 'fdr', 'tpr'))
					estimate = tex_num(phi)
					cell = (tex_bold(estimate) if float(estimate.strip('$')) == best else estimate) + f' (${phi_se:.3f}$)'
					cells += [cell, tex_num(fdr) + ' / ' + tex_num(tpr)]
					ses += [fdr_se, tpr_se]
				lines.append(' & '.join(cells) + ' \\\\')
		lines += ['\\bottomrule', '\\end{tabular}']
		same = '; otherwise as in \\cref{tab:regression_table}.'
		se_text = f'Standard errors of the FDR and TPR are at most ${max_se(ses):.2f}$.'
		if setting == 'main':
			title, body = 'Base and bagged selectors', ('Stability and empirical FDR / TPR in each design for each base '
				'selector, fitted once on the full data (Base) and bagged with $m=n/2$ (Bagged). Standard errors of the stability '
				f'are in parentheses, and those of the FDR and TPR are at most ${max_se(ses):.2f}$. Bold marks the higher '
				'stability.')
		elif setting == 't3':
			title, body = 'Heavy-tailed residuals', ("Student's $t$ residuals with $3$ degrees of freedom, scaled to variance "
				f'$\\sigma^2$, in place of normal residuals{same} {se_text}')
		else:
			pop = scenarios[designs[0][0]]
			title, body = 'Higher dimension', (f'Sample size $n={designs[0][1]}$, $d={pop["d"]}$ features, and ${pop["s"]}$ signal '
				f'features in the three Gaussian designs{same} {se_text}')
		name = 'regression_table' if setting == 'main' else 'regression_' + setting
		write_table(lines, caption(title, body), os.path.join(results_dir, name + '.tex'))

	# plot the results against B and m/n for each design
	def parameter_sweep(x, bagged_record, xlabel, legend_loc):
		fig, ax = panel_grid(len(metrics), len(designs), col_titles=[table_label(s) for s, _ in designs],
			row_labels=row_labels, xlabel=xlabel, sharey='row')
		fig.wspace = four_column_wspace
		for j, (scenario, n) in enumerate(designs):
			for selector in methods_to_run:
				style = selector_specs[selector]['linestyle']
				base = results[setting_key(scenario, n, selector)]
				bagged = [bagged_record(scenario, n, selector, value) for value in x]
				for i, name in enumerate(metrics):
					plot_level(ax[i, j], metric(base, name)[0], 'base', linestyle=style)
					plot_curve(ax[i, j], x, metric_values(bagged, name), 'bagged', linestyle=style)
		legend(ax[1, -1], [handle('bagged'), handle('base', linestyle='-')], loc=legend_loc)
		return fig, ax

	if setting == 'm':
		fracs = simulation_config['m_fracs']
		fig, ax = parameter_sweep(fracs, lambda s, n, selector, frac: results[setting_key(s, n, selector,
			subsample_size(n, frac), B)], 'Fraction $m/n$', 'lower right')
		for j in range(len(designs)):
			ax[-1, j].set_xticks(fracs)
		save_figure(fig, os.path.join(results_dir, 'figureS4.png'))

	if setting == 'main':
		B_values = simulation_config['B_list']
		fig, ax = parameter_sweep(B_values, lambda s, n, selector, B_value: results[setting_key(s, n, selector,
			subsample_size(n, 0.5), B_value)], 'Resamples $B$', 'lower left')
		for j in range(len(designs)):
			log_axis(ax[-1, j], B_values)
		save_figure(fig, os.path.join(results_dir, 'figureS3.png'))

	# plot the results against n
	if setting == 'fixed_m':
		fixed_m = simulation_config['fixed_m']
		scenario = designs[0][0]
		ns = [n for _, n in designs]
		fig, ax = panel_grid(len(metrics), len(methods_to_run), col_titles=[selector_specs[s]['name'] for s in methods_to_run],
			row_labels=row_labels, xlabel='Sample size $n$', sharey='row')
		for j, selector in enumerate(methods_to_run):
			curves = {
				'bagged':[results[setting_key(scenario, n, selector, fixed_m, B)] for n in ns],
				'bagged_half':[bagged_half(scenario, n, selector) for n in ns],
				'base':[results[setting_key(scenario, n, selector)] for n in ns],
			}
			for method, records in curves.items():
				for i, name in enumerate(metrics):
					plot_curve(ax[i, j], ns, metric_values(records, name), method)
			log_axis(ax[-1, j], ns)
		legend(ax[1, 0], [handle('base'), handle('bagged_half'), handle('bagged', label=f'Bagged, $m={fixed_m}$')],
			loc='lower right')
		save_figure(fig, os.path.join(results_dir, 'figure5.png'))
