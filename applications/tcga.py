# Analyze the TCGA tumor protein data
"""
The results are reported in Section S7.2 of the Supplement (Figure S8 and Tables S5 and S6).
Here, we provide code for selecting the proteins related to the leukocyte fraction in the tumors of
7,278 patients of 29 tumor types of The Cancer Genome Atlas, with the expression of 189 proteins as
features (data/prepare_data.py). Features and response are centered within tumor type. 20% of the
patients are held out, and several partitions of the others into disjoint datasets give at least
100 datasets of each size n0 in {250, 500, 1000, 2000}. On each dataset the lasso, the elastic
net and the random forest are fitted once and bagged with B = 100 subsamples of size m = n0/2 and
m = 200, and tau = 0.6. The proteins named by the bagged selectors with m = 200 at n0 = 2000 are
annotated with their genes and the Human Protein Atlas.

Runtime: About 250 CPU hours, half of them for the random forests.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

import numpy as np

from applications.application_function import best_mse, mean_pihat, record_key, run_application
from bagging.helpers import unpack_selected
from bagging.plotting import (caption, fontsize, handle, legend_column, log_axis, method_specs, panel_grid, plot_curve,
	save_figure, scatter, selector_specs, set_style, tex_bold, tex_int, tex_num, write_table)

################################
save_results = True
################################

# Set random seed
random_seed = 1

#--------------------------------
# Data
#--------------------------------
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
data_file = 'tcga_leukocyte.npz'
results_dir = os.path.join(repo_root, 'results', 'tcga')

# Fraction of the patients held out for prediction
holdout_fraction = 0.2

# Dataset sizes n0
n0_list = [250, 500, 1000, 2000]

# Number of datasets of each size (at least)
M = 100

#--------------------------------
# Method specifications
#--------------------------------
# Base selectors
methods_to_run = ['lasso_cv', 'enet_cv', 'rf']

# Standardize and center data in every (sub)sample (lasso and elastic net)
standardize = True

# Number of subsamples and fixed subsample size
B = 100
fixed_m = 200

# Threshold tau of the bagged selector
tau = 0.6

# Number of worker processes
n_workers = 6

# Store simulation details
def make_config(n_workers=n_workers):
	return {
		'simulation_name':'tcga',
		'data_file':data_file,
		'holdout_fraction':holdout_fraction,
		'methods_to_run':methods_to_run,
		'n0_list':n0_list,
		'M':M,
		'datasets_per_partition':None,
		'B':B,
		'fixed_m':fixed_m,
		'tau':tau,
		'standardize':standardize,
		'random_seed':random_seed,
		'n_workers':n_workers,
	}

#--------------------------------
# Run analysis
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='TCGA tumor protein application (Supplement)')
	parser.add_argument('--n_workers', type=int, default=n_workers, help='worker processes (0 or 1: run in this process)')
	parser.add_argument('--plot_only', action='store_true', help='redraw the figure and the tables from the saved results')
	args = parser.parse_args()

	simulation_config = make_config(args.n_workers)
	simulation_name = simulation_config['simulation_name']

	file_name = os.path.join(results_dir, simulation_name + '.pkl')
	if args.plot_only:
		with open(file_name, 'rb') as f:
			results = pickle.load(f)
		simulation_config = results['simulation_config']
	else:
		results = run_application(simulation_config)
		if save_results:
			with open(file_name, 'wb') as f:
				pickle.dump(results, f)

	#--------------------------------
	# Plot results
	#--------------------------------
	set_style()
	methods_to_run = simulation_config['methods_to_run']
	sizes = simulation_config['n0_list']
	n0 = max(sizes)
	tau = simulation_config['tau']
	fixed_m = simulation_config['fixed_m']
	reference = method_specs['reference']

	# subsample size of the half-sampled or fixed-m bagged selector
	def m_of(which, n):
		return n // 2 if which == 'half' else fixed_m

	# record of a selection rule at dataset size n
	def record(method, n, version, which=None):
		return results[record_key(method, n, version, None if version == 'base' else m_of(which, n))]

	# curves of the stability panels
	curves = [('base', None, 'base', method_specs['base']['name']),
		('bagged', 'half', 'bagged_half', method_specs['bagged_half']['name']),
		('bagged', 'fixed', 'bagged', rf'Bagged, $m={fixed_m}$')]

	# mean pihat_f and selection frequencies of each selector at n0
	which_scatter = 'fixed'
	pihat = np.array([mean_pihat(record(method, n0, 'bagged', which_scatter)) for method in methods_to_run])
	frequency = {version:np.array([unpack_selected(record(method, n0, version, which_scatter))[:, 0].mean(0)
		for method in methods_to_run]) for version in ('base', 'bagged')}

	# plot stability and selection frequencies (Figure S8)
	fig, ax = panel_grid(2, len(methods_to_run), col_titles=[selector_specs[s]['name'] for s in methods_to_run],
		row_labels=['Stability', 'Frequency'], xlabel=r'Mean $\hat\pi_f$', sharex=False, sharey='row', legend_column=True)
	ax[0, len(methods_to_run) // 2].set_xlabel('Sample size $n$', fontsize=fontsize)
	for j in range(1, len(methods_to_run)):
		ax[1, j].sharex(ax[1, 0])
	for j, method in enumerate(methods_to_run):
		for version, which, style, _ in curves:
			plot_curve(ax[0, j], sizes, [record(method, size, version, which)['summary']['phi'][0] for size in sizes], style)
		log_axis(ax[0, j], sizes)

		# base selector first, then bagged, then the tau line
		for version in ('base', 'bagged'):
			ax[1, j].scatter(pihat[j], frequency[version][j], color=method_specs[version]['color'], **scatter)
		ax[1, j].axvline(tau, color=reference['color'], linestyle=reference['linestyle'], lw=reference['lw'])
	legend_column(fig, [handle(style, label=label) for _, _, style, label in curves])
	save_figure(fig, os.path.join(results_dir, 'figureS8.png'))

	# table: every selection rule on the datasets of size n0
	lines = [r'\begin{tabular}{llcc}', r'\toprule', r'Selector & Rule & Size & MSE \\', r'\midrule']
	for i, method in enumerate(methods_to_run):
		for r_index, (version, which, _, label) in enumerate(curves):
			r = record(method, n0, version, which)
			cells = [selector_specs[method]['name'] if r_index == 0 else '', label, tex_num(r['summary']['mean_size'][0], 1),
				tex_num(best_mse(r['mse']))]
			lines.append(' & '.join(cells) + r' \\')
		if i < len(methods_to_run) - 1:
			lines.append(r'\midrule')
	lines += [r'\bottomrule', r'\end{tabular}']
	mse_all = best_mse(record(methods_to_run[0], n0, 'base')['mse_all'])
	plan = record(methods_to_run[0], n0, 'base')['params']
	write_table(lines, caption('Selected proteins and prediction on the tumor protein data',
		f"As in \\cref{{tab:bbqtl_table}}, but on the {tex_int(simulation_config['N'] - simulation_config['N_pool'])} "
		f"held-out patients, over ${plan['partitions']}$ partitions into ${plan['datasets_per_partition']}$ disjoint datasets "
		f"of size $n={n0}$. Using all ${simulation_config['d']}$ "
		f"proteins gives MSE ${mse_all:.2f}$."),
		os.path.join(results_dir, simulation_name + '_table.tex'))

	# proteins named by each selector
	named = pihat >= tau

	# load protein annotations and compute correlations with the response
	with np.load(os.path.join(repo_root, 'data', simulation_config['data_file'])) as data:
		X_all, y_all, stratum = data['X'], data['y'], data['stratum']
		names, gene, validation = data['names'], data['gene'], data['validation']
		hpa_class, hpa_cell_types, immune = data['hpa_class'], data['hpa_cell_types'], data['immune']
	for s in np.unique(stratum):
		X_all[stratum == s] -= X_all[stratum == s].mean(0)
		y_all[stratum == s] -= y_all[stratum == s].mean()
	r = (X_all / np.linalg.norm(X_all, axis=0)).T @ (y_all / np.linalg.norm(y_all))

	# table of the proteins named by some selector
	order = sorted(np.flatnonzero(named.any(0)), key=lambda f:-pihat[:, f].max())
	marks = {'Valid':'', 'Caution':r'$^\dagger$', 'Under Evaluation':r'$^\ddagger$'}
	lines = [r'\begin{tabular}{ll' + 'c' * len(methods_to_run) + r'c>{\raggedright\arraybackslash}p{4.5cm}c}', r'\toprule',
		' & '.join(['Protein', 'Gene'] + [selector_specs[s]['name'] for s in methods_to_run] + ['$r$', 'Single cell type specificity', 'Immune'])
		+ r' \\', r'\midrule']
	for f in order:
		cells = [names[f].replace('_', r'\_') + marks[validation[f]], r'\textit{' + gene[f] + '}']
		for i in range(len(methods_to_run)):
			cell = tex_num(pihat[i, f])
			cells.append((tex_bold(cell) if named[i, f] else cell) + f" ({tex_num(frequency['bagged'][i, f])})")
		cells += [tex_num(r[f]), hpa_class[f] + (f' ({hpa_cell_types[f]})' if hpa_cell_types[f] else ''), 'Yes' if immune[f] else 'No']
		lines.append(' & '.join(cells) + r' \\')
	lines += [r'\bottomrule', r'\end{tabular}']
	# footnotes of the validation statuses in the table
	notes = ''.join(f' {mark}Antibody with validation status {status}.' for status, mark in marks.items()
		if mark and (validation[order] == status).any())
	write_table(lines, caption('Proteins named on the tumor protein data',
		f'Proteins named by at least one bagged selector with $m={m_of(which_scatter, n0)}$. The selector columns give the mean '
		f'$\\hat\\pi_f$ of each bagged selector with $m={m_of(which_scatter, n0)}$ over the datasets of size $n={n0}$, with its '
		'selection frequency in parentheses. Bold marks mean $\\hat\\pi_f$ values of at least $\\tau$. The Gene column gives the '
		'target gene of the antibody in the TCGA antibody table of the Genomic Data Commons, and $r$ is the correlation between the protein '
		f'and the leukocyte fraction over the {tex_int(len(y_all))} patients, both centered within tumor type. The single '
		'cell type specificity column gives the RNA single cell type specificity of the gene in normal tissues and the cell '
		'types it names in the Human Protein Atlas \\citep{karlsson2021}. Immune is Yes if the atlas names cell types for '
		'every gene of the antibody and all of them are white blood cells or microglia.' + notes),
		os.path.join(results_dir, simulation_name + '_named.tex'))

	# print the proteins named by each selector and by all of them
	for i, method in enumerate(methods_to_run):
		print(f"{selector_specs[method]['name']} names {named[i].sum()} proteins: " + ', '.join(names[named[i]]))
	print('named by every selector: ' + ', '.join(names[named.all(0)]))

	# print the stability of each selection rule against n0
	for method in methods_to_run:
		print(selector_specs[method]['name'] + ', stability at n0 = ' + ', '.join(map(str, sizes)) + ': ' + '; '.join(
			f"{label} " + ', '.join(f"{record(method, size, version, which)['summary']['phi'][0]:.2f}" for size in sizes)
			for version, which, _, label in curves))
