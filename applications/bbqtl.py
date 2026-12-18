# Analyze the yeast cross data
"""
The results are reported in Section 5.2 (Figures 6 and 7) and Section S7.1 of the Supplement
(Tables S3 and S4). Here, we provide code for selecting the loci related to fitness at 30 C in the
98,390 segregants of the yeast cross BY x RM of Nguyen Ba et al. (2022), genotyped at 571 loci
(data/prepare_data.py). 20% of the segregants are held out, and the others are cut into at most
100 disjoint datasets of each size n0 in {250, 500, 1000, 2000, 4000}. On each dataset the lasso,
the elastic net and the random forest are fitted once and bagged with B = 100 subsamples of size
m = n0/2 and m = 200, and tau = 0.6. The loci named by the bagged selectors with m = 200 at
n0 = 4000 are compared with the additive QTL that Nguyen Ba et al. mapped at 30 C.

Runtime: About 200 CPU hours, 70% of them for the CV lasso and elastic net.
"""

import os

# one BLAS / OpenMP thread per process
for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
	os.environ[variable] = '1'

import argparse
import pickle

import numpy as np

from applications.application_function import best_mse, load_data, mean_pihat, record_key, run_application
from bagging.helpers import unpack_selected
from bagging.plotting import (caption, fontsize, handle, legend, legend_column, legend_column_fontsize, log_axis,
	method_specs, panel_grid, plot_curve, row_title_fontsize, save_figure, scatter, selector_specs, set_style,
	tex_bold, tex_int, tex_num, write_table)

################################
save_results = True
################################

# Set random seed
random_seed = 1

#--------------------------------
# Data
#--------------------------------
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
data_file = 'bbqtl_30c.npz'
results_dir = os.path.join(repo_root, 'results', 'bbqtl')

# Fraction of the segregants held out for prediction
holdout_fraction = 0.2

# Dataset sizes n0
n0_list = [250, 500, 1000, 2000, 4000]

# One partition, with a cap on the number of datasets of each size
M = None
datasets_per_partition = 100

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
		'simulation_name':'bbqtl',
		'data_file':data_file,
		'holdout_fraction':holdout_fraction,
		'methods_to_run':methods_to_run,
		'n0_list':n0_list,
		'M':M,
		'datasets_per_partition':datasets_per_partition,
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

	parser = argparse.ArgumentParser(description='Yeast cross application (Section 5)')
	parser.add_argument('--n_workers', type=int, default=n_workers, help='worker processes (0 or 1: run in this process)')
	parser.add_argument('--plot_only', action='store_true', help='redraw the figures and the tables from the saved results')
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
	n_datasets = simulation_config['n_datasets']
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

	# plot stability and selection frequencies (Figure 6)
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
	save_figure(fig, os.path.join(results_dir, 'figure6.png'))

	# load loci, chromosomes and the published QTL at 30 C
	with np.load(os.path.join(repo_root, 'data', simulation_config['data_file'])) as data:
		chromosome, position, chromosome_end = data['chromosome'], data['position'], data['chromosome_end']
		qtl_chromosome, qtl_position = data['qtl_chromosome'], data['qtl_position']
		qtl_effect, qtl_genes = data['qtl_effect'], [genes.split(';') for genes in data['qtl_genes']]
	chromosomes = list(dict.fromkeys(chromosome))
	offset = np.r_[0, np.cumsum(chromosome_end)[:-1]]

	# position along the genome in Mb
	def genome_mb(c, p):
		return (offset[[chromosomes.index(name) for name in c]] + p) / 1e6

	# loci named by each selector
	named = pihat >= tau

	# interval (bp) of a run of loci on one chromosome
	def interval(first, last):
		c = chromosome[first]
		start = position[first - 1] if first > 0 and chromosome[first - 1] == c else 0
		end = position[last + 1] if last + 1 < len(chromosome) and chromosome[last + 1] == c else chromosome_end[chromosomes.index(c)]
		return c, start, end

	# QTL with the lead SNP in an interval, in rank order
	def matched_qtl(c, start, end):
		return np.flatnonzero((qtl_chromosome == c) & (qtl_position[:, 0] >= start) & (qtl_position[:, 0] <= end))

	# regions: runs of adjacent loci named by some selector
	union = np.flatnonzero(named.any(0))
	runs = np.split(union, np.flatnonzero((np.diff(union) > 1) | (chromosome[union[1:]] != chromosome[union[:-1]])) + 1)
	pool = load_data(simulation_config)
	regions = []
	for run in runs:
		c, start, end = interval(run[0], run[-1])
		rm = pool['X'][:, run[np.argmax(pihat[:, run].max(0))]] == 1
		regions.append({'loci':run, 'chromosome':c, 'start':start, 'end':end, 'qtl':matched_qtl(c, start, end),
			'higher':'RM' if pool['y'][rm].mean() > pool['y'][~rm].mean() else 'BY'})

	# plot selection frequencies along the genome (Figure 7)
	x, x_lead = genome_mb(chromosome, position), genome_mb(qtl_chromosome, qtl_position[:, 0])
	fig, ax = panel_grid(len(methods_to_run), 1, xlabel='Chromosome', sharey=True)
	labels = [[] for _ in methods_to_run]
	# the base selector as a solid line behind the bagged one
	line_styles = {'base':{'linestyle':'-'}, 'bagged':{}}
	for i, method in enumerate(methods_to_run):
		ax[i, 0].set_ylabel(selector_specs[method]['name'], fontsize=row_title_fontsize, fontweight='bold')
		for k in range(1, len(chromosomes), 2):
			ax[i, 0].axvspan(offset[k] / 1e6, (offset[k] + chromosome_end[k]) / 1e6, color='whitesmoke', lw=0, zorder=0)
		for version in ('base', 'bagged'):
			theta = frequency[version][i]
			for c in chromosomes:
				plot_curve(ax[i, 0], x[chromosome == c], theta[chromosome == c], version, **line_styles[version])
		ax[i, 0].vlines(x_lead, 0, 0.03, transform=ax[i, 0].get_xaxis_transform(), color='black', lw=1)
		for region in regions:
			if region['qtl'].size and named[i, region['loci']].any() and len(qtl_genes[region['qtl'][0]]) == 1:
				labels[i].append(ax[i, 0].text(x_lead[region['qtl'][0]], 1.02, qtl_genes[region['qtl'][0]][0],
					transform=ax[i, 0].get_xaxis_transform(), fontsize=legend_column_fontsize, fontstyle='italic', rotation=90,
					ha='center', va='bottom'))
		ax[i, 0].set_xlim(0, (offset[-1] + chromosome_end[-1]) / 1e6)
		ax[i, 0].set_xticks((offset + chromosome_end / 2) / 1e6)
		ax[i, 0].set_xticklabels([c.replace('chr', '') for c in chromosomes])
		ax[i, 0].grid(axis='x')
	# legend
	low = np.all([frequency[version][-1] < 0.5 for version in ('base', 'bagged')], axis=0)
	edges = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
	starts, ends = edges[::2], edges[1::2] - 1
	k = np.argmax(x[ends] - x[starts])
	legend_box = legend(ax[-1, 0], [handle('bagged', label=rf'Bagged, $m={m_of(which_scatter, n0)}$')], loc='upper center')
	legend_box.set_bbox_to_anchor(((x[starts[k]] + x[ends[k]]) / 2, 1), transform=ax[-1, 0].get_xaxis_transform())

	# move overlapping gene names to the right of their ticks
	fig.tight_layout()
	for row in labels:
		for left, right in zip(row[:-1], row[1:]):
			if left.get_window_extent().x1 > right.get_window_extent().x0:
				right.set_ha('left')
	save_figure(fig, os.path.join(results_dir, 'figure7.png'))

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
	write_table(lines, caption('Selected loci and prediction on the yeast cross data',
		'Mean number of selected loci (Size) and held-out mean squared error (MSE) on the '
		f"{tex_int(simulation_config['N'] - simulation_config['N_pool'])} held-out segregants, over the "
		f"${n_datasets[n0]}$ datasets of size $n={n0}$. Using all ${simulation_config['d']}$ loci gives MSE "
		f"${mse_all:.2f}$."),
		os.path.join(results_dir, simulation_name + '_table.tex'))

	# table of the regions named by some selector
	lines = [r'\begin{tabular}{ll' + 'c' * len(methods_to_run) + 'll}', r'\toprule',
		' & '.join(['Chromosome', 'Interval (kb)'] + [selector_specs[s]['name'] for s in methods_to_run]
		+ ['QTL ranks', 'Genes overlapping credible interval']) + r' \\', r'\midrule']
	for region in regions:
		cells = [region['chromosome'].replace('chr', ''), f"${region['start'] / 1e3:.0f}$--${region['end'] / 1e3:.0f}$"]
		for i in range(len(methods_to_run)):
			cell = tex_num(pihat[i, region['loci']].max(), 3)
			cells.append(tex_bold(cell) if named[i, region['loci']].any() else cell)
		if region['qtl'].size:
			genes = qtl_genes[region['qtl'][0]]
			cells += [', '.join(f'${k + 1}$' for k in region['qtl']),
				r'\textit{' + genes[0] + '}' if len(genes) == 1 else f'${len(genes)}$ genes']
		else:
			cells += ['--', '--']
		lines.append(' & '.join(cells) + r' \\')
	lines += [r'\bottomrule', r'\end{tabular}']
	write_table(lines, caption('Regions named on the yeast cross data',
		f'Each row is a run of adjacent loci named by at least one bagged selector with $m={m_of(which_scatter, n0)}$, with the '
		'interval from the locus before the run to the locus after it. The selector columns give the largest mean '
		f'$\\hat\\pi_f$ over the run of each bagged selector with $m={m_of(which_scatter, n0)}$ on the datasets of size $n={n0}$. '
		'Bold marks values of at least $\\tau$. QTL ranks are the ranks by absolute effect of the QTL of \\citet{nguyenba2022} with the '
		'lead SNP in the interval. The last column gives the gene overlapping the credible interval of the highest-ranked QTL when '
		'there is only one, and otherwise the gene count.'),
		os.path.join(results_dir, simulation_name + '_regions.tex'))

	# print the fraction of loci whose interval holds a QTL lead SNP
	has_qtl = np.array([len(matched_qtl(*interval(f, f))) > 0 for f in range(len(chromosome))])
	print('loci whose interval holds a QTL lead SNP: ' + ', '.join(f"named by {selector_specs[s]['name']} "
		f"{has_qtl[named[i]].mean():.2f}" for i, s in enumerate(methods_to_run)) + f', all loci {has_qtl.mean():.2f}')
	agree = [r['higher'] == ('RM' if qtl_effect[r['qtl'][0]] > 0 else 'BY') for r in regions if r['qtl'].size]
	print(f'regions: {len(regions)}, with a QTL {len(agree)}, higher allele as the first QTL {sum(agree)}')

	# print the stability of each selection rule against n0
	for method in methods_to_run:
		print(selector_specs[method]['name'] + ', stability at n0 = ' + ', '.join(map(str, sizes)) + ': ' + '; '.join(
			f"{label} " + ', '.join(f"{record(method, size, version, which)['summary']['phi'][0]:.2f}" for size in sizes)
			for version, which, _, label in curves))
