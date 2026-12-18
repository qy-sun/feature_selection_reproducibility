# Figure and table style
"""
Plot specifications and helper functions for every figure and result table of Section 5 and the
Supplement.
"""

from decimal import Decimal, ROUND_HALF_UP
import os

import matplotlib
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

#--------------------------------
# Plot specifications
#--------------------------------
width = 18
row_height = 4
single_row_height = 4.5
# legend row height and the spacing of four columns of panels
legend_row_height = 0.6
four_column_wspace = 0.12
# column titles and axis labels of figures with four columns
four_column_title_fontsize = 28
four_column_label_fontsize = 24
fontsize = 32
row_title_fontsize = 24
tick_fontsize = 12
legend_fontsize = 20
legend_column_fontsize = 16
lw = 3
legend_lw = 6
dpi = 300

# per-feature scatter points
scatter = {'s':150, 'alpha':0.6, 'linewidths':0}

#--------------------------------
# Method specifications
#--------------------------------
"""
plot specifications of every method, region and reference line
"""
method_specs = {
	# methods at a target FDR
	'bh':{'name':'BH', 'color':'darkgray', 'linestyle':'--', 'lw':lw},
	'ko':{'name':'Knockoffs', 'color':'orange', 'linestyle':'--', 'lw':lw},
	'derandom_knock':{'name':'Derand. KO', 'color':'deepskyblue', 'linestyle':'--', 'lw':lw},
	'mb':{'name':'MB', 'color':'darkorchid', 'linestyle':'-', 'lw':lw},
	'cpss':{'name':'CPSS', 'color':'limegreen', 'linestyle':'-', 'lw':lw},
	'ipss':{'name':'IPSS', 'color':'deeppink', 'linestyle':'-', 'lw':lw},
	# bagged versus base selectors
	'bagged':{'name':'Bagged', 'color':'red', 'linestyle':'-', 'lw':lw},
	'bagged_half':{'name':'Bagged, $m=n/2$', 'color':'orange', 'linestyle':'-', 'lw':lw},
	'base':{'name':'Base selector', 'color':'darkgray', 'linestyle':'--', 'lw':lw},
	# resampling schemes (m, B) of Gaussian mean thresholding
	'growing':{'color':'red', 'linestyle':'-', 'lw':lw},
	'fixed_B':{'color':'dodgerblue', 'linestyle':'-', 'lw':lw},
	'half':{'color':'orange', 'linestyle':'-', 'lw':lw},
	'half_fixed_B':{'color':'limegreen', 'linestyle':'-', 'lw':lw},
	# regions of the guarantee and the construction
	'guarantee':{'color':'dodgerblue'},
	'construction':{'color':'firebrick'},
	# reference lines
	'reference':{'color':'black', 'linestyle':'--', 'lw':lw},
}

# names and line styles of the base selectors
selector_specs = {
	'lasso_cv':{'name':'Lasso', 'linestyle':'-'},
	'enet_cv':{'name':'Elastic net', 'linestyle':'--'},
	'rf':{'name':'Random forest', 'linestyle':':'},
}

#--------------------------------
# Style
#--------------------------------
def set_style():
	matplotlib.rcdefaults()

#--------------------------------
# Figures
#--------------------------------
# grid of panels, with an optional legend column
def panel_grid(nrows, ncols, xlabel, col_titles=None, row_labels=None, sharex='col', sharey=False,
	legend_column=False, figsize=None):
	if figsize is None:
		figsize = (width, row_height * nrows if nrows > 1 else single_row_height)
	fig = plt.figure(figsize=figsize)
	ratios = [1] * ncols + ([0.2 if legend_column is True else legend_column] if legend_column else [])
	gs = GridSpec(nrows, len(ratios), width_ratios=ratios)
	ax = np.empty((nrows, ncols), dtype=object)
	for i in range(nrows):
		for j in range(ncols):
			share = {}
			if sharex == 'col' and i > 0:
				share['sharex'] = ax[0, j]
			if sharey == 'row' and j > 0:
				share['sharey'] = ax[i, 0]
			elif sharey is True and (i, j) != (0, 0):
				share['sharey'] = ax[0, 0]
			ax[i, j] = fig.add_subplot(gs[i, j], **share)
			ax[i, j].grid()
			ax[i, j].set_axisbelow(True)
			ax[i, j].tick_params(axis='both', labelsize=tick_fontsize)
			if sharex and i < nrows - 1:
				ax[i, j].tick_params(labelbottom=False)
			if sharey and j > 0:
				ax[i, j].tick_params(labelleft=False)
	if legend_column:
		fig.legend_axis = fig.add_subplot(gs[:, -1])
		fig.legend_axis.axis('off')
		fig.fit_legend = legend_column is True
	title_size = fontsize if ncols < 4 else four_column_title_fontsize
	label_size = fontsize if ncols < 4 else four_column_label_fontsize
	if col_titles is not None:
		for j, title in enumerate(col_titles):
			ax[0, j].set_title(title, fontsize=title_size, fontweight='bold')
	if row_labels is not None:
		for i, label in enumerate(row_labels):
			ax[i, 0].set_ylabel(label, fontsize=label_size, labelpad=10)
	# x-axis label below the middle column or below every column
	labels = [xlabel] * ncols if ncols % 2 == 0 else [xlabel if j == ncols // 2 else '' for j in range(ncols)]
	for j, label in enumerate(labels):
		ax[-1, j].set_xlabel(label, fontsize=label_size)
	fig.align_ylabels(ax[:, 0])
	return fig, ax

# log x axis with ticks at the given values
def log_axis(ax, values):
	ax.set_xscale('log')
	ax.set_xticks(values)
	ax.set_xticklabels([f'{v:g}' for v in values])
	ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())

# curve in a style of method_specs, with the points in increasing x
def plot_curve(ax, x, y, method, **kwargs):
	spec = method_specs[method]
	style = {'color':spec['color'], 'linestyle':spec['linestyle'], 'lw':spec['lw']}
	style.update(kwargs)
	order = np.argsort(x, kind='stable')
	ax.plot(np.asarray(x)[order], np.asarray(y)[order], **style)

# horizontal line in a style of method_specs
def plot_level(ax, value, method, **kwargs):
	spec = method_specs[method]
	style = {'color':spec['color'], 'linestyle':spec['linestyle'], 'lw':spec['lw']}
	style.update(kwargs)
	ax.axhline(value, **style)

def handle(method, label=None, **kwargs):
	spec = method_specs[method]
	style = {'color':spec['color'], 'linestyle':spec['linestyle'], 'label':label or spec['name']}
	style.update(kwargs)
	return Line2D([], [], **style)

# custom legend handles (thinner when some lines are dashed)
def legend_handles(handles):
	line_width = legend_lw if all(h.get_linestyle() == '-' for h in handles) else 3.5
	for h in handles:
		h.set_linewidth(line_width)
	return handles

# legend inside a panel
def legend(ax, handles, loc):
	return ax.legend(handles=legend_handles(handles), loc=loc, fontsize=legend_fontsize)

# Add legend to the extra subplot
def legend_column(fig, handles):
	fig.legend_axis.legend(handles=legend_handles(handles), loc='center', fontsize=legend_column_fontsize)

# legend in one row below the panels
def legend_row(fig, handles):
	fig.legend_row = fig.legend(handles=legend_handles(handles), loc='lower center', ncol=len(handles),
		fontsize=legend_fontsize)

# tight layout, leaving room for a legend row or column
def layout(fig):
	legend = getattr(fig, 'legend_row', None)
	if legend is None:
		fig.tight_layout()
	else:
		height = legend.get_window_extent().height / fig.bbox.height
		fig.tight_layout(rect=(0, height + 0.01, 1, 1))
	if hasattr(fig, 'legend_axis'):
		fig.subplots_adjust(wspace=0.2)
	if getattr(fig, 'wspace', None) is not None:
		fig.subplots_adjust(wspace=fig.wspace)

# widen the legend column until the legend clears the panels
def fit_legend_column(fig):
	legend = fig.legend_axis.get_legend()
	legend_width = legend.get_window_extent().width
	axis = fig.legend_axis.get_window_extent()
	gap = axis.x0 - max(a.get_window_extent().x1 for a in fig.axes if a is not fig.legend_axis) - 0.1 * fig.dpi
	gs = fig.legend_axis.get_subplotspec().get_gridspec()
	ratios = list(gs.get_width_ratios())
	ratios[-1] = max(0.2, ratios[-1] * (legend_width - 2 * gap) / axis.width)
	gs.set_width_ratios(ratios)

# save a figure as PNG
def save_figure(fig, file_name):
	layout(fig)
	if getattr(fig, 'fit_legend', False):
		# fit the legend column twice
		for _ in range(2):
			fit_legend_column(fig)
			layout(fig)
	os.makedirs(os.path.dirname(file_name), exist_ok=True)
	fig.savefig(file_name, dpi=dpi)
	plt.close(fig)

#--------------------------------
# Tables
#--------------------------------
# italic title, then the body of a caption
def caption(title, body):
	return '\\textit{' + title + '}. ' + body

# largest standard error, rounded up to two decimals
def max_se(values):
	return float(np.ceil(100 * np.max(values)) / 100)

# integer in math mode with a thousands separator
def tex_int(value):
	return f'${value:,}$'.replace(',', '{,}')

# number in math mode, rounded half up
def tex_num(x, digits=2):
	return f"${Decimal(f'{x:.10f}').quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)}$"

# bold the number of a cell
def tex_bold(cell):
	return '$\\mathbf{' + cell.strip('$') + '}$'

# save a table and its caption
def write_table(lines, caption_text, file):
	with open(file, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines) + '\n')
	with open(file[:-len('.tex')] + '_caption.txt', 'w', encoding='utf-8') as f:
		f.write(caption_text + '\n')
