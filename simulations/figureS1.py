# Code to reproduce Figure S1 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure (Section S2.2.3) shows regions of the subsampling fraction p = m/n and the number of
resamples B for the gaps Delta = 0.1, 0.2, 0.3 at the threshold tau = 0.6. In the blue region,
Theorem 4.2 gives stability Phi >= 0.9 for every bagged selector under Assumption 2 whose gaps are
all at least Delta, at theta_bar = 1/2. In the red region, the construction of Theorem 4.3 has
Phi < 0.9 as n -> infinity at every number of resamples up to B.

Runtime: About 30 seconds.
"""

import os
import time

from matplotlib import ticker
import numpy as np

from bagging.plotting import legend_fontsize, log_axis, lw, method_specs, panel_grid, save_figure, set_style
from simulations.figureS1_function import construction_boundary, guarantee_scale

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'figureS1')

simulation_name = 'figureS1'

#--------------------------------
# Simulation parameters
#--------------------------------
# Bagging threshold and stability level
tau = 0.6
level = 0.9

# Expected proportion of selected features in the guarantee
theta_bar = 0.5

# Gaps Delta (columns)
Deltas = (0.1, 0.2, 0.3)

# Numbers of resamples and subsampling fractions on the axes
B_max = 10000
p_range = (1e-3, 1)

#--------------------------------
# Method specifications
#--------------------------------
# Grid size, tail probability, search bracket and tolerance of the boundaries
n_cells = 400
tail = 1e-15
p_min, p_max = 1e-6, 0.999
xtol = 1e-6

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	# compute the region boundaries for each Delta
	start = time.time()
	boundaries = {}
	for Delta in Deltas:
		boundaries[Delta] = {'scale':guarantee_scale(Delta, level, theta_bar),
			'p_B':construction_boundary(tau, Delta, level, B_max, n_cells, tail, p_min, p_max, xtol)}
		print(f'Delta = {Delta:g}: {time.time() - start:.1f} s', flush=True)

	# boundaries as B -> infinity and as p -> 0
	for Delta, b in boundaries.items():
		p_B = b['p_B']
		B_all = np.argmax(p_B > 0) if (p_B > 0).any() else p_B.size
		print(f"\nDelta = {Delta:g}\n  guarantee: p + 1/B <= {b['scale']:.5f}; p <= {b['scale']:.5f} as B -> inf, "
			f"B >= {int(np.ceil(1 / b['scale']))} as p -> 0")
		print(f"  construction, Phi < {level:g}: p > {np.max(p_B):.5f} at every B <= {p_B.size}; as p -> 0 at every "
			f"B <= {B_all}")

	#--------------------------------
	# Plot results
	#--------------------------------
	set_style()

	# plot specifications
	colors = {region:method_specs[region]['color'] for region in ('guarantee', 'construction')}
	alpha = 0.12
	label_panel = len(boundaries) // 2

	fig, ax = panel_grid(1, len(boundaries), col_titles=[rf'$\mathbf{{\Delta={Delta:g}}}$' for Delta in boundaries],
		row_labels=['Resamples $B$'], xlabel='Subsampling fraction $p$', sharey=True)
	# space between panels
	fig.wspace = 0.12

	# smallest p drawn (left of the x axis)
	p_left = p_range[0] / 10
	for j, (Delta, b) in enumerate(boundaries.items()):
		a = ax[0, j]

		# guarantee
		B = np.geomspace(1 / (b['scale'] - p_left), B_max, 2000)
		a.fill_betweenx(B, p_left, b['scale'] - 1 / B, color=colors['guarantee'], alpha=alpha, lw=0)
		a.plot(b['scale'] - 1 / B, B, color=colors['guarantee'], lw=lw)

		# construction
		edge = np.maximum(np.maximum.accumulate(b['p_B']), p_left)
		start = np.flatnonzero(np.r_[True, np.diff(edge) > 0])
		x = np.repeat(edge[start], 2)
		y = np.column_stack([start + 1, np.append(start[1:] + 1, edge.size + 1)]).ravel()
		a.fill_betweenx(y, x, p_range[1], color=colors['construction'], alpha=alpha, lw=0)
		a.plot(x, y, color=colors['construction'], lw=lw)

		log_axis(a, [1e-3, 1e-2, 1e-1, 1])
		a.set_yscale('log')
		a.set_yticks([1, 10, 100, 1000, 10000])
		a.set_yticklabels(['1', '10', '100', '1000', '10000'])
		a.yaxis.set_minor_locator(ticker.NullLocator())
		a.set_xlim(p_range)
		a.set_ylim(1, B_max)

	# region labels
	a = ax[0, label_panel]
	a.text(0.03, 0.95, 'Guarantee:\n' + rf'$\Phi^{{\mathrm{{bag}}}}\geq{level:g}$', transform=a.transAxes, va='top',
		color=colors['guarantee'], fontsize=legend_fontsize)
	a.text(0.97, 0.05, 'Construction:\n' + rf'$\Phi^{{\mathrm{{bag}}}}<{level:g}$', transform=a.transAxes, ha='right',
		va='bottom', multialignment='left', color=colors['construction'], fontsize=legend_fontsize)
	save_figure(fig, os.path.join(results_dir, simulation_name + '.png'))
