# Code to reproduce Figure 3 in "Reproducibility in feature selection: Fundamental limits and how bagging helps"
"""
This figure shows the bound delta_f of Theorem 3.4 on the selection uncertainty of feature f in the Gaussian sequence
model T_f ~ N(nu_f, 1), against the effect nu_f, for alpha = 0.05, beta = 0.20 and the reference effects
nu_star = 3, 4, 5, with gray lines at delta = 0.05, 0.10, 0.20. For Example 3.5 (Table 1: d = 1000 features with 950
zero effects and 50 effects nu_f = 1 + 5j/49, j = 0, ..., 49), the script also prints the near-tie intervals with
their number of effects and the maximum stability, certified with directed interval arithmetic.

Runtime: About 10 seconds.
"""

import os
from pathlib import Path
import subprocess
import tempfile

from simulations.figure3_function import certify_example, csv_text, curve_data, example_row, population_effects

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

#--------------------------------
# Simulation parameters
#--------------------------------
# Level alpha (null reference) and type II error beta (signal reference)
alpha = 0.05
beta = 0.20

# Reference effects nu_star and near-tie levels delta
references = (3, 4, 5)
delta_levels = (0.05, 0.10, 0.20)

# Population of Example 3.5 (zero effects and equally spaced signal effects)
n_null = 950
n_signal = 50
low, high = 1, 6

# Grid of effects nu_f in the figure
x_min, x_max = -0.5, 6.2
n_grid = 1001

#--------------------------------
# Method specifications
#--------------------------------
# Certified margin floor and decimals of the maximum stability
margin_floor = 0.005
decimals = 10

#--------------------------------
# Run simulation
#--------------------------------
if __name__ == '__main__':

	# Table 1 and the figure show delta with two decimals
	if any(abs(delta - round(delta, 2)) > 1e-12 for delta in delta_levels):
		raise ValueError('delta_levels must have at most two decimals')

	out_png = Path(repo_root) / 'results' / 'figure3' / 'figure3.png'
	out_png.parent.mkdir(parents=True, exist_ok=True)

	# near-tie intervals and maximum stability in floating point
	nu = population_effects(n_null, n_signal, low, high)
	rows = [example_row(nu, n_null, reference, alpha, beta, delta_levels) for reference in references]
	print('Near-tie intervals [nu_star - z_beta - z_delta, z_alpha + z_delta] with their number of effects, and the '
		'maximum stability')
	for row in rows:
		cells = [f'delta = {delta:.2f}: ' + (f'[{lo:.3f}, {hi:.3f}]' if lo <= hi else 'empty') + f' {count}'
			for delta, (lo, hi, count) in zip(delta_levels, row['intervals'])]
		print(f"  nu_star = {row['reference']}   " + '   '.join(cells) + f"   maximum stability {row['phi']:.4f}")

	# certify the endpoint margins and the maximum stability
	certificates = certify_example(references, [row['k'] for row in rows], alpha, beta, n_null, n_signal, low, high,
		margin_floor, decimals)
	for certificate in certificates:
		print(f"  nu_star = {certificate['reference']}   k = {certificate['cutoff']}   maximum stability "
			f"{certificate['certified_maximum_stability']}")
	print(f'Certified: every endpoint margin is above {margin_floor}, and the maximum stability to {decimals} '
		'decimals.')

	#--------------------------------
	# Plot results
	#--------------------------------
	data = csv_text(curve_data(references, alpha, beta, x_min, x_max, n_grid))

	# line style of each reference effect: solid, long-dashed, dotted
	styles = ['solid', 'dash pattern=on 4.5pt off 2.5pt', 'dash pattern=on 0pt off 2.3pt,line cap=round']

	# PGFPlots commands of the delta lines, curves and labels
	plots = []
	for level in delta_levels:
		plots += [r'      \addplot[gray!55,line width=0.35pt,densely dotted,forget plot]',
			f'        coordinates {{({x_min:g},{level:.2f}) ({x_max:g},{level:.2f})}};']
	for i, reference in enumerate(references):
		plots += [rf'      \addplot[black,line width=0.85pt,{styles[i]}]',
			rf'        table[x=effect,y=reference{reference:g},col sep=comma]{{figure3_data.csv}};',
			rf'      \addlegendentry{{$\nu_\star={reference:g}$}}']
	plots += [r'      \addplot[black,line width=0.85pt,solid,filter discard warning=false]',
		r'        table[x=effect,y=shared_tail,col sep=comma]{figure3_data.csv};']
	for level in delta_levels:
		plots += [r'      \node[anchor=south east,text=gray!70!black,font=\scriptsize]',
			rf'        at (axis cs:{x_max - 0.1:g},{level + 0.002:g}) {{$\delta={level:.2f}$}};']

	# PGFPlots axis in a standalone page
	tex = '\n'.join([
		r'\documentclass[11pt,border=0pt]{standalone}',
		r'\usepackage{pgfplots}',
		r'\usetikzlibrary{arrows.meta}',
		r'\pgfplotsset{compat=1.18}',
		'',
		r'\begin{document}',
		r'  \begin{tikzpicture}',
		r'    \begin{axis}[',
		r'      at={(30pt,29pt)},',
		r'      width=194pt,height=122pt,scale only axis,',
		rf'      xmin={x_min:g},xmax={x_max:g},ymin=0,ymax=0.535,',
		r'      axis lines=left,',
		r'      axis line style={line width=0.45pt},',
		r'      x axis line style={-{Straight Barb[length=2.5pt,width=3.5pt]}},',
		r'      y axis line style={-},',
		r'      xtick={0,1,2,3,4,5,6},ytick={0,0.1,0.2,0.3,0.4,0.5},',
		r'      tick align=outside,major tick length=2pt,',
		r'      tick style={line width=0.45pt,black},',
		r'      tick label style={font=\footnotesize},',
		r'      xticklabel style={yshift=-0.2pt},',
		r'      legend style={at={(0.97,0.99)},draw=none,',
		r'        font=\small,row sep=1pt,inner sep=0pt},',
		r'      legend image post style={xscale=1.25},',
		r'    ]',
		*plots,
		r'    \end{axis}',
		r'    \node[font=\footnotesize] at (127pt,5pt)',
		r'      {Effect $\nu_f$ (standard errors)};',
		r'    \node[rotate=90,font=\footnotesize] at (5pt,90pt)',
		r'      {Lower bound $\delta_f$};',
		r'    \pgfresetboundingbox',
		r'    \path (-4pt,-2pt) rectangle (227pt,153pt);',
		r'  \end{tikzpicture}',
		r'\end{document}',
	]) + '\n'

	# typeset with pdfLaTeX, then convert to PNG with pdftoppm
	with tempfile.TemporaryDirectory(prefix='figure3-') as folder:
		folder = Path(folder)
		(folder / 'figure3.tex').write_text(tex)
		(folder / 'figure3_data.csv').write_text(data)
		run = subprocess.run(['pdflatex', '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
			'figure3.tex'], cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
		if run.returncode:
			raise RuntimeError(run.stdout.decode(errors='replace'))
		subprocess.run(['pdftoppm', '-r', '600', '-singlefile', '-png', str(folder / 'figure3.pdf'), str(out_png.with_suffix(''))],
			check=True)
