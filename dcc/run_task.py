# Run work units as Slurm array tasks
"""
Run the work units of one script as a task of a Slurm job array, or count (--list_tasks), check (--status) or prepare
(--prepare) them.
"""

import argparse
import importlib
import os
import sys
import time

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, repo_root)

# Module and kind of work units of each script
scripts = {
	'simulations/figureS2.py':('simulations.figureS2', 'comparison'),
	'simulations/figureS5.py':('simulations.figureS5', 'comparison'),
	'simulations/regression.py':('simulations.regression', 'regression'),
	'simulations/figureS6.py':('simulations.figureS6', 'graded'),
	'simulations/figureS7.py':('simulations.figureS7', 'gaussian'),
	'applications/bbqtl.py':('applications.bbqtl', 'application'),
	'applications/tcga.py':('applications.tcga', 'application'),
}

#--------------------------------
# Work units of each kind of script
#--------------------------------
"""
Each function returns:
	- units: the work units in a fixed order
	- done(unit): True when the unit has a complete checkpoint
	- describe(unit): one line describing the unit
	- prepare(): the --prepare step
	- run(units): compute the units without a complete checkpoint
"""

# work units of figureS2.py and figureS5.py
def comparison_units(module, args):
	config = module.make_config(args.n_workers)
	mf = importlib.import_module(module.__name__ + '_function')
	units = mf.simulation_units(config)

	def done(u):
		return os.path.exists(mf.unit_path(u[0], u[1], u[3]))

	def prepare():
		calls = mf.config_calls(config)
		for scenario, _ in config['designs']:
			start = time.time()
			mf.design_quantities(config, scenario, calls)
			print(f'{scenario}: design quantities ready ({time.time() - start:.0f} s)', flush=True)

	# stop when a file of --prepare is missing
	def run(mine):
		pending = [u for u in mine if not done(u)]
		needed = []
		for scenario in sorted({u[0] for u in pending}):
			calls = {u[1] for u in pending if u[0] == scenario}
			needed += [mf.design_path(scenario, name) for name in mf.design_names(calls)]
		missing = [path for path in needed if not os.path.exists(path)]
		if missing:
			sys.exit('files of --prepare are missing (run dcc/run_task.py with --prepare first):\n' + '\n'.join(missing))
		mf.run_units(config, mine)

	return units, done, mf.describe_unit, prepare, run

# work units of regression.py
def regression_units(module, args):
	from simulations import regression_function
	config = module.make_config(args.sensitivity, args.n_workers)
	units = regression_function.work_units(config)

	def describe(u):
		return f'{u[0]}_n{u[1]} {u[3]} k{u[2]:03d}'

	def prepare():
		os.makedirs(regression_function.checkpoint_dir, exist_ok=True)

	def run(mine):
		regression_function.run_units(mine, config)

	return units, regression_function.unit_complete, describe, prepare, run

# work units of figureS6.py
def graded_units(module, args):
	from simulations import figureS6_function
	config = module.make_config(args.n_workers)
	units = figureS6_function.work_units(config)

	def done(u):
		return os.path.exists(figureS6_function.unit_file(*u))

	def describe(u):
		return f'{u[0]} k{u[1]:03d}'

	def prepare():
		os.makedirs(os.path.join(figureS6_function.results_dir, 'checkpoints'), exist_ok=True)

	def run(mine):
		figureS6_function.run_units(config, mine)

	return units, done, describe, prepare, run

# work units of figureS7.py
def gaussian_units(module, args):
	from simulations import figureS7_function
	config = module.make_config(args.n_workers)
	checkpoint_dir = os.path.join(figureS7_function.results_dir, 'checkpoints')
	units = figureS7_function.work_units(config)
	M = config['n_trials']

	def done(u):
		return os.path.exists(u['checkpoint_file'])

	def describe(u):
		return f"{u['setting']} stream{u['stream']} n{u['n']}"

	def prepare():
		os.makedirs(checkpoint_dir, exist_ok=True)

	def run(mine):
		for u in mine:
			start = time.time()
			figureS7_function.run_unit(u['n'], u['m'], u['B_list'], u['thresholds'], u['seed_key'], M, u['dtype'], config,
				u['checkpoint_file'])
			print(f'{describe(u)}: {time.time() - start:.1f} s', flush=True)

	return units, done, describe, prepare, run

# work units of the applications
def application_units(module, args):
	from applications import application_function
	config = module.make_config(args.n_workers)
	units = application_function.make_tasks(config)

	def done(t):
		return os.path.exists(application_function.task_file(config, t))

	def describe(t):
		return ' '.join(map(str, t))

	def prepare():
		os.makedirs(os.path.join(repo_root, 'results', config['simulation_name'], 'checkpoints'), exist_ok=True)

	def run(mine):
		application_function.run_tasks(config, mine)

	return units, done, describe, prepare, run

kinds = {'comparison':comparison_units, 'regression':regression_units, 'graded':graded_units, 'gaussian':gaussian_units,
	'application':application_units}

#--------------------------------
# Command line
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Work units of one script as tasks of a Slurm job array')
	parser.add_argument('script', choices=list(scripts), help='computing script')
	parser.add_argument('--sensitivity', default='main', help='setting of simulations/regression.py')
	parser.add_argument('--n_workers', type=int, default=1, help='worker processes of a task (0 or 1: this process)')
	mode = parser.add_mutually_exclusive_group(required=True)
	mode.add_argument('--list_tasks', action='store_true', help='print the number of work units')
	mode.add_argument('--status', action='store_true', help='print the work units without a complete checkpoint')
	mode.add_argument('--prepare', action='store_true', help='prepare the files or folders of the tasks')
	mode.add_argument('--task_index', type=int, help='run the units j with j %% n_tasks == task_index')
	parser.add_argument('--n_tasks', type=int, help='number of tasks (with --task_index)')
	args = parser.parse_args()
	if (args.task_index is None) != (args.n_tasks is None):
		parser.error('--task_index and --n_tasks go together')
	if args.n_tasks is not None and not 0 <= args.task_index < args.n_tasks:
		parser.error('need 0 <= task_index < n_tasks')

	module_name, kind = scripts[args.script]
	units, done, describe, prepare, run = kinds[kind](importlib.import_module(module_name), args)

	if args.list_tasks:
		print(len(units))
	elif args.status:
		missing = [(j, u) for j, u in enumerate(units) if not done(u)]
		for j, u in missing:
			print(f'{j}\t{describe(u)}')
		print(f'{len(units) - len(missing)} of {len(units)} work units with a complete checkpoint')
	elif args.prepare:
		prepare()
	else:
		start = time.time()
		mine = [u for j, u in enumerate(units) if j % args.n_tasks == args.task_index]
		print(f'{args.script}, task {args.task_index} of {args.n_tasks}: {len(mine)} of {len(units)} work units', flush=True)
		run(mine)
		print(f'task finished in {(time.time() - start) / 60:.1f} min', flush=True)
