# Submit the jobs to Slurm
"""
Submit the simulations and applications to Slurm: for every script and setting, after the --prepare step, a job array
of its work units and the final run of the script. Within one call, settings that share checkpoint files run one after
another, and the final run of figureS5 waits for that of figureS2, whose results it plots.
"""

import argparse
import os
import subprocess
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

#--------------------------------
# Jobs and resources
#--------------------------------
"""
script   = computing script; options = its setting
prepare  = 'job' (a Slurm job) or 'login' (run on the login node)
after    = previous job sharing the checkpoint files
task     = (time, memory) of one array task; final = (time, memory) of the final run
"""
jobs = {
	'figureS2':{'script':'simulations/figureS2.py', 'options':[], 'prepare':'job', 'after':None,
		'task':('06:00:00', '4G'), 'final':('12:00:00', '8G')},
	'figureS5':{'script':'simulations/figureS5.py', 'options':[], 'prepare':'job', 'after':None,
		'task':('48:00:00', '4G'), 'final':('12:00:00', '8G')},
	'regression_main':{'script':'simulations/regression.py', 'options':['--sensitivity', 'main'], 'prepare':'login',
		'after':None, 'task':('06:00:00', '2G'), 'final':('06:00:00', '4G')},
	'regression_m':{'script':'simulations/regression.py', 'options':['--sensitivity', 'm'], 'prepare':'login',
		'after':'regression_main', 'task':('06:00:00', '2G'), 'final':('06:00:00', '4G')},
	'regression_fixed_m':{'script':'simulations/regression.py', 'options':['--sensitivity', 'fixed_m'], 'prepare':'login',
		'after':'regression_m', 'task':('24:00:00', '2G'), 'final':('06:00:00', '4G')},
	'regression_t3':{'script':'simulations/regression.py', 'options':['--sensitivity', 't3'], 'prepare':'login',
		'after':None, 'task':('06:00:00', '2G'), 'final':('06:00:00', '4G')},
	'regression_d1000':{'script':'simulations/regression.py', 'options':['--sensitivity', 'd1000'], 'prepare':'login',
		'after':None, 'task':('12:00:00', '2G'), 'final':('06:00:00', '4G')},
	'figureS6':{'script':'simulations/figureS6.py', 'options':[], 'prepare':'login', 'after':None,
		'task':('06:00:00', '4G'), 'final':('06:00:00', '4G')},
	'figureS7':{'script':'simulations/figureS7.py', 'options':[], 'prepare':'login', 'after':None,
		'task':('24:00:00', '2G'), 'final':('06:00:00', '8G')},
	'bbqtl':{'script':'applications/bbqtl.py', 'options':[], 'prepare':'login', 'after':None,
		'task':('24:00:00', '4G'), 'final':('06:00:00', '8G')},
	'tcga':{'script':'applications/tcga.py', 'options':[], 'prepare':'login', 'after':None,
		'task':('24:00:00', '3G'), 'final':('06:00:00', '4G')},
}

# Time and memory of the --prepare job of figureS2 and figureS5
prepare_resources = ('06:00:00', '2G')

# Jobs whose final run waits for that of another job (same call)
final_after = {'figureS5':'figureS2'}

#--------------------------------
# Work units (dcc/run_task.py on the login node)
#--------------------------------
# output lines of dcc/run_task.py
def runner(job, mode):
	spec = jobs[job]
	command = [sys.executable, os.path.join('dcc', 'run_task.py'), spec['script']] + spec['options'] + mode
	result = subprocess.run(command, cwd=repo_root, capture_output=True, text=True)
	if result.returncode != 0:
		sys.exit(f"{' '.join(command[1:])} failed:\n{result.stdout}{result.stderr}")
	return result.stdout.splitlines()

# sorted task indices in the --array syntax of sbatch
def compress(indices):
	parts, start = [], None
	for i, x in enumerate(indices):
		if start is None:
			start = x
		if i + 1 == len(indices) or indices[i + 1] != x + 1:
			parts.append(str(start) if start == x else f'{start}-{x}')
			start = None
	return ','.join(parts)

#--------------------------------
# Slurm submission
#--------------------------------
class Submitter:

	def __init__(self, args):
		self.args = args
		# Slurm job id of every (job, step)
		self.ids = {}

	def sbatch(self, job, step, resources, dependency, batch_file, batch_args, array=None):
		time_limit, memory = resources
		name = f'{job}_{step}'
		command = ['sbatch', '--parsable', f'--job-name={name}', f'--partition={self.args.partition}', f'--time={time_limit}',
			f'--mem={memory}', '--kill-on-invalid-dep=yes', f'--export=ALL,DCC_CONDA_ENV={self.args.conda_env}']
		if self.args.account:
			command.append(f'--account={self.args.account}')
		if array:
			command.append(f'--array={array}')
		if dependency:
			command.append(f'--dependency=afterok:{dependency}')
		command += [batch_file] + batch_args
		print('  ' + ' '.join(command))
		if self.args.dry_run:
			job_id = f'<{name}>'
		else:
			result = subprocess.run(command, cwd=repo_root, capture_output=True, text=True)
			if result.returncode != 0:
				sys.exit(f'sbatch failed:\n{result.stdout}{result.stderr}')
			job_id = result.stdout.strip().split(';')[0]
		self.ids[(job, step)] = job_id
		return job_id

	def submit(self, job):
		spec = jobs[job]
		options = spec['options']
		print(f"\n{job}: {spec['script']} {' '.join(options)}".rstrip())
		# nearest job of the chain submitted in this call
		after = spec['after']
		while after and (after, 'final') not in self.ids:
			after = jobs[after]['after']
		upstream = self.ids.get((after, 'final'))

		# work units and the tasks that run them
		units = next(int(line) for line in runner(job, ['--list_tasks']) if line.isdecimal())
		K = min(units, self.args.max_tasks)
		if self.args.only_missing:
			# tasks of the units without a complete checkpoint
			tasks = sorted({int(line.split('\t')[0]) % K for line in runner(job, ['--status']) if '\t' in line})
			print(f'  {units} work units, K = {K} tasks; tasks with missing units: {len(tasks)}')
		else:
			tasks = list(range(K))
			print(f'  {units} work units, K = {K} tasks')

		dependency = upstream
		if tasks:
			# prepare step
			if spec['prepare'] == 'job':
				dependency = self.sbatch(job, 'prepare', prepare_resources, upstream, 'dcc/job.sbatch',
					['dcc/run_task.py', spec['script']] + options + ['--prepare'])
			else:
				print('  ' + ' '.join(['python', 'dcc/run_task.py', spec['script']] + options + ['--prepare'])
					+ ('  (login node)' if not self.args.dry_run else '  (login node, not run)'))
				if not self.args.dry_run:
					runner(job, ['--prepare'])

			# job array
			array = compress(tasks) + (f'%{self.args.max_concurrent}' if self.args.max_concurrent else '')
			dependency = self.sbatch(job, 'tasks', spec['task'], dependency, 'dcc/array.sbatch', [str(K), spec['script']] + options,
				array=array)

		# final run
		plotted = final_after.get(job)
		if plotted and (plotted, 'final') not in self.ids:
			print(f'  ({plotted} is not submitted in this call: its final run must have finished)')
		final_dependency = ':'.join(x for x in [dependency, self.ids.get((plotted, 'final'))] if x)
		self.sbatch(job, 'final', spec['final'], final_dependency, 'dcc/job.sbatch', [spec['script']] + options)

#--------------------------------
# Command line
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Submit the job arrays of the simulations and applications to Slurm')
	parser.add_argument('jobs', nargs='+', help="'all' or some of " + ', '.join(jobs))
	parser.add_argument('--max_concurrent', type=int, default=os.environ.get('DCC_MAX_CONCURRENT'),
		help='tasks of one array running at once (default DCC_MAX_CONCURRENT, else no limit)')
	parser.add_argument('--max_tasks', type=int, default=1000, help='largest number of tasks of one array (default 1000)')
	parser.add_argument('--partition', default=os.environ.get('DCC_PARTITION', 'common'),
		help='Slurm partition (default common or DCC_PARTITION)')
	parser.add_argument('--account', default=os.environ.get('DCC_ACCOUNT'),
		help='Slurm account (default DCC_ACCOUNT, else none)')
	parser.add_argument('--conda_env', default=os.environ.get('DCC_CONDA_ENV', 'reproducibility'),
		help='conda environment of the jobs (default reproducibility or DCC_CONDA_ENV)')
	parser.add_argument('--only_missing', action='store_true',
		help='submit only the tasks that hold units without a complete checkpoint')
	parser.add_argument('--dry_run', action='store_true', help='print the sbatch commands without submitting')
	args = parser.parse_args()
	# the jobs get the conda environment from --conda_env only
	os.environ.pop('DCC_CONDA_ENV', None)
	selected = list(jobs) if args.jobs == ['all'] else args.jobs
	unknown = [job for job in selected if job not in jobs]
	if unknown:
		parser.error(f"unknown job(s) {', '.join(unknown)}; choose 'all' or some of " + ', '.join(jobs))
	# order of jobs: the upstream jobs of a chain first
	selected = [job for job in jobs if job in selected]

	# log folder
	if not args.dry_run:
		os.makedirs(os.path.join(repo_root, 'dcc', 'logs'), exist_ok=True)
	print(f"partition {args.partition}, account {args.account or '(default)'}, conda environment "
		f'{args.conda_env}, ' + (f'at most {args.max_concurrent} tasks of an array at once' if args.max_concurrent else
		'no limit on the tasks of an array running at once') + (', dry run' if args.dry_run else ''))
	submitter = Submitter(args)
	for job in selected:
		submitter.submit(job)
	if not args.dry_run:
		print('\nsubmitted')
