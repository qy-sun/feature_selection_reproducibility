# Check the environment
"""
Print the versions of Python, R and the packages pinned in dcc/environment.yml and dcc/r_packages.txt, load
the R packages glmnet, knockoff and stabs, build the matplotlib font cache, and exit with status 1 when a
version differs from its pin. dcc/setup.sh runs it after it builds the environment.
"""

import importlib.metadata
import os
import re
import sys

dcc_dir = os.path.dirname(__file__)

#--------------------------------
# Pins
#--------------------------------
# conda and pip pins of environment.yml
def conda_pins():
	conda, pip = {}, {}
	dependencies = False
	with open(os.path.join(dcc_dir, 'environment.yml'), encoding='utf-8') as f:
		for number, line in enumerate(f, 1):
			item = line.strip()
			# top-level key
			if re.match(r'[^\s#-]', line):
				dependencies = line.split(':')[0].strip() == 'dependencies'
			match = re.fullmatch(r'''-\s*(["']?)\s*([A-Za-z0-9_.\-]+)\s*(==?)\s*([^\s"']+)\s*\1(?:\s+#.*)?''', item)
			if match:
				_, package, op, version = match.groups()
				(pip if op == '==' else conda)[package] = version
			elif dependencies and re.search('[=<>]', item.split('#')[0]):
				raise ValueError(f'cannot read the pin in line {number} of environment.yml: {item}')
	return conda, pip

# R pins of r_packages.txt, read as dcc/install_r_packages.R reads them
def r_pins(r):
	pins = r['read.table'](os.path.join(dcc_dir, 'r_packages.txt'), colClasses='character')
	return dict(zip(*pins))

#--------------------------------
# Check
#--------------------------------
if __name__ == '__main__':

	conda, pip = conda_pins()
	problems = []

	def report(name, found, expected, where=''):
		ok = found == expected
		print(f"{'ok  ' if ok else 'FAIL'} {name:16s} {found or 'missing':22s} (pin {expected}){where}")
		if not ok:
			problems.append(name)

	report('python', sys.version.split()[0], conda['python'])
	for package, version in pip.items():
		try:
			found = importlib.metadata.version(package)
		except importlib.metadata.PackageNotFoundError:
			found = None
		report(package, found, version)

	# R and its packages through rpy2
	from rpy2 import robjects
	r = robjects.r
	print(f"R_HOME {os.environ.get('R_HOME')}")
	report('R', '.'.join([r('R.version$major')[0], r('R.version$minor')[0]]), conda['r-base'])
	for package, version in r_pins(r).items():
		found = r(f'tryCatch(as.character(packageVersion("{package}")), error = function(e) "")')[0]
		where = r(f'tryCatch(dirname(find.package("{package}")), error = function(e) "")')[0]
		pinned = r(f'as.character(package_version("{version}"))')[0]
		report('R ' + package, found, pinned, f'  {where}')
	r('suppressMessages({library(glmnet); library(knockoff); library(stabs)})')

	# build the matplotlib font cache
	importlib.import_module('matplotlib.pyplot')
	print('loaded: R packages glmnet, knockoff, stabs; matplotlib')

	if problems:
		sys.exit(f"{len(problems)} version(s) differ from the pins: {', '.join(problems)}")
	print('all versions match the pins')
