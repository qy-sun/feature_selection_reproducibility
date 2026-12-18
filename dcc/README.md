# **Running the simulations and applications on the Duke Compute Cluster (Slurm)**

This folder runs `figureS2.py`, `figureS5.py`, `regression.py`, `figureS6.py` and `figureS7.py` of `simulations/` and
`bbqtl.py` and `tcga.py` of `applications/` as Slurm job arrays. These scripts split their work into units with a
checkpoint each. `run_task.py` runs a slice of these units, and the normal run of the script afterwards builds the
results from the checkpoints. The number of tasks or workers does not change the results.

| File | Purpose |
|---|---|
| `run_task.py` | runs the units of one task of a script, or counts (`--list_tasks`), checks (`--status`) or prepares (`--prepare`) them |
| `submit.py` | submits, per script and setting, after the `--prepare` step, the Slurm job array and the final run, with dependencies |
| `array.sbatch`, `job.sbatch` | the batch scripts of an array task and of a single run |
| `env.sh` | activates the conda environment in every Slurm job (R of the same environment, one thread per process) |
| `environment.yml`, `r_packages.txt` | pinned Python, R and package versions (those of the local runs) |
| `setup.sh`, `install_r_packages.R`, `check_env.py` | one-time setup of the environment and the version check |

In the commands below, replace `<NetID>` by your NetID, and `/work/<NetID>` by `/hpc/group/<lab>/<NetID>` if you keep
the repository there. If your group needs a Slurm account, add `--account=<account>` to the `srun` and `submit.py`
commands.

## **1. Copy the repository**
Keep the repository (about 1 GB with `results/`) under `/hpc/group/<lab>/<NetID>` or `/work/<NetID>` (files not
modified for 75 days are purged), not in the small home directory. On the cluster:
```
mkdir -p /work/<NetID>
cd /work/<NetID>
git clone https://github.com/qy-sun/feature_selection_reproducibility.git reproducibility
cd reproducibility
```

## **2. One-time setup**
The setup needs conda in your shell; to use a conda module of the cluster instead, `export DCC_CONDA_MODULE=<module>`.
Put the environment (a few GB) under `/hpc/group`, not in the home directory, with
`export DCC_CONDA_ENV=/hpc/group/<lab>/<NetID>/conda_env`; without it, the environment is called `reproducibility`.
Export these variables before every step below.

The setup takes about 30 minutes on a compute node:
```
cd /work/<NetID>/reproducibility
srun --partition=common --cpus-per-task=2 --mem=8G --time=02:00:00 bash dcc/setup.sh
```
If the package downloads fail on the compute node, run `bash dcc/setup.sh` on the login node.

After the setup, and at the start of every later session:
```
cd /work/<NetID>/reproducibility
source dcc/env.sh
```

## **3. Submit everything**
`submit.py all` queues about 10,000 Slurm jobs at once. If your account allows fewer queued Slurm jobs (the DCC default
is 400 per user and account), submit one job per call instead with `--max_tasks` at least 2 below the limit, e.g.
`python dcc/submit.py figureS2 --max_tasks 390`, each after the previous one has finished. Otherwise, look at the
commands first, then submit:
```
python dcc/submit.py all --dry_run
python dcc/submit.py all
```
Per job, `submit.py` runs the `--prepare` step (a Slurm job for `figureS2` and `figureS5`, on the login node for the
others), submits an array of `K = min(units, --max_tasks)` tasks, and the final run, which starts after every task has
finished successfully. The settings `main`, `m` and `fixed_m` of `regression.py` add subsamples to the same checkpoint
files, so within one call `regression_m` starts after `regression_main` and `regression_fixed_m` after `regression_m`
(after `regression_main` if `regression_m` is not submitted); two of these settings submitted in separate calls must
not be queued or running at the same time. Within one call, the final run of `figureS5` starts after that of
`figureS2`, whose results it plots; submit `figureS5` in a separate call only after the final run of `figureS2` has
finished. Do not submit a job again while it is still queued or running.

Options: `--partition` (default `common`, or `DCC_PARTITION`), `--account <account>` (or `DCC_ACCOUNT`),
`--max_concurrent N` (at most N tasks of an array at once; default no limit, or `DCC_MAX_CONCURRENT`), `--max_tasks`
(default 1000; fewer tasks run more units each), `--conda_env` (default `reproducibility`, or `DCC_CONDA_ENV`),
`--dry_run`, `--only_missing`. If sbatch refuses a submission because of the limit on queued Slurm jobs, `submit.py`
stops: cancel the Slurm jobs it submitted and submit the jobs you asked for one per call as above.

Logs: `dcc/logs/<job>_<step>_<Slurm job id>[_<task>].out`, with step `prepare`, `tasks` or `final`.

## **4. Monitor**
```
squeue -u <NetID>
sacct -u <NetID> --starttime today --format=JobID,JobName%40,State,Elapsed,MaxRSS
python dcc/submit.py all --only_missing --dry_run
```
The last line counts, per job, the tasks that still hold units without a complete checkpoint.

## **5. Resubmit failed tasks**
A failed task cancels the Slurm jobs that wait for it (the final run and, among the jobs submitted in the same call,
for `figureS2` the final run of `figureS5` and for `regression_main` and `regression_m` the settings that come after
them). After fixing the cause (e.g. a longer time limit in `jobs` of `dcc/submit.py`), submit only the tasks that hold
missing units, followed by the final run:
```
python dcc/submit.py figureS2 figureS5 --only_missing
python dcc/submit.py regression_main regression_m regression_fixed_m --only_missing
```
Cancel Slurm jobs with `scancel <Slurm job id>`, `scancel --name=<job>_tasks` or `scancel -u <NetID>`. Do not run the
final run of a job while its tasks are still running.

## **6. Collect the results**
The full runs write `results/<script>/`. On the cluster:
```
cd /work/<NetID>/reproducibility
tar czf results_full.tgz results/figureS2 results/figureS5 results/regression results/figureS6 results/figureS7 results/bbqtl results/tcga
```
On your computer, from the repository root:
```
scp <NetID>@dcc-login.oit.duke.edu:/work/<NetID>/reproducibility/results_full.tgz .
tar xzf results_full.tgz
```
Do not add checkpoints computed on your computer to these folders: a script resumes from any checkpoint it finds, and
the selected features can differ between machines.

## **Resources**
One CPU per task. The running times are those of the full runs on the cluster; the time limits are about ten times the
slowest task or more.

| Job | Units | Tasks K | Units per task | Slowest unit | Task limits (time, memory) | Final run limits (time, memory) |
|---|---|---|---|---|---|---|
| `figureS2` | 2000 | 1000 | 2 | derandomized knockoffs, 50 copies: 2 min | 6 h, 4 GB | 12 h, 8 GB |
| `figureS5` | 13100 | 1000 | 13-14 | 25 deletions with derandomized knockoffs, 50 copies: 27 min | 48 h, 4 GB | 12 h, 8 GB |
| `regression_main` | 1200 | 1000 | 1-2 | random forest, B = 500: 15 min | 6 h, 2 GB | 6 h, 4 GB |
| `regression_m` | 1200 | 1000 | 1-2 | CV lasso, eight m, B = 100: 28 min | 6 h, 2 GB | 6 h, 4 GB |
| `regression_fixed_m` | 1500 | 1000 | 1-2 | random forest at n = 4000 (m = 2000 and m = 200, B = 100): 81 min | 24 h, 2 GB | 6 h, 4 GB |
| `regression_t3` | 1200 | 1000 | 1-2 | random forest, B = 100: 3 min | 6 h, 2 GB | 6 h, 4 GB |
| `regression_d1000` | 900 | 900 | 1 | random forest at d = 1000, B = 100: 34 min | 12 h, 2 GB | 6 h, 4 GB |
| `figureS6` | 1500 | 1000 | 1-2 | bagged random forest, B = 100: 3 min | 6 h, 4 GB | 6 h, 4 GB |
| `figureS7` | 28 | 28 | 1 | half-sampling at n = 409600 (m = 204800, B = 640), sparse setting, 500 datasets: 53 min | 24 h, 2 GB | 6 h, 8 GB |
| `bbqtl` | 1008 | 1000 | 1-2 | bagged CV lasso at n0 = 1000 (m = 500 and m = 200), B = 100: 52 min | 24 h, 4 GB | 6 h, 8 GB |
| `tcga` | 1275 | 1000 | 1-2 | bagged random forest at n0 = 2000 (m = 1000 and m = 200), B = 100: 40 min | 24 h, 3 GB | 6 h, 4 GB |

A task of `figureS5` takes 11 to 32 minutes (24 on average). The `--prepare` Slurm jobs of `figureS2` and `figureS5`
take a few minutes (limits 6 h, 2 GB). In total the full runs take about 1,700 CPU hours: about 390 for `figureS5`, 850
for the settings of `regression.py` and 450 for the two applications.
