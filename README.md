# **Code for "Reproducibility in feature selection: Fundamental limits and how bagging helps"**

This repository contains code for reproducing the simulations, real-data applications, figures and tables of the
paper "Reproducibility in feature selection: Fundamental limits and how bagging helps".

## **Description**
- The `bagging` folder contains
	- `main.py` implements bagged feature selection (Algorithm 1)
	- `base_selectors.py` contains the base selectors used with bagging (lasso and elastic net with cross-validation,
	  and random forest)
	- `helpers.py` contains the stability estimate with its jackknife standard error, the smallest vote count of a
	  threshold, the result records, and saving and loading the checkpoint files
	- `plotting.py` contains the figure and table style
- The `simulations` folder contains
	- `figure1.py` reproduces Figure 1 in the paper (`figure1_cache.npz` stores its selections; delete it after editing
	  the configuration of `figure1.py`)
	- `figure3.py` reproduces Figure 3 in the paper and prints Table 1 (Example 3.5), with an interval-arithmetic
	  certificate of the maximum stability
	- `figure4.py` reproduces Figure 4 in the paper (`figure4_cache.npz` stores its estimated conditional selection
	  probabilities; after editing the configuration of `figure4.py`, run it with `--simulate`)
	- `regression.py` runs the comparisons of each base selector with its bagged version, one setting (`--sensitivity`)
	  per run: Table 2 and Figure 5 (Section 5.1), and Figures S3 and S4 and Tables S1 and S2 (Section S6)
	- `figureS1.py` reproduces Figure S1 in the Supplement (Section S2.2.3)
	- `figureS2.py` reproduces Figure S2 in the Supplement (Section S6.1)
	- `figureS5.py` reproduces Figure S5 in the Supplement (Section S6.3)
	- `figureS6.py` reproduces Figure S6 in the Supplement (Section S6.4)
	- `figureS7.py` reproduces Figure S7 in the Supplement (Section S6.4)
	- `generate_data.py` simulates data from the fixed populations of Section 5.1 and Section S6
	- `methods.py` implements the methods that target an FDR (Benjamini-Hochberg, knockoffs, derandomized knockoffs,
	  Meinshausen-Buhlmann and complementary pairs stability selection, and IPSS; Section S6.1)
	- `methods.r` contains the R code of knockoffs and derandomized knockoffs, called from `methods.py`
	- `regression_function.py` is the simulation function of `regression.py`
	- `figureS2_function.py` is the simulation function of `figureS2.py`
	- `figureS5_function.py` is the simulation function of `figureS5.py`
	- `figureS6_function.py` is the simulation function of `figureS6.py`
	- `figureS7_function.py` is the simulation function of `figureS7.py`
	- `figure3_function.py` contains the functions of `figure3.py`
	- `figureS1_function.py` contains the functions of `figureS1.py`
- The `applications` folder contains
	- `bbqtl.py` reproduces Figures 6 and 7 (Section 5.2) and Tables S3 and S4 (Section S7.1) on the yeast cross
	- `tcga.py` reproduces Figure S8 and Tables S5 and S6 (Section S7.2) on the TCGA tumor protein data
	- `application_function.py` is the main application function
- The `data` folder contains the cleaned data used in this work
	- `bbqtl_30c.npz` is the yeast cross (98,390 segregants, 571 loci, fitness at 30 C)
	- `tcga_leukocyte.npz` is the TCGA tumor protein data (7,278 patients, 189 proteins, leukocyte fraction)
	- `prepare_data.py` rebuilds the two files from the original sources
- The `dcc` folder runs the simulations of Sections 5.1 and S6 and the applications as Slurm job arrays (see
  [`dcc/README.md`](dcc/README.md))

## **Available Datasets**
The two datasets are provided as cleaned `.npz` files in the data folder (processing in Sections S7.1 and S7.2 of the
Supplement and in `data/prepare_data.py`). `python -m data.prepare_data` downloads the original files and rebuilds the
two `.npz` files byte for byte. For the yeast cross, sign in to Dryad in a browser and download `SNP_list.txt`,
`pheno_data_30C.txt.gz` and `geno_data_1.txt.gz` (5 GB) from doi:10.5061/dryad.1rn8pk0vd into `data/raw/`.
- Yeast cross BY x RM, fitness at 30 C
	- Source: Nguyen Ba, Lawrence, Rego-Costa, Gopalakrishnan, Temko, Michor and Desai (2022), *eLife* 11, e73983,
	  doi:10.7554/eLife.73983 (Dryad doi:10.5061/dryad.1rn8pk0vd); processed copy on
	  [Zenodo record 15313069](https://zenodo.org/records/15313069)
	- `bbqtl_30c.npz` also holds the position (bp) of every locus and the 159 additive QTL at 30 C of Supplementary
	  file 2 of the article (lead SNP, credible interval, effect, genes)
	- The genotypes at 200 of the loci are also the features of the yeast-genotype design of Section 5.1
	- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Zenodo copy and article), CC0 (Dryad)
- TCGA tumor protein expression and leukocyte fraction
	- Source: TCGA PanCanAtlas publication files on the [NCI Genomic Data Commons](https://gdc.cancer.gov/about-data/publications/panimmune):
	  protein expression by reverse-phase protein array (Hoadley et al. (2018), *Cell* 173, 291-304) and the
	  leukocyte fraction estimated from DNA methylation (Thorsson et al. (2018), *Immunity* 48, 812-830)
	- `tcga_leukocyte.npz` also holds the tumor type of every patient; features and response are not centered
	  (`applications/application_function.py` centers them within tumor type)
	- Annotation of every protein: the gene and validation status of its antibody (TCGA antibody table of the Genomic
	  Data Commons, GENCODE v36) and the RNA single cell type specificity of the gene in normal tissues
	  ([Human Protein Atlas](https://v26.proteinatlas.org) v26)
	- License: open-access data of the NCI Genomic Data Commons; Human Protein Atlas
	  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## **Additional notes**
- Additional details about the code, including approximate runtime, are provided at the top of each script
- Run the scripts of `simulations/`, `applications/` and `data/` from the repository root as modules, e.g.
  `python -m simulations.figureS2`; those of `simulations/` and `applications/` write their output files to
  `results/<script>/`
- Do not run two of the settings `main`, `m` and `fixed_m` of `regression.py` at the same time (they add subsamples to
  the same checkpoints), and run `figureS2.py` before `figureS5.py`, which reads its results
- `requirements.txt` gives the versions of the Python packages (Python 3.12.7)
- `figureS2.py` and `figureS5.py` need R 4.4.1 (found through `R_HOME`) with the packages in `dcc/r_packages.txt`
- `figure1.py`, `figure3.py` and `figure4.py` render their figures with pdfLaTeX (packages etoolbox, standalone,
  pgfplots and underscore) and Poppler's `pdftoppm`
- Every dataset and every subsample is seeded from fixed integers, so the results do not depend on the number of worker
  processes; results are checkpointed per work unit in `results/<script>/checkpoints/`, and a rerun skips the completed
  units (after editing the configuration of a script or the code it calls, delete the `checkpoints/` and `design/`
  folders of that script)
- `figure4.py --simulate` needs numba
