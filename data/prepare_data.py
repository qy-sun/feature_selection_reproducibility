# Rebuild the data files in data/ from their original sources
"""
Download the original files and rebuild data/bbqtl_30c.npz and data/tcga_leukocyte.npz. Sources:
	- Zenodo record 15313069: processed copy of the yeast data of Nguyen Ba et al. (2022), eLife 11, e73983
	- Dryad DOI 10.5061/dryad.1rn8pk0vd: SNP_list.txt, pheno_data_30C.txt.gz and geno_data_1.txt.gz
	- Supplementary file 2 of the eLife article: the additive QTL at 30 C
	- NCI Genomic Data Commons: TCGA PanCanAtlas RPPA data, leukocyte fraction and antibody table
	- Human Protein Atlas: RNA single cell type specificity of each gene

The downloads go to --raw_dir (default data/raw/); sign in to Dryad in a browser and save the three Dryad files there.

Runtime: About 30 seconds plus the downloads (300 MB and 27 MB, and the Dryad files of 5 GB).
"""

import argparse
import csv
import gzip
import hashlib
import io
import os
import shutil
import urllib.request
import zipfile
from xml.etree import ElementTree

import numpy as np

data_dir = os.path.dirname(__file__)
user_agent = 'generic-client'

sources = {
	'bbqtl_30c':{
		'url':'https://zenodo.org/records/15313069/files/datasets.zip?download=1',
		'download':'datasets.zip',
		'download_sha256':'02bb88aa15ba9774f2d21560729375d1bb5b84d34bafdf8a5a8bb3d19ee2ccbb',
		'members':{'geno_train.npy':'e5916b4e67e40ce3992faf12659f694c96567b5670a1c02b632b0f31aa0e96f0',
			'geno_val.npy':'4c4cfebf84f51e08d17b0949001ee4a8bd07bf8a7b9932cd00d77ea2bf07c4eb',
			'geno_test.npy':'316e656554d5c7918ba87c71c7197398ad6fc36a776bd402fa6f163bd79a5062',
			'pheno_train.npy':'80e61cba4c2c708323b61ece17e29f30ac4dfd9b88dbc7c0a4356c1141fcbaa7',
			'pheno_val.npy':'86de018de7054223a94571058eaf466d645b009baf13cb9f640dde884a25de6a',
			'pheno_test.npy':'81db8e1b297e922661ff26bc925277c1a3d3211d3997028541749664ace28088',
			'standard_normalization_stats.txt':'5450ad9a185e12c21773e6ffc2f18199e135db65b44ea98c6a0a9bb6694e372b'},
		'dryad':'https://doi.org/10.5061/dryad.1rn8pk0vd',
		'dryad_files':{'SNP_list.txt':'333550aa3a7eecd2c90b5550c36cc7f59257d878142a423fa24402724c3b59b6',
			'pheno_data_30C.txt.gz':'edf8ff976dc5c0342cc36c83da8c1507adcdf59210b0426c10cb652b047fa3f7',
			'geno_data_1.txt.gz':'25dc87034c470d7c109b61c8a52897a1e854953909a416f34e89d3ff7a36a366'},
		'qtl':('elife-73983-supp2-v2.xlsx', 'https://cdn.elifesciences.org/articles/73983/elife-73983-supp2-v2.xlsx',
			'17bec94c97476c253db47bb686aa2b3570123e548be36b106ff531ac2a7a758e'),
		'trait':'30C',
		'chromosome_break_r':0.2,
		'min_maf':0.05,
		'position_segregants':1000,
		'output':'bbqtl_30c.npz',
		'array_sha256':'9ba9f9beba4ed33b569e69026d6f45fdea72489be85dc3822705a88f1e8e36fb',
	},
	'tcga_leukocyte':{
		'files':{'rppa':('TCGA-RPPA-pancan-clean.txt', 'https://api.gdc.cancer.gov/data/fcbb373e-28d4-4818-92f3-601ede3da5e1',
				'06246573836865589134bd9424189f81b0d9fb436fcbf5e72024225442c400de'),
			'leukocyte':('TCGA_all_leuk_estimate.masked.20170107.tsv', 'https://api.gdc.cancer.gov/data/6f75c9d7-5134-4ed1-b8f3-72856c98a4e8',
				'5a8268caedbf8dc98a75be0528d583238d7355761d9fc746e42002f223a982d9'),
			'antibodies':('TCGA_antibodies_descriptions.gencode.v36.tsv', 'https://api.gdc.cancer.gov/data/62647302-b4d3-4a81-a7c0-d141f5dbd300',
				'600798856a9ddc071480cc8c37ea815870d1455b19c63e053b3396585427b0ed'),
			'hpa':('proteinatlas.tsv.zip', 'https://v26.proteinatlas.org/download/proteinatlas.tsv.zip',
				'10a737f01ee0bf87bed25a7aefa50d979ea450b4ba87275e0231621783eea064')},
		# RPPA names spelled differently in the antibody table
		'antibody_names':{'AMPK_pT172':'AMPKALPHA_pT172', 'HER3_pY1298':'HER3_pY1289', 'P70S6K':'P70S6K1'},
		# atlas cell types that are white blood cells or microglia
		'immune_cell_types':{'B-cells', 'Basophils', 'Hofbauer cells', 'Innate lymphoid cells', 'Kupffer cells', 'Macrophages',
			'Mast cells', 'Microglia', 'Monocyte progenitors', 'NK-cells', 'Neutrophil progenitors', 'Neutrophils', 'Plasma cells',
			'T-cells', 'Thymocytes', 'cDCs', 'monocytes', 'pDCs'},
		'sample_type':'01',
		'output':'tcga_leukocyte.npz',
		'array_sha256':'98eb8da3acdc489c211816add9b69ddf2a4d5ea626afbea93ce833e480ac17ea',
	},
}

chromosomes = ['chrI', 'chrII', 'chrIII', 'chrIV', 'chrV', 'chrVI', 'chrVII', 'chrVIII', 'chrIX', 'chrX', 'chrXI', 'chrXII',
	'chrXIII', 'chrXIV', 'chrXV', 'chrXVI']

#--------------------------------
# Checks and output
#--------------------------------
def sha256_file(path):
	h = hashlib.sha256()
	with open(path, 'rb') as f:
		for block in iter(lambda: f.read(1 << 20), b''):
			h.update(block)
	return h.hexdigest()

# SHA-256 of the arrays and lists of strings
def array_sha256(arrays, *texts):
	h = hashlib.sha256()
	for a in arrays:
		h.update(f'{a.dtype.str}{a.shape}'.encode())
		h.update(a.tobytes())
	for text in texts:
		h.update('\n'.join(text).encode())
	return h.hexdigest()

def check_file(path, expected):
	digest = sha256_file(path)
	if digest != expected:
		raise RuntimeError(f'SHA-256 of {path} is {digest}, expected {expected}')
	print(f'  {os.path.basename(path)}')

def check_arrays(digest, source):
	if digest != source['array_sha256']:
		raise RuntimeError(f"the parsed arrays have SHA-256 {digest}, expected {source['array_sha256']}: the source or the parser changed")

# write an uncompressed .npz with fixed zip metadata
def write_npz(file, arrays):
	tmp = file + '.part'
	with zipfile.ZipFile(tmp, 'w') as zf:
		for key, value in arrays.items():
			info = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
			info.create_system = 3
			info.external_attr = 0o644 << 16
			with zf.open(info, 'w', force_zip64=True) as f:
				np.lib.format.write_array(f, value, allow_pickle=False)
	os.replace(tmp, file)

#--------------------------------
# Download
#--------------------------------
# reuse an existing download, else download from the public source
def fetch(url, path):
	if os.path.exists(path):
		return path
	os.makedirs(os.path.dirname(path), exist_ok=True)
	print(f'  downloading {url}')
	tmp = path + '.part'
	request = urllib.request.Request(url, headers={'User-Agent':user_agent})
	with urllib.request.urlopen(request, timeout=600) as response, open(tmp, 'wb') as f:
		shutil.copyfileobj(response, f)
	os.replace(tmp, path)
	return path

#--------------------------------
# Read xlsx sheets
#--------------------------------
# XML namespaces of the xlsx parts
spreadsheet = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
relationship = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'

# rows of a sheet of an xlsx file
def read_xlsx_sheet(path, sheet):
	with zipfile.ZipFile(path) as zf:
		workbook = ElementTree.fromstring(zf.read('xl/workbook.xml'))
		targets = {r.get('Id'):r.get('Target') for r in ElementTree.fromstring(zf.read('xl/_rels/workbook.xml.rels'))}
		ids = {s.get('name'):s.get(relationship + 'id') for s in workbook.iter(spreadsheet + 'sheet')}
		strings = [item.find(spreadsheet + 't').text for item in ElementTree.fromstring(zf.read('xl/sharedStrings.xml'))]
		rows = []
		for row in ElementTree.fromstring(zf.read('xl/' + targets[ids[sheet]])).iter(spreadsheet + 'row'):
			cells = []
			for cell in row.iter(spreadsheet + 'c'):
				value = cell.find(spreadsheet + 'v').text
				if cell.get('t') == 's':
					cells.append(strings[int(value)])
				else:
					cells.append(int(value) if value.isdigit() else float(value))
			rows.append(cells)
	return rows

#--------------------------------
# Builders
#--------------------------------
# extract and check the members of archive
def extract(archive, members, raw_dir):
	paths = {}
	with zipfile.ZipFile(archive) as zf:
		for member in zf.namelist():
			base = os.path.basename(member)
			if base in members:
				paths[base] = os.path.join(raw_dir, base)
				with zf.open(member) as src, open(paths[base], 'wb') as dst:
					shutil.copyfileobj(src, dst)
	for base, digest in members.items():
		check_file(paths[base], digest)
	return paths

# index, chromosome and position (bp) of the Dryad SNPs
def read_snp_list(path):
	_, *rows = read_tsv(path)
	rows = [row for row in rows if row[1] != 'END']
	index = np.array([int(row[0]) for row in rows], dtype=np.int32)
	chromosome = np.array([chromosomes[int(row[2]) - 1] for row in rows])
	position = np.array([int(row[3]) for row in rows], dtype=np.int32)
	return index, chromosome, position

# Dryad SNP that equals each locus of the processed copy
def locate_loci(G, y, mean, sd, pheno_path, geno_path, n):
	with gzip.open(pheno_path, 'rt', encoding='utf-8', newline='') as f:
		rows = [row for row in csv.reader(f, delimiter='\t') if row[0].isdigit()]
	z = (np.array([float(row[1]) for row in rows]).astype(np.float32) - mean) / sd

	def once(values):
		values, counts = np.unique(values, return_counts=True)
		return set(values[counts == 1].tolist())

	shared = once(z) & once(y)
	processed_row = {v:i for i, v in enumerate(y.tolist()) if v in shared}
	paired = {int(rows[k][0]):processed_row[v] for k, v in enumerate(z.tolist()) if v in shared}

	D, A = [], []
	with gzip.open(geno_path, 'rt', encoding='utf-8') as f:
		for line in f:
			number, values = line.split('\t', 1)
			if int(number) in paired:
				D.append(2 * np.array(values.split('\t'), dtype=np.float64).astype(np.float32) - 1)
				A.append(G[paired[int(number)]])
				if len(A) == n:
					break
	columns = {column.tobytes():s for s, column in enumerate(np.array(D).T)}
	return np.array([columns[column.tobytes()] for column in np.array(A).T])

def build_bbqtl_30c(raw_dir, output_dir):
	source = sources['bbqtl_30c']
	archive = fetch(source['url'], os.path.join(raw_dir, source['download']))
	check_file(archive, source['download_sha256'])
	paths = extract(archive, source['members'], raw_dir)

	dryad = {}
	for name, digest in source['dryad_files'].items():
		dryad[name] = os.path.join(raw_dir, name)
		if not os.path.exists(dryad[name]):
			raise RuntimeError(f"sign in to Dryad in a browser and download {name} from {source['dryad']} into {raw_dir}")
		check_file(dryad[name], digest)

	# pool genotypes and fitness of the three splits
	splits = ('train', 'val', 'test')
	G = np.concatenate([np.load(paths[f'geno_{s}.npy']) for s in splits])
	P = np.concatenate([np.load(paths[f'pheno_{s}.npy']) for s in splits])
	with open(paths['standard_normalization_stats.txt'], encoding='utf-8') as f:
		stats = [line.split('\t') for line in f.read().splitlines()[1:]]
	trait = [s[0] for s in stats].index(source['trait'])

	# segregants with fitness at 30 C (genotype 1 = RM allele)
	y = P[:, trait].astype(np.float64)
	rows = np.isfinite(y)
	X = (G[rows] > 0).astype(np.uint8)
	y = y[rows]

	# chromosomes from breaks in correlation between adjacent loci
	H = X - X.mean(0)
	r = (H[:, :-1] * H[:, 1:]).mean(0) / (H[:, :-1].std(0) * H[:, 1:].std(0))
	breaks = np.flatnonzero(r < source['chromosome_break_r']) + 1
	chromosome = np.repeat(chromosomes, np.diff(np.r_[0, breaks, X.shape[1]]))

	# Dryad SNP of every locus
	snp_index, snp_chromosome, snp_position = read_snp_list(dryad['SNP_list.txt'])
	snp = locate_loci(G, P[:, trait], np.float32(stats[trait][1]), np.float32(stats[trait][2]), dryad['pheno_data_30C.txt.gz'],
		dryad['geno_data_1.txt.gz'], source['position_segregants'])
	chromosome_end = np.array([snp_position[snp_chromosome == c].max() for c in chromosomes])

	# additive QTL of the trait
	table = fetch(source['qtl'][1], os.path.join(raw_dir, source['qtl'][0]))
	check_file(table, source['qtl'][2])
	_, *qtl = read_xlsx_sheet(table, source['trait'])
	qtl_chromosome = np.array([chromosomes[row[5] - 1] for row in qtl])
	qtl_position = np.array([row[6:9] for row in qtl], dtype=np.int32)
	qtl_effect = np.array([row[1] for row in qtl])
	qtl_genes = np.array([row[9] for row in qtl])

	# filter loci by minor allele frequency, then keep every second locus
	maf = np.minimum(X.mean(0), 1 - X.mean(0))
	locus = np.arange(X.shape[1])
	keep = np.concatenate([locus[(chromosome == c) & (maf >= source['min_maf'])][::2] for c in chromosomes])
	X, chromosome, locus, snp = X[:, keep], chromosome[keep], locus[keep].astype(np.int32), snp[keep]
	position, snp = snp_position[snp], snp_index[snp]
	names = np.array([f'{c}_locus{l:04d}' for c, l in zip(chromosome, locus)])
	check_arrays(array_sha256([X, y, locus, snp, position, chromosome_end, qtl_position, qtl_effect], names, chromosome,
		qtl_chromosome, qtl_genes), source)
	file = os.path.join(output_dir, source['output'])
	write_npz(file, {'X_packed':np.packbits(X, axis=1), 'y':y, 'names':names, 'chromosome':chromosome, 'locus':locus,
		'snp':snp, 'position':position, 'chromosome_end':chromosome_end, 'qtl_chromosome':qtl_chromosome,
		'qtl_position':qtl_position, 'qtl_effect':qtl_effect, 'qtl_genes':qtl_genes})
	print(f'  X {X.shape}, y {y.shape}')

# rows of a tab-separated text file
def read_tsv(path):
	with open(path, encoding='utf-8', newline='') as f:
		return list(csv.reader(f, delimiter='\t'))

def build_tcga_leukocyte(raw_dir, output_dir):
	source = sources['tcga_leukocyte']
	paths = {}
	for key, (name, url, digest) in source['files'].items():
		paths[key] = fetch(url, os.path.join(raw_dir, name))
		check_file(paths[key], digest)

	# RPPA data (one row per sample)
	header, *rppa = read_tsv(paths['rppa'])
	samples = [row[0] for row in rppa]

	# leukocyte fraction of each primary tumor (mean over aliquots)
	values = {}
	for _, aliquot, value in read_tsv(paths['leukocyte']):
		if aliquot[13:15] == source['sample_type']:
			values.setdefault(aliquot[:15], []).append(float(value))

	# one primary tumor sample per patient present in both files
	keep = [i for i, s in enumerate(samples) if s[:15] in values]
	keys = [samples[i][:15] for i in keep]
	stratum = np.array([rppa[i][1] for i in keep])

	# proteins without a missing value among these patients
	values_rppa = np.array([[np.nan if v == 'NA' else float(v) for v in rppa[i][2:]] for i in keep])
	complete = ~np.isnan(values_rppa).any(0)
	X = values_rppa[:, complete]
	y = np.array([np.mean(values[k]) for k in keys])
	names = np.array([p[1:] if p[0] == 'X' and p[1].isdigit() else p for p, c in zip(header[2:], complete) if c])
	sample = np.array([samples[i] for i in keep])

	# gene and validation status of the antibody of every protein
	header_antibody, *antibodies = read_tsv(paths['antibodies'])
	antibody = {row[1]:row for row in antibodies}
	entries = [antibody[source['antibody_names'].get(name, name)] for name in names]
	gene = np.array([entry[2] for entry in entries])
	validation = np.array([entry[header_antibody.index('validation_status')] for entry in entries])

	# RNA single cell type specificity of every gene (Human Protein Atlas)
	with zipfile.ZipFile(paths['hpa']) as zf, zf.open('proteinatlas.tsv') as f:
		header_hpa, *atlas = csv.reader(io.TextIOWrapper(f, encoding='utf-8', newline=''), delimiter='\t')
	columns = [header_hpa.index(c) for c in ('Ensembl', 'RNA single cell type specificity', 'RNA single cell type specific nCPM')]
	hpa = {row[columns[0]]:(row[columns[1]], [t.rsplit(':', 1)[0] for t in row[columns[2]].split(';')]) for row in atlas}
	specificity = [[hpa[i.split('.')[0]] for i in entry[header_antibody.index('gene_id')].split('/')] for entry in entries]
	hpa_class = np.array([' / '.join(s for s, _ in genes) for genes in specificity])
	hpa_cell_types = np.array([' / '.join(', '.join(types) for _, types in genes) for genes in specificity])
	immune = np.array([all(set(types) <= source['immune_cell_types'] for _, types in genes) for genes in specificity])
	check_arrays(array_sha256([X, y, immune], names, stratum, sample, gene, validation, hpa_class, hpa_cell_types), source)
	file = os.path.join(output_dir, source['output'])
	write_npz(file, {'X':X, 'y':y, 'names':names, 'stratum':stratum, 'sample':sample, 'gene':gene, 'validation':validation,
		'hpa_class':hpa_class, 'hpa_cell_types':hpa_cell_types, 'immune':immune})
	print(f'  X {X.shape}, y {y.shape}, {len(set(stratum))} tumor types')

builders = {'bbqtl_30c':build_bbqtl_30c, 'tcga_leukocyte':build_tcga_leukocyte}

#--------------------------------
# Rebuild the data files
#--------------------------------
if __name__ == '__main__':

	parser = argparse.ArgumentParser(description='Rebuild the data files in data/ from their original sources')
	parser.add_argument('--data', nargs='+', default=list(builders), choices=list(builders))
	parser.add_argument('--raw_dir', default=os.path.join(data_dir, 'raw'))
	args = parser.parse_args()

	for name in args.data:
		print(name)
		builders[name](args.raw_dir, data_dir)
