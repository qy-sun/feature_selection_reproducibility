# Install the pinned R packages of dcc/r_packages.txt from CRAN sources
# Run by dcc/setup.sh

cran <- 'https://cloud.r-project.org'
lib <- .Library

#--------------------------------
# Pinned packages
#--------------------------------
pinned <- read.table('dcc/r_packages.txt', col.names = c('package', 'version'),
	colClasses = 'character')

installed_version <- function(package) {
	tryCatch(as.character(packageVersion(package, lib.loc = lib)), error = function(e) NA_character_)
}

same_version <- function(a, b) {
	!is.na(a) && package_version(a) == package_version(b)
}

#--------------------------------
# Install
#--------------------------------
for (i in seq_len(nrow(pinned))) {
	package <- pinned$package[i]
	version <- pinned$version[i]
	if (same_version(installed_version(package), version)) {
		message(package, ' ', version, ': installed')
		next
	}
	file <- file.path(tempdir(), sprintf('%s_%s.tar.gz', package, version))
	urls <- c(sprintf('%s/src/contrib/%s_%s.tar.gz', cran, package, version),
		sprintf('%s/src/contrib/Archive/%s/%s_%s.tar.gz', cran, package, package, version))
	found <- FALSE
	for (url in urls) {
		if (!inherits(try(download.file(url, file, quiet = TRUE), silent = TRUE), 'try-error')) {
			found <- TRUE
			break
		}
	}
	if (!found) stop('cannot download ', package, ' ', version, ' from ', cran)
	install.packages(file, lib = lib, repos = NULL, type = 'source')
	if (!same_version(installed_version(package), version)) stop(package, ' ', version, ' was not installed')
	message(package, ' ', version, ': built from source')
}
