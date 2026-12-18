# R methods for knockoffs and derandomized knockoffs

suppressMessages(library(knockoff))

# knockoff statistics W, one row per knockoff copy
ko_statistics <- function(X, Y, Sigma, diag_s, n_copies) {
	Y <- as.numeric(Y)
	p <- ncol(X)
	diag_s <- diag(diag_s, p)
	W <- matrix(0, n_copies, p)
	for (copy in 1:n_copies) {
		Xk <- create.gaussian(X, rep(0, p), Sigma, diag_s = diag_s)
		W[copy, ] <- suppressWarnings(stat.glmnet_coefdiff(X, Xk, Y, nfolds = 5, cores = 1))
	}
	W
}
