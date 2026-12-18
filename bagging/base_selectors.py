# Base selectors for bagged feature selection
"""
Base selectors based on:
	- the lasso with the penalty chosen by 5-fold cross-validation (lasso_cv)
	- the elastic net with l1_ratio = 0.5 and the penalty chosen by 5-fold cross-validation (enet_cv)
	- the random forest, selecting features with impurity importance at least 1/d (rf)
Each is fitted on the sample it receives with the scikit-learn defaults, except max_iter = 5000 for the
lasso and elastic net.
With standardize = True, the lasso and elastic net selectors standardize X and center y on that sample.
A user-supplied selector is a function (X, y, seed) -> boolean array.
"""

import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, LassoCV

#--------------------------------
# Base selector settings
#--------------------------------
# cross-validation settings
cv_args = {'cv':5, 'n_alphas':100, 'max_iter':5000}
enet_l1_ratio = 0.5

#--------------------------------
# Preprocessing
#--------------------------------
# standardize each column (SD 1 for a constant column)
def standardize_columns(X):
	X = np.asarray(X, float)
	sd = X.std(0)
	return (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)

#--------------------------------
# Base selectors
#--------------------------------
# lasso or elastic net tuned by cross-validation
def penalized_linear(X, y, standardize, l1_ratio):
	if standardize:
		X, y = standardize_columns(X), y - np.mean(y)
	X, y = np.asarray(X, float), np.asarray(y, float)
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', ConvergenceWarning)
		if l1_ratio == 1.0:
			fit = LassoCV(**cv_args).fit(X, y)
		else:
			fit = ElasticNetCV(l1_ratio=l1_ratio, **cv_args).fit(X, y)
	return fit.coef_ != 0

def lasso_cv(X, y, seed=None, standardize=True):
	return penalized_linear(X, y, standardize, 1.0)

def enet_cv(X, y, seed=None, standardize=True):
	return penalized_linear(X, y, standardize, enet_l1_ratio)

# random forest regressor
def random_forest(X, y, seed=None, standardize=True):
	fit = RandomForestRegressor(random_state=seed, n_jobs=1).fit(X, y)
	return fit.feature_importances_ >= 1.0 / X.shape[1]

selector_list = {'lasso_cv':lasso_cv, 'enet_cv':enet_cv, 'rf':random_forest}

# selector function from a name or a function
def get_selector(base_selector, standardize):
	if callable(base_selector):
		return base_selector
	if base_selector not in selector_list:
		raise ValueError(f'unknown base selector {base_selector}; choose from {list(selector_list)} or pass a function (X, y, seed) -> bool array')
	select = selector_list[base_selector]
	return lambda X, y, seed=None: select(X, y, seed=seed, standardize=standardize)
