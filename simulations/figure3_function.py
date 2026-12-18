# Functions for Figure 3 and Example 3.5
"""
This is the function file used by figure3.py. delta_bound and curve_data give the bound delta_f of Theorem 3.4 and the
curves of the figure; example_row gives the near-tie intervals, their feature counts and the maximum stability of
Example 3.5 in floating point; certify_example proves the endpoint margins and the maximum stability with directed
interval arithmetic.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.stats import norm

#--------------------------------
# Near-tie bound and curves
#--------------------------------
# upper quantile z_q of the standard normal
def z(q):
	return norm.ppf(1 - q)

# bound delta_f of Theorem 3.4 at the effects nu
def delta_bound(nu, reference, alpha, beta):
	return np.minimum(norm.cdf(z(alpha) - np.abs(nu)), norm.cdf(z(beta) - np.abs(nu - reference)))

# effect at which delta_f peaks
def peak(reference, alpha, beta):
	return (reference + z(alpha) - z(beta)) / 2

# curves of the figure (delta_f for each reference effect)
def curve_data(references, alpha, beta, x_min, x_max, n_grid):
	peaks = [peak(reference, alpha, beta) for reference in references]
	x = np.sort(np.concatenate([np.linspace(x_min, x_max, n_grid), peaks]))
	columns = {'effect':x}
	for reference in references:
		columns[f'reference{reference:g}'] = delta_bound(x, reference, alpha, beta)
	columns['shared_tail'] = np.where(x >= max(peaks), columns[f'reference{references[0]:g}'], np.nan)
	return columns

# columns as csv text
def csv_text(columns):
	lines = [','.join(columns)]
	for values in zip(*columns.values()):
		lines.append(','.join(f'{v:.15g}' for v in values))
	return '\n'.join(lines) + '\n'

#--------------------------------
# Example 3.5 in floating point
#--------------------------------
# n_null zero effects and n_signal effects equally spaced on [low, high]
def population_effects(n_null, n_signal, low, high):
	return np.concatenate([np.zeros(n_null), np.linspace(low, high, n_signal)])

# near-tie interval and its number of effects
def near_tie_interval(nu, reference, alpha, beta, delta):
	lo, hi = reference - z(beta) - z(delta), z(alpha) + z(delta)
	return lo, hi, int(np.sum((nu >= lo) & (nu <= hi)))

# stability bound of the endpoint vector with cutoff k
def endpoint_candidate(lower, upper, n_null, k):
	use_lower = np.arange(lower.size) <= n_null + k
	t = np.where(use_lower, lower, upper)
	x = t.sum()
	ratio = np.sum(t * (1 - t)) / (x * (1 - x / t.size))
	return {'k':k, 'phi':1 - ratio}

# near-tie intervals and maximum stability for the reference effect nu_star
def example_row(nu, n_null, reference, alpha, beta, delta_levels):
	lower = norm.cdf(z(beta) - np.abs(nu - reference))
	upper = norm.cdf(np.abs(nu) - z(alpha))
	candidates = [endpoint_candidate(lower, upper, n_null, k) for k in range(-1, nu.size - n_null)]
	best = max(candidates, key=lambda c: c['phi'])
	intervals = [near_tie_interval(nu, reference, alpha, beta, delta) for delta in delta_levels]
	return {'reference':reference, 'intervals':intervals, **best}

#--------------------------------
# Interval arithmetic
#--------------------------------
# Decimal digits, Taylor order, largest argument and quantile width
digits = 100
taylor_order = 320
max_argument = 11
quantile_width = Fraction(1, 10 ** 24)

down = Context(prec=digits, rounding=ROUND_FLOOR)
up = Context(prec=digits, rounding=ROUND_CEILING)

# closed interval [lower, upper] with Decimal endpoints and outward rounding
@dataclass(frozen=True)
class Interval:
	lower: Decimal
	upper: Decimal

	def __post_init__(self):
		if not (self.lower.is_finite() and self.upper.is_finite()) or self.lower > self.upper:
			raise ValueError('interval endpoints must be finite and ordered')

	# enclosure of a rational number
	@classmethod
	def rational(cls, value):
		value = Fraction(value)
		numerator, denominator = Decimal(value.numerator), Decimal(value.denominator)
		return cls(down.divide(numerator, denominator), up.divide(numerator, denominator))

	# sums, differences, products and quotients with intervals and rational numbers
	def __add__(self, other):
		other = other if isinstance(other, Interval) else self.rational(other)
		return Interval(down.add(self.lower, other.lower), up.add(self.upper, other.upper))

	__radd__ = __add__

	def __neg__(self):
		return Interval(self.upper.copy_negate(), self.lower.copy_negate())

	def __sub__(self, other):
		return self + (-other)

	def __rsub__(self, other):
		return self.rational(other) - self

	def __mul__(self, other):
		other = other if isinstance(other, Interval) else self.rational(other)
		pairs = [(a, b) for a in (self.lower, self.upper) for b in (other.lower, other.upper)]
		return Interval(min(down.multiply(a, b) for a, b in pairs), max(up.multiply(a, b) for a, b in pairs))

	__rmul__ = __mul__

	def __truediv__(self, other):
		other = other if isinstance(other, Interval) else self.rational(other)
		if other.lower <= 0 <= other.upper:
			raise ZeroDivisionError('the denominator interval contains zero')
		pairs = [(a, b) for a in (self.lower, self.upper) for b in (other.lower, other.upper)]
		return Interval(min(down.divide(a, b) for a, b in pairs), max(up.divide(a, b) for a, b in pairs))

	# enclosure of the square root of a positive interval
	def sqrt(self):
		if self.lower <= 0:
			raise ValueError('the square root needs a positive interval')
		return Interval(down.next_minus(down.sqrt(self.lower)), up.next_plus(up.sqrt(self.upper)))

# rational bounds on atan(1/inverse_argument) from its alternating series
def arctangent_bounds(inverse_argument, terms):
	partial = sum((Fraction((-1) ** j, (2 * j + 1) * inverse_argument ** (2 * j + 1)) for j in range(terms)), Fraction(0))
	next_term = Fraction((-1) ** terms, (2 * terms + 1) * inverse_argument ** (2 * terms + 1))
	return min(partial, partial + next_term), max(partial, partial + next_term)

# enclosure of pi from atan(1/5) and atan(1/239)
def pi_enclosure():
	a_lower, a_upper = arctangent_bounds(5, 100)
	b_lower, b_upper = arctangent_bounds(239, 32)
	return Interval(Interval.rational(16 * a_lower - 4 * b_upper).lower, Interval.rational(16 * a_upper - 4 * b_lower).upper)

# enclosures of the standard normal cdf and its upper quantiles
class NormalCDF:
	def __init__(self):
		self.pi = pi_enclosure()
		self.density_at_zero = Interval.rational(1) / (2 * self.pi).sqrt()

	# enclosure of Phi_std at an exact Decimal point
	@lru_cache(maxsize=None)
	def at_point(self, point):
		if point < 0:
			return 1 - self.at_point(point.copy_negate())
		if point > max_argument:
			raise ValueError(f'Phi_std is enclosed only on [-{max_argument}, {max_argument}]')
		x = Interval(point, point)
		half_square = x * x / 2
		# Taylor series with taylor_order terms after the first
		term = x
		total = term
		for j in range(taylor_order):
			term = -(term * half_square * (2 * j + 1)) / ((j + 1) * (2 * j + 3))
			total = total + term
		# the absolute next term bounds the remainder
		term = -(term * half_square * (2 * taylor_order + 1)) / ((taylor_order + 1) * (2 * taylor_order + 3))
		radius = max(term.lower.copy_abs(), term.upper.copy_abs())
		return Fraction(1, 2) + self.density_at_zero * (total + Interval(radius.copy_negate(), radius))

	# enclosure of Phi_std on an interval from its endpoints
	def __call__(self, argument):
		return Interval(self.at_point(argument.lower).lower, self.at_point(argument.upper).upper)

	# enclosure of z_q by bisection
	def upper_quantile(self, tail_probability, width):
		target = Interval.rational(1 - tail_probability)
		lower, upper = Fraction(0), Fraction(4)
		if self(Interval.rational(lower)).upper >= target.lower or self(Interval.rational(upper)).lower <= target.upper:
			raise ArithmeticError('the quantile is not bracketed by [0, 4]')
		while upper - lower >= width:
			middle = (lower + upper) / 2
			probability = self(Interval.rational(middle))
			if probability.upper < target.lower:
				lower = middle
			elif probability.lower > target.upper:
				upper = middle
			else:
				raise ArithmeticError('the enclosure of Phi_std cannot resolve a bisection step')
		return Interval(Interval.rational(lower).lower, Interval.rational(upper).upper)

#--------------------------------
# Interval certificate of Example 3.5
#--------------------------------
# enclosure of the absolute value
def absolute_enclosure(interval):
	if interval.lower >= 0:
		return interval
	if interval.upper <= 0:
		return -interval
	return Interval(Decimal(0), max(interval.lower.copy_abs(), interval.upper))

# interval certificate of the endpoint vector with cutoff k for nu_star
def certify_reference(cdf, z_alpha, z_beta, reference, cutoff, n_null, n_signal, low, high):
	effects = [(Fraction(0), n_null)] + [(Fraction(low) + Fraction(high - low) * j / max(1, n_signal - 1), 1)
		for j in range(n_signal)]
	d = n_null + n_signal
	if reference <= (z_alpha + z_beta).upper:
		raise ArithmeticError(f'nu_star = {reference} is not certified above z_alpha + z_beta')
	coordinates = []
	for index, (effect, weight) in enumerate(effects):
		value = Interval.rational(effect)
		lower = cdf(z_beta - absolute_enclosure(value - reference))
		upper = cdf(absolute_enclosure(value) - z_alpha)
		use_lower = index == 0 or index - 1 <= cutoff
		if not (0 < lower.lower <= lower.upper < upper.lower < upper.upper < 1):
			raise ArithmeticError(f'the probability range is not certified at effect {effect}')
		if (use_lower and effect >= reference) or (not use_lower and effect <= 0):
			raise ArithmeticError(f'the endpoint at effect {effect} is not attained by its threshold rule')
		coordinates.append((effect, weight, lower, upper, use_lower))

	# sums, ratio r* and slope a*
	selected = [(lower if use_lower else upper, weight) for _, weight, lower, upper, use_lower in coordinates]
	selected_sum = sum((weight * value for value, weight in selected), Interval.rational(0))
	variance_sum = sum((weight * value * (1 - value) for value, weight in selected), Interval.rational(0))
	denominator = selected_sum * (1 - selected_sum / d)
	if denominator.lower <= 0:
		raise ArithmeticError('D(x*) is not certified positive')
	ratio = variance_sum / denominator
	slope = ratio * (1 - 2 * selected_sum / d)

	# endpoint margins
	margins = []
	for effect, _, lower, upper, use_lower in coordinates:
		margin = 1 - lower - upper - slope
		if not use_lower:
			margin = -margin
		if margin.lower <= 0:
			raise ArithmeticError(f'the endpoint margin is not certified positive at effect {effect}')
		margins.append(margin.lower)
	return {'reference':reference, 'cutoff':cutoff, 'margin':min(margins), 'maximum_stability':1 - ratio}

# interval certificate of Example 3.5 for every reference effect
def certify_example(references, cutoffs, alpha, beta, n_null, n_signal, low, high, margin_floor, decimals):
	cdf = NormalCDF()
	z_alpha = cdf.upper_quantile(Fraction(str(alpha)), quantile_width)
	z_beta = cdf.upper_quantile(Fraction(str(beta)), quantile_width)
	nearest = Context(prec=digits, rounding=ROUND_HALF_EVEN)
	certificates = []
	for reference, cutoff in zip(references, cutoffs):
		certificate = certify_reference(cdf, z_alpha, z_beta, reference, cutoff, n_null, n_signal, low, high)
		if certificate['margin'] <= Decimal(str(margin_floor)):
			raise ArithmeticError(f'an endpoint margin is not certified above {margin_floor} at nu_star = {reference}')
		stability = certificate['maximum_stability']
		values = {nearest.quantize(side, Decimal(10) ** -decimals) for side in (stability.lower, stability.upper)}
		if len(values) > 1:
			raise ArithmeticError(f'the maximum stability is not certified to {decimals} decimals at nu_star = {reference}')
		certificate['certified_maximum_stability'] = str(values.pop())
		certificates.append(certificate)
	return certificates
