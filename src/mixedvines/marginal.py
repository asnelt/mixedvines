# Copyright (C) 2017-2026 Arno Onken
#
# This file is part of the mixedvines package.
#
# The mixedvines package is free software: you can redistribute it and/or
# modify it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# The mixedvines package is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
# more details.
#
# You should have received a copy of the GNU General Public License along with
# this program.  If not, see <http://www.gnu.org/licenses/>.
"""This module implements univariate marginal distributions.

Classes
-------
Marginal
    Discrete or continuous marginal distribution.

"""
from scipy.stats import rv_continuous, norm, gamma, poisson, binom, nbinom
import numpy as np
from ._utils import select_best_dist


class Marginal:
    """Represents a continuous or discrete marginal distribution.

    Parameters
    ----------
    rv_mixed : `scipy.stats.distributions.rv_frozen`
        The distribution object, either of a continuous or of a discrete
        univariate distribution.

    Attributes
    ----------
    rv_mixed : `scipy.stats.distributions.rv_frozen`
        The distribution object.
    is_continuous : boolean
        `True` if the distribution is continuous.
    """

    def __init__(self, rv_mixed):
        self.rv_mixed = rv_mixed
        self.is_continuous = isinstance(rv_mixed.dist, rv_continuous)

    def logpdf(self, samples):
        """Calculates the log of the probability density function.

        Parameters
        ----------
        samples : array_like
            Array of samples.

        Returns
        -------
        ndarray
            Log of the probability density function evaluated at `samples`.
        """
        if self.is_continuous:
            return self.rv_mixed.logpdf(samples)
        return self.rv_mixed.logpmf(samples)

    def pdf(self, samples):
        """Calculates the probability density function.

        Parameters
        ----------
        samples : array_like
            Array of samples.

        Returns
        -------
        ndarray
            Probability density function evaluated at `samples`.
        """
        return np.exp(self.logpdf(samples))

    def logcdf(self, samples):
        """Calculates the log of the cumulative distribution function.

        Parameters
        ----------
        samples : array_like
            Array of samples.

        Returns
        -------
        ndarray
            Log of the cumulative distribution function evaluated at
            `samples`.
        """
        return self.rv_mixed.logcdf(samples)

    def cdf(self, samples):
        """Calculates the cumulative distribution function.

        Parameters
        ----------
        samples : array_like
            Array of samples.

        Returns
        -------
        ndarray
            Cumulative distribution function evaluated at `samples`.
        """
        return np.exp(self.logcdf(samples))

    def ppf(self, samples):
        """Calculates the inverse of the cumulative distribution function.

        Parameters
        ----------
        samples : array_like
            Array of samples.

        Returns
        -------
        ndarray
            Inverse of the cumulative distribution function evaluated at
            `samples`.
        """
        return self.rv_mixed.ppf(samples)

    def rvs(self, size=1, random_state=None):
        """Generates random variates from the distribution.

        Parameters
        ----------
        size : int, optional
            The number of samples to generate.  (Default: 1)
        random_state : {None, int, `numpy.random.Generator`,
                        `numpy.random.RandomState`}, optional

            The random state to use for random variate generation.  `None`
            corresponds to the `RandomState` singleton.  For an `int`, a
            new `RandomState` is generated and seeded.  For a `RandomState`
            or `Generator`, the object is used.  (Default: `None`)

        Returns
        -------
        array_like
            Array of samples.
        """
        return self.rv_mixed.rvs(size, random_state=random_state)

    @staticmethod
    def _check_samples(samples, is_continuous):
        """Checks that the samples are suitable for fitting.

        Parameters
        ----------
        samples : array_like
            Array of samples.
        is_continuous : boolean
            If `True` then the samples are supposed to be continuous, else
            discrete.

        Raises
        ------
        ValueError
            If `samples` is unsuitable for fitting.
        """
        samples = np.asarray(samples, dtype=float)
        if samples.size == 0:
            raise ValueError("'samples' must not be empty")
        if not np.all(np.isfinite(samples)):
            raise ValueError("'samples' must only contain finite values")
        if not is_continuous and np.any((samples < 0)
                                        | (samples != np.round(samples))):
            raise ValueError("discrete samples must be non-negative"
                             " integers")
        if is_continuous and np.all(samples == samples.flat[0]):
            raise ValueError("continuous samples must not all be identical")

    @staticmethod
    def fit(samples, is_continuous):
        """Fits a distribution to the given samples.

        Parameters
        ----------
        samples : array_like
            Array of samples.
        is_continuous : boolean
            If `True` then a continuous distribution is fitted.  Otherwise,
            a discrete distribution is fitted.

        Returns
        -------
        best_marginal : Marginal
            The distribution fitted to `samples`.

        Raises
        ------
        ValueError
            If `samples` is unsuitable for fitting.
        """
        samples = np.asarray(samples, dtype=float)
        Marginal._check_samples(samples, is_continuous)
        # Mean and variance
        with np.errstate(over='ignore'):
            mean = np.mean(samples)
            var = np.var(samples)
        # Set suitable distributions
        if is_continuous:
            options = [norm] if np.any(samples <= 0) else [norm, gamma]
        else:
            options = [poisson]
            if var < mean:
                options.append(binom)
            elif var > mean + 1e-3:
                options.append(nbinom)
        marginals = []
        param_counts = []
        # Fit parameters and construct marginals
        for dist in options:
            if dist == poisson:
                params = [mean]
            elif dist == binom:
                param_n = max(np.max(samples),
                              np.round(mean * mean / (mean - var)))
                params = [param_n, mean / param_n]
            elif dist == nbinom:
                params = [mean * mean / (var - mean), mean / var]
            else:
                # Fix the location of the gamma distribution
                kwargs = {'floc': 0.0} if dist == gamma else {}
                try:
                    with np.errstate(all='ignore'):
                        params = dist.fit(samples, **kwargs)
                except RuntimeError:
                    # Skip this option
                    continue
                # The last parameter is the scale
                if not np.all(np.isfinite(params)) or params[-1] <= 0:
                    continue
            marginals.append(Marginal(dist(*params)))
            # The location of the gamma distribution is not fitted
            param_counts.append(len(params) - (dist == gamma))
        if not marginals:
            raise ValueError("no distribution could be fitted to 'samples'")
        # Choose best marginal
        best_marginal = select_best_dist(samples, marginals, param_counts)
        return best_marginal
