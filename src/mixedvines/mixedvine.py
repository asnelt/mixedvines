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
"""Copula vine model with mixed marginals.

Classes
-------
MixedVine
    Copula vine model with mixed marginals.

"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import kendalltau, norm

from ._vinelayer import _VineLayer
from .copula import Copula
from .marginal import Marginal


class MixedVine:
    """Copula vine model with mixed marginals.

    Parameters
    ----------
    dim : int
        The number of marginals of the vine model.  Must be greater than 1.

    Attributes
    ----------
    root : _VineLayer
        The root layer of the vine tree.

    Raises
    ------
    ValueError
        If the number of marginals `dim` is not greater than 1.
    """

    def __init__(self, dim):
        if dim < 2:
            raise ValueError("the number of marginals 'dim' must be greater"
                             " than 1")
        self.root = self._construct_c_vine(np.arange(dim))

    def logpdf(self, samples):
        """Calculate the log of the probability density function.

        Parameters
        ----------
        samples : array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.

        Returns
        -------
        ndarray
            Log of the probability density function evaluated at `samples`.

        Raises
        ------
        ValueError
            If `samples` is not a matrix with d columns.
        """
        samples = np.asarray(samples, dtype=float)
        dim = len(self._get_marginal_layer().marginals)
        if samples.ndim != 2 or samples.shape[1] != dim:
            raise ValueError("'samples' must be a two-dimensional array with"
                             f" {dim} columns")
        return self.root.logpdf(samples)

    def pdf(self, samples):
        """Calculate the probability density function.

        Parameters
        ----------
        samples : array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.

        Returns
        -------
        ndarray
            Probability density function evaluated at `samples`.
        """
        return np.exp(self.logpdf(samples))

    def rvs(self, size=1, random_state=None):
        """Generate random variates from the mixed vine.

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
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.
        """
        return self.root.rvs(size=size, random_state=random_state)

    def entropy(self, alpha=0.05, sem_tol=1e-3, mc_size=1000,
                random_state=None):
        """Estimate the entropy of the mixed vine.

        Parameters
        ----------
        alpha : float, optional
            Significance level of the entropy estimate.  Must be greater
            than 0 and smaller than 0.5.  (Default: 0.05)
        sem_tol : float, optional
            Maximum scaled standard error as a stopping criterion.
            Must be greater than 0.  (Default: 1e-3)
        mc_size : int, optional
            Number of samples that are drawn in each iteration of the Monte
            Carlo estimation.  Must be greater than 1.  (Default: 1000)
        random_state : {None, int, `numpy.random.Generator`,
                        `numpy.random.RandomState`}, optional

            The random state to use for random variate generation.  `None`
            corresponds to the `RandomState` singleton.  For an `int`, a
            new `RandomState` is generated and seeded.  For a `RandomState`
            or `Generator`, the object is used.  (Default: `None`)

        Returns
        -------
        ent : float
            Estimate of the mixed vine entropy in bits.
        sem : float
            Standard error of the mixed vine entropy estimate in bits,
            scaled by the margin of a one-sided Gaussian confidence bound
            at level `1 - alpha`.

        Raises
        ------
        ValueError
            If the significance level `alpha` is not in the interval
            (0, 0.5), if `sem_tol` is not greater than 0 or if `mc_size` is
            not greater than 1.
        """
        if alpha <= 0 or alpha >= 0.5:
            raise ValueError("the significance level 'alpha' must be in the"
                             " interval (0, 0.5)")
        if np.isnan(sem_tol) or sem_tol <= 0:
            raise ValueError("the tolerance 'sem_tol' must be greater than 0")
        if mc_size < 2:
            raise ValueError("the number of samples 'mc_size' must be greater"
                             " than 1")
        # Gaussian confidence interval for sem_tol and level alpha
        conf = norm.ppf(1 - alpha)
        sem = np.inf
        ent = 0.0
        var_sum = 0.0
        k = 0
        # Ensure random_state progression
        if isinstance(random_state, (int, np.integer)):
            random_state = np.random.RandomState(random_state)
        while sem >= sem_tol:
            # Generate samples and calculate their log density
            logp = self.logpdf(
                self.rvs(size=mc_size, random_state=random_state))
            log2p = logp[np.isfinite(logp)] / np.log(2)
            # Monte-Carlo estimate of entropy
            ent_batch = -np.mean(log2p)
            k_batch = len(log2p)
            k += k_batch
            delta = ent_batch - ent
            ent += delta * k_batch / k
            var_sum += np.sum((-log2p - ent_batch) ** 2) \
                + delta ** 2 * (k - k_batch) * k_batch / k
            # Estimate scaled standard error
            sem = conf * np.sqrt(var_sum / (k * (k - 1)))
        return ent, sem

    def set_marginal(self, marginal_index, rv_mixed):
        """Set a marginal distribution.

        Sets a particular marginal distribution in the mixed vine tree for
        manual construction of a mixed vine model.

        Parameters
        ----------
        marginal_index : int
            The index of the marginal in the marginal layer.
        rv_mixed : `scipy.stats.distributions.rv_frozen`
            The marginal distribution to be inserted.

        Raises
        ------
        IndexError
            If the argument `marginal_index` is out of range.
        """
        marginal_layer = self._get_marginal_layer()
        if marginal_index < 0 \
                or marginal_index >= len(marginal_layer.marginals):
            raise IndexError("argument 'marginal_index' out of range")
        marginal_layer.marginals[marginal_index] = Marginal(rv_mixed)

    def set_copula(self, layer_index, copula_index, copula):
        """Set a pair-copula.

        Sets a particular pair-copula in the mixed vine tree for manual
        construction of a mixed vine model.

        Parameters
        ----------
        layer_index : int
            The index of the vine layer.
        copula_index : int
            The index of the copula in its layer.
        copula : Copula
            The copula to be inserted.

        Raises
        ------
        IndexError
            If the argument `layer_index` or the argument `copula_index` is
            out of range.
        """
        layer = self._get_marginal_layer()
        if layer_index < 1 or layer_index >= len(layer.marginals):
            raise IndexError("argument 'layer_index' out of range")
        for _ in range(layer_index):
            layer = layer.output_layer
        if copula_index < 0 or copula_index >= len(layer.copulas):
            raise IndexError("argument 'copula_index' out of range")
        layer.copulas[copula_index] = copula

    def is_continuous(self):
        """Determine which marginals are continuous.

        Returns
        -------
        array_like
            List of boolean values of length d, where d is the number of
            marginals and element i is `True` if marginal i is continuous.
        """
        return self.root.is_continuous()

    @staticmethod
    def fit(samples, is_continuous, trunc_level=None, do_refine=False,
            keep_order=False):
        """Fit the mixed vine to the given samples.

        Parameters
        ----------
        samples : array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.
        is_continuous : array_like
            List of boolean values of length d, where d is the number of
            marginals and element i is `True` if marginal i is continuous.
        trunc_level : int, optional
            Layer level to truncate the vine at.  Copulas in layers beyond
            are just independence copulas.  If the level is `None`, then
            the vine is not truncated.  (Default: `None`)
        do_refine : boolean, optional
            If `True`, then all pair-copula parameters are optimized
            jointly at the end.  (Default: `False`)
        keep_order : boolean, optional
            If `False`, then a heuristic is used to select the vine
            structure.  (Default: `False`)

        Returns
        -------
        vine : MixedVine
            The mixed vine with parameters fitted to `samples`.

        Raises
        ------
        ValueError
            If `samples` is not a non-empty matrix, or if the length of
            `is_continuous` does not match the number of marginals.
        """
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2:
            raise ValueError("'samples' must be a two-dimensional array")
        if samples.shape[0] == 0:
            raise ValueError("'samples' must not be empty")
        dim = samples.shape[1]
        if np.ndim(is_continuous) != 1 or len(is_continuous) != dim:
            raise ValueError("the length of 'is_continuous' must match the"
                             " number of marginals")
        vine = MixedVine(dim)
        if not keep_order:
            element_order = MixedVine._heuristic_element_order(samples)
            vine.root = MixedVine._construct_c_vine(element_order)
        vine.root.fit(samples, is_continuous, trunc_level)
        initial_params = vine.root.get_all_params()
        if do_refine and initial_params:
            # Refine copula parameters
            initial_params = np.array(initial_params, dtype=float)
            bnds = vine.root.get_all_bounds()
            penalty = np.log(np.finfo(float).tiny)

            def cost(params):
                """Calculate the cost of a set of copula parameters."""
                vine.root.set_all_params(params.tolist())
                vals = vine.logpdf(samples)
                return -np.sum(np.where(np.isfinite(vals), vals, penalty))

            initial_cost = cost(initial_params)
            result = minimize(cost, initial_params, method='SLSQP',
                              bounds=bnds)
            if np.all(np.isfinite(result.x)) \
                    and cost(result.x) <= initial_cost:
                vine.root.set_all_params(result.x.tolist())
            else:
                vine.root.set_all_params(initial_params.tolist())
        return vine

    def _get_marginal_layer(self):
        """Return the marginal layer of the MixedVine."""
        layer = self.root
        while not layer.is_marginal_layer():
            layer = layer.input_layer
        return layer

    @staticmethod
    def _heuristic_element_order(samples):
        """Find a heuristic element order.

        Finds an order of elements that heuristically facilitates vine
        modeling.  For this purpose, Kendall's tau is calculated between
        samples of pairs of elements and elements are scored according to
        the sum of absolute Kendall's taus of pairs the elements appear in.

        Parameters
        ----------
        samples : array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.

        Returns
        -------
        order : array_like
            Permutation of all element indices reflecting descending
            scores.
        """
        dim = samples.shape[1]
        # Score elements according to total absolute Kendall's tau
        score = np.zeros(dim)
        for i in range(1, dim):
            for j in range(i):
                tau = kendalltau(samples[:, i], samples[:, j]).correlation
                # tau is NaN for constant samples
                tau = np.nan_to_num(tau)
                score[i] += np.abs(tau)
                score[j] += np.abs(tau)
        # Get order indices for descending score
        order = score.argsort()[::-1]
        return order

    @staticmethod
    def _construct_c_vine(element_order):
        """Construct a c-vine.

        Constructs a c-vine tree without setting marginals or copulas.  The
        c-vine tree is constructed according to the input element order.
        The index of the element with the most important dependencies
        should come first in the input argument.

        Parameters
        ----------
        element_order : array_like
            Permutation of all element indices.

        Returns
        -------
        root : _VineLayer
            The root layer of the canonical vine tree.
        """
        dim = len(element_order)
        marginals = np.empty(dim, dtype=Marginal)
        layer = _VineLayer(marginals=marginals)
        identity_order = np.arange(dim - 1)
        for i in range(1, dim):
            if i == 1:
                order = element_order
            else:
                order = identity_order
            # For each successor layer, generate c-vine input indices
            input_indices = [np.array([order[0], order[j+1]])
                             for j in range(dim - i)]
            copulas = np.empty(len(input_indices), dtype=Copula)
            # Generate vine layer
            layer = _VineLayer(input_layer=layer,
                               input_indices=input_indices,
                               copulas=copulas)
        root = layer
        return root
