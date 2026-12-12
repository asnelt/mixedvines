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
"""Layer of a copula vine tree with mixed marginals.

Classes
-------
_VineLayer
    Layer of a copula vine tree.

"""
import numpy as np
from scipy.optimize import elementwise
from scipy.stats import uniform

from .copula import Copula, IndependenceCopula
from .marginal import Marginal


class _VineLayer:
    """Layer of a copula vine tree.

    A tree description in layers is advantageous, because most operations
    on the vine work in sweeps from layer to layer.

    Parameters
    ----------
    input_layer : _VineLayer, optional
        The layer providing input.  (Default: `None`)
    input_indices : array_like, optional
        Array of length n where n is the number of copulas in this layer.
        Each element in the array is a 2-tuple containing the left and
        right input indices of the respective pair-copula.  `None` if this
        is the marginal layer.
    marginals : array_like, optional
        List with the marginal distributions as elements.  `None` if this
        is not the marginal layer.
    copulas : array_like, optional
        List with the pair-copulas of this layer as elements.  `None` if
        this is the marginal layer.

    Attributes
    ----------
    input_layer : _VineLayer
        The layer providing input.
    output_layer : _VineLayer
        The output layer.
    input_indices : array_like
        Array with the input indices of the copulas.
    input_marginal_indices : array_like
        Array with the input indices of the marginals.
    marginals : array_like
        List with the marginal distributions of this layer as elements.
    copulas : array_like
        List with the pair-copulas of this layer as elements.
    """

    def __init__(self, input_layer=None, input_indices=None,
                 marginals=None, copulas=None):
        self.input_layer = input_layer
        self.output_layer = None
        if input_layer is not None:
            input_layer.output_layer = self
        self.input_indices = input_indices
        self.marginals = marginals
        self.copulas = copulas
        # Set indices of input marginals
        if input_indices is not None:
            if input_layer.is_marginal_layer():
                self.input_marginal_indices = input_indices
            else:
                self.input_marginal_indices = [np.array(
                    [input_layer.input_marginal_indices[i_ind[0]][1],
                     input_layer.input_marginal_indices[i_ind[1]][1]])
                    for i_ind in input_indices]
        else:
            self.input_marginal_indices = None

    def is_marginal_layer(self):
        """Determine whether the layer is the marginal layer.

        Returns
        -------
        boolean
            `True` if the layer is the marginal layer.
        """
        return self.input_layer is None

    def is_root_layer(self):
        """Determine whether the layer is the output layer.

        Returns
        -------
        boolean
            `True` if the layer is the root layer.
        """
        return self.output_layer is None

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
            Log of the probability density function evaluated at
            `samples`.
        """
        if samples.size == 0:
            return np.empty(0)
        if self.is_root_layer():
            res = self.densities(samples)
            return res['logpdf']
        return self.output_layer.logpdf(samples)

    def _marginal_densities(self, samples):
        """Evaluate marginal densities and CDFs.

        Parameters
        ----------
        samples : array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.

        Returns
        -------
        dictionary
            The densities and cumulative distribution functions.  Keys:
            `logpdf`: Equal to first element of `logp`.
            'logp': Log of the probability density function.
            'cdfp': Upper cumulative distribution functions.
            'cdfm': Lower cumulative distribution functions.
            'is_continuous': List of booleans where element i is `True` if
                             output element i is continuous.
        """
        logp = np.zeros(samples.shape)
        cdfp = np.zeros_like(logp)
        cdfm = np.zeros_like(logp)
        for k, marginal in enumerate(self.marginals):
            cdfp[:, k] = marginal.cdf(samples[:, k])
            if marginal.is_continuous:
                logp[:, k] = marginal.logpdf(samples[:, k])
            else:
                cdfm[:, k] = marginal.cdf(samples[:, k] - 1)
                with np.errstate(divide='ignore'):
                    logp[:, k] = np.log(np.maximum(0, cdfp[:, k] - cdfm[:, k]))
        cdfp = np.clip(cdfp, np.finfo(float).eps, 1 - np.finfo(float).eps)
        cdfm = np.clip(cdfm, np.finfo(float).eps, 1 - np.finfo(float).eps)
        return {'logpdf': logp[:, self.output_layer.input_indices[0][0]],
                'logp': logp, 'cdfp': cdfp, 'cdfm': cdfm,
                'is_continuous': self.is_continuous()}

    def densities(self, samples):
        """Compute densities and cumulative distribution functions.

        The computation is done layer by layer.

        Parameters
        ----------
        samples : array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.

        Returns
        -------
        dictionary
            The densities and cumulative distribution functions.  Keys:
            `logpdf`: Sum of the first elements of `logp` of all input
                      layers and this one.
            'logp': Log of the probability density function.
            'cdfp': Upper cumulative distribution functions.
            'cdfm': Lower cumulative distribution functions.
            'is_continuous': List of booleans where element i is `True` if
                             output element i is continuous.
        """
        if self.is_marginal_layer():
            return self._marginal_densities(samples)
        # Propagate samples to input_layer
        din = self.input_layer.densities(samples)
        # Prepare output density variables
        logp = np.zeros((samples.shape[0], len(self.copulas)))
        cdfp = np.zeros_like(logp)
        cdfm = np.zeros_like(logp)
        for k, copula in enumerate(self.copulas):
            logp[:, k], cdfp[:, k], cdfm[:, k] = self._copula_densities(
                copula, din, self.input_indices[k][0],
                self.input_indices[k][1])
        cdfp = np.clip(cdfp, np.finfo(float).eps, 1 - np.finfo(float).eps)
        cdfm = np.clip(cdfm, np.finfo(float).eps, 1 - np.finfo(float).eps)
        return {'logpdf': din['logpdf'] + logp[:, 0],
                'logp': logp, 'cdfp': cdfp, 'cdfm': cdfm,
                # This propagation of continuity is specific to the c-vine
                'is_continuous':
                    [din['is_continuous'][second_input]
                     for second_input in list(zip(*self.input_indices))[1]]}

    @staticmethod
    def _copula_densities(copula, din, i, j):
        """Compute densities and CDFs of a pair-copula for `densities`.

        Parameters
        ----------
        copula : Copula
            The pair-copula.
        din : dictionary
            The densities and cumulative distribution functions of the
            input layer in the format of `densities`.
        i : int
            Index of the left input of the pair-copula in `din`.
        j : int
            Index of the right input of the pair-copula in `din`.

        Returns
        -------
        logp : ndarray
            Log of the probability density function of the right input,
            conditioned on the left input.
        cdfp : ndarray
            Upper conditional cumulative distribution function.
        cdfm : ndarray
            Lower conditional cumulative distribution function.
        """
        logp = np.zeros(din['logp'].shape[0])
        cdfp = np.zeros_like(logp)
        cdfm = np.zeros_like(logp)
        cdfpp = np.array([din['cdfp'][:, i], din['cdfp'][:, j]]).T
        cdfpm = np.array([din['cdfp'][:, i], din['cdfm'][:, j]]).T
        cdfmp = np.array([din['cdfm'][:, i], din['cdfp'][:, j]]).T
        cdfmm = np.array([din['cdfm'][:, i], din['cdfm'][:, j]]).T
        isf = np.isfinite(din['logp'][:, i])
        # Distinguish between discrete and continuous inputs
        if din['is_continuous'][i] and din['is_continuous'][j]:
            cdfp = copula.ccdf(cdfpp, axis=0)
            logp = copula.logpdf(cdfpp) + din['logp'][:, j]
        elif not din['is_continuous'][i] and din['is_continuous'][j]:
            cdfp[~isf] = 0.0
            logp[~isf] = -np.inf
            with np.errstate(divide='ignore'):
                cdfp[isf] = np.exp(np.log(
                    np.maximum(0, copula.cdf(cdfpp[isf, :])
                               - copula.cdf(cdfmp[isf, :])))
                                   - din['logp'][isf, i])
                logp[isf] = np.log(
                    np.maximum(0, copula.ccdf(cdfpp[isf, :])
                               - copula.ccdf(cdfmp[isf, :]))
                    ) - din['logp'][isf, i] + din['logp'][isf, j]
        elif din['is_continuous'][i] and not din['is_continuous'][j]:
            cdfp = copula.ccdf(cdfpp, axis=0)
            cdfm = copula.ccdf(cdfpm, axis=0)
            with np.errstate(divide='ignore'):
                logp = np.log(np.maximum(0, cdfp - cdfm))
        else:
            cdfp[~isf] = 0.0
            cdfm[~isf] = 0.0
            with np.errstate(divide='ignore'):
                cdfp[isf] = np.exp(np.log(
                    np.maximum(0, copula.cdf(cdfpp[isf, :])
                               - copula.cdf(cdfmp[isf, :])))
                                   - din['logp'][isf, i])
                cdfm[isf] = np.exp(np.log(
                    np.maximum(0, copula.cdf(cdfpm[isf, :])
                               - copula.cdf(cdfmm[isf, :])))
                                   - din['logp'][isf, i])
                logp = np.log(np.maximum(0, cdfp - cdfm))
        return logp, cdfp, cdfm

    def build_curvs(self, urvs, curvs):
        """Build conditional states for `_make_dependent`.

        Parameters
        ----------
        urvs : array_like
            Uniform random variates to be made dependent by
            `_make_dependent`.
        curvs : dictionary
            Conditional states to be filled by `_make_dependent`.

        Returns
        -------
        urvs : array_like
            Dependent uniform random variates.
        curvs : dictionary
            Conditional states.
        """
        urvs, curvs = self._make_dependent(urvs, curvs)
        if self.is_marginal_layer():
            curv_index = self.output_layer.input_indices[0][0]
            curv = self.curv_ccdf(urvs[:, curv_index], curvs, curv_index)
        else:
            copula_index = 0
            curv_index = self.input_marginal_indices[copula_index][1]
            curv = self.curv_ccdf(urvs[:, curv_index], curvs, copula_index)
        for key, value in curv.items():
            curvs[key][:, curv_index] = value
        return urvs, curvs

    def curv_ccdf(self, sample, curvs, copula_index):
        """Generate a conditional state for `build_curvs`.

        Parameters
        ----------
        sample : ndarray
            Dependent uniform random variates of the element.
        curvs : dictionary
            Conditional states.
        copula_index : int
            Index of the copula to be used to generate the conditional
            state.  For the marginal layer, the index of the marginal.

        Returns
        -------
        curv : dictionary
            Conditional state of the element with keys 'logp', 'cdfp' and
            'cdfm'.
        """
        if self.is_marginal_layer():
            marginal = self.marginals[copula_index]
            if marginal.is_continuous:
                zeros = np.zeros_like(sample)
                return {'logp': zeros, 'cdfp': sample, 'cdfm': zeros}
            sample = marginal.ppf(sample)
            curv = {'cdfp': marginal.cdf(sample),
                    'cdfm': marginal.cdf(sample - 1)}
            with np.errstate(divide='ignore'):
                curv['logp'] = np.log(
                    np.maximum(0, curv['cdfp'] - curv['cdfm']))
        else:
            curv = self.input_layer.curv_ccdf(
                sample, curvs, self.input_indices[copula_index][1])
            imi = self.input_marginal_indices[copula_index]
            din = {key: np.array([curvs[key][:, imi[0]], curv[key]]).T
                   for key in curv}
            is_continuous = self.is_continuous()
            din['is_continuous'] = [is_continuous[imi[0]],
                                    is_continuous[imi[1]]]
            copula = self.copulas[copula_index]
            if all(din['is_continuous']):
                curv['cdfp'] = copula.ccdf(din['cdfp'], axis=0)
                return curv
            curv['logp'], curv['cdfp'], curv['cdfm'] = \
                self._copula_densities(copula, din, 0, 1)
        for key in ('cdfp', 'cdfm'):
            curv[key] = np.clip(curv[key], np.finfo(float).eps,
                                1 - np.finfo(float).eps)
        return curv

    def _make_dependent(self, urvs, curvs=None):
        """Make uniform random variates dependent for `rvs`.

        Introduces dependencies between the uniform random variates `urvs`
        according to the vine copula tree.

        Parameters
        ----------
        urvs : array_like
            Uniform random variates to be made dependent.
        curvs : dictionary, optional
            Conditional states to be filled by `build_curvs`.
            (Default: `None`)

        Returns
        -------
        urvs : array_like
            Dependent uniform random variates.
        curvs : dictionary
            Conditional states.
        """
        if curvs is None:
            curvs = {key: np.zeros(shape=urvs.shape)
                     for key in ('logp', 'cdfp', 'cdfm')}
        if not self.is_marginal_layer():
            urvs, curvs = self.input_layer.build_curvs(urvs, curvs)
        is_continuous = self.is_continuous()
        copula_index = 0
        layer = self
        while not layer.is_marginal_layer():
            imi = layer.input_marginal_indices[copula_index]
            copula = layer.copulas[copula_index]
            if is_continuous[imi[0]]:
                input_urvs = np.array([curvs['cdfp'][:, imi[0]],
                                       urvs[:, imi[1]]]).T
                urvs[:, imi[1]] = copula.ppcf(input_urvs, axis=0)
            elif not isinstance(copula, IndependenceCopula):
                curv = {key: curvs[key][:, imi[0]] for key in curvs}
                urvs[:, imi[1]] = self._discrete_ppcf(copula, curv,
                                                      urvs[:, imi[1]])
            copula_index = layer.input_indices[copula_index][1]
            layer = layer.input_layer
        return urvs, curvs

    @staticmethod
    def _discrete_ppcf(copula, curv, vals):
        """Invert a conditional CDF for a discrete conditioning element.

        Parameters
        ----------
        copula : Copula
            The pair-copula.
        curv : dictionary
            Conditional state of the left input.
        vals : ndarray
            Values of the conditional cumulative distribution function.

        Returns
        -------
        ndarray
            Right input of the pair-copula.
        """
        def deviation(urvs, cdfp, cdfm, logp, vals):
            """Calculate the deviation from `vals`."""
            upper = copula.cdf(np.array([cdfp, urvs]).T)
            lower = copula.cdf(np.array([cdfm, urvs]).T)
            return (upper - lower) * np.exp(-logp) - vals

        with np.errstate(invalid='ignore', over='ignore'):
            roots = elementwise.find_root(
                deviation, (0.0, 1.0),
                args=(curv['cdfp'], curv['cdfm'], curv['logp'], vals)).x
        return np.where(np.isfinite(roots), roots, vals)

    def rvs(self, size=1, random_state=None):
        """Generate random variates from the mixed vine.

        Currently assumes a c-vine structure.

        Parameters
        ----------
        size : int, optional
            The number of samples to generate.  (Default: 1)
        random_state : {None, int, `numpy.random.Generator`,
                        `numpy.random.RandomState`}, optional

            The random state to use for random variate generation.  `None`
            corresponds to the `RandomState` singleton.  For an `int`, a
            new `RandomState` is generated and seeded.  For a
            `RandomState` or `Generator`, the object is used.
            (Default: `None`)

        Returns
        -------
        array_like
            n-by-d matrix of samples where n is the number of samples and d
            is the number of marginals.
        """
        if self.is_root_layer():
            # Determine distribution dimension
            layer = self
            while not layer.is_marginal_layer():
                layer = layer.input_layer
            dim = len(layer.marginals)
            samples = uniform.rvs(size=[size, dim], random_state=random_state)
            samples, _ = self._make_dependent(samples)
            # Use marginals to transform dependent uniform samples
            for i, marginal in enumerate(layer.marginals):
                samples[:, i] = marginal.ppf(samples[:, i])
            return samples
        return self.output_layer.rvs(size=size, random_state=random_state)

    def fit(self, samples, is_continuous, trunc_level=None):
        """Fit the vine tree to the given samples.

        This method is supposed to be called on the output layer and will
        recurse to its input layers.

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

        Returns
        -------
        output_urvs : array_like
            The output uniform random variates of the layer.  Can be
            ignored if this is the output layer.
        """
        if self.is_marginal_layer():
            output_urvs = np.zeros(samples.shape)
            for i in range(samples.shape[1]):
                self.marginals[i] = Marginal.fit(samples[:, i],
                                                 is_continuous[i])
                output_urvs[:, i] = self.marginals[i].cdf(samples[:, i])
        else:
            input_urvs = self.input_layer.fit(samples, is_continuous,
                                              trunc_level)
            truncate = trunc_level is not None and \
                samples.shape[1] - len(self.input_indices) > trunc_level
            output_urvs = np.zeros((samples.shape[0], len(self.input_indices)))
            for i, i_ind in enumerate(self.input_indices):
                if truncate:
                    self.copulas[i] = IndependenceCopula()
                else:
                    self.copulas[i] = Copula.fit(input_urvs[:, i_ind])
                output_urvs[:, i] = self.copulas[i].ccdf(input_urvs[:, i_ind],
                                                         axis=0)
        return output_urvs

    def get_all_params(self):
        """Construct an array containing all copula parameters.

        Returns
        -------
        params : list
            A list containing all copula parameter values starting with the
            parameters of the first copula layer and continuing layer by
            layer.
        """
        if self.is_marginal_layer():
            params = []
        else:
            params = self.input_layer.get_all_params()
            for copula in self.copulas:
                if copula.theta is not None:
                    if np.ndim(copula.theta) == 0:
                        params.append(copula.theta)
                    else:
                        params = params + list(copula.theta)
        return params

    def set_all_params(self, params):
        """Set all copula parameters to the values stored in `params`.

        Parameters
        ----------
        params : list
            A list containing all copula parameter values starting with the
            parameters of the first copula layer and continuing layer by
            layer.
        """
        if not self.is_marginal_layer():
            for copula in reversed(self.copulas):
                if copula.theta is not None:
                    if np.ndim(copula.theta) == 0:
                        param_count = 1
                        copula.theta = params[-1]
                    else:
                        param_count = len(copula.theta)
                        copula.theta[:] = params[-param_count:]
                    params = params[:-param_count]
            self.input_layer.set_all_params(params)

    def get_all_bounds(self):
        """Collect the bounds of all copula parameters.

        Returns
        -------
        bnds : list
            A list of 2-tuples containing all copula parameter bounds
            starting with the parameters of the first copula layer and
            continuing layer by layer.  The first element of tuple i
            denotes the lower bound and the second element denotes the
            upper bound of parameter i.
        """
        if self.is_marginal_layer():
            bnds = []
        else:
            bnds = self.input_layer.get_all_bounds()
            for copula in self.copulas:
                for bnd in copula.theta_bounds():
                    bnds.append(bnd)
        return bnds

    def is_continuous(self):
        """Determine which marginals are continuous.

        Returns
        -------
        vals : array_like
            List of boolean values of length d, where d is the number of
            marginals and element i is `True` if marginal i is continuous.
        """
        if self.is_marginal_layer():
            vals = [marginal.is_continuous for marginal in self.marginals]
            return vals
        return self.input_layer.is_continuous()
