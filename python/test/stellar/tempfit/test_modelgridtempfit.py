import os
import numpy as np
import numpy.testing as npt
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core.sampling import Parameter, NormalDistribution, UniformDistribution
from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler
from pfs.ga.pfsspec.stellar.tempfit import ModelGridTempFit, ModelGridTempFitState, ModelGridTempFitTrace, TempFitFlag

from .tempfittestbase import TempFitTestBase

class TestModelGridTempFit(TempFitTestBase):
    
    def get_tempfit(self,
                    flux_correction=False,
                    use_priors=False,
                    **kwargs):
        
        trace = ModelGridTempFitTrace()

        tempfit = ModelGridTempFit(trace=trace, correction_model=None)
        
        tempfit.mcmc_burnin = 5       # Just a few MCMC steps to make it fast
        tempfit.mcmc_samples = 5
        tempfit.params_0 = kwargs
        tempfit.template_resampler = FluxConservingResampler()
        tempfit.template_grids = {
            # 'b': self.get_bosz_grid(),
            # 'mr': self.get_bosz_grid()
            'b': self.get_gk2025_grid(),
            'mr': self.get_gk2025_grid()
        }

        if use_priors:
            tempfit.rv_prior = lambda rv: -(rv - self.rv_real)**2 / 100**2
            tempfit.params_priors = {
                'T_eff': lambda T_eff: -(T_eff - 4500)**2 / 300**2
            }
        else:
            tempfit.rv_prior = None
            tempfit.params_priors = None

        tempfit.params_fixed = {
            'C_M': 0,
            'a_M': 0
        }

        return tempfit

    def init_tempfit_state(self, tempfit, specs, temps):
        return ModelGridTempFitState(specs, temps)
    
    def test_get_normalization(self):
        tempfit = self.get_tempfit()
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C=0, C_M=0)
        spec = self.get_observation(rv=125)

        state = self.init_tempfit_state(tempfit, {'mr': spec}, {'mr': temp})

        # Provide the templates
        spec_norm, temp_norm, spec_norm_exp = tempfit.get_normalization(state, {'mr': spec}, {'mr': temp})

        # Provide the template parameters
        spec_norm, temp_norm, spec_norm_exp = tempfit.get_normalization(state, {'mr': spec}, M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C=0, C_M=0)
    
    def test_get_param_packing_functions_params(self):
        tempfit = self.get_tempfit()

        params_scalar = { 'T_eff': 5000.0, 'M_H': -1.0, 'log_g': 1.0 }
        params_vector = { 'T_eff': np.array([5000.0, 5200.0]), 'M_H': np.array([-1.0, -2.0]), 'log_g': np.array([1.0, 1.5]) }
        params_free = [ 'T_eff', 'M_H', 'log_g' ]
        params_fixed = { 'a_M': 0.0 }

        pack_params, unpack_params, pack_bounds = tempfit._get_param_packing_functions_params(params_free, mode='params')

        pp = pack_params(params_scalar)
        params = unpack_params(pp)
        self.assertEqual((1, 3), pp.shape)
        self.assertEqual(params_scalar, params)

        pp = pack_params(params_vector)
        params = unpack_params(pp)
        self.assertEqual((2, 3), pp.shape)
        for k in params:
            npt.assert_equal(params_vector[k], params[k])

    def test_get_param_packing_functions(self):
        tempfit = self.get_tempfit()

        rv_scalar = 100.0                                   # Single RV
        rv_vector = np.array([100.0, 90.0])                 # Vector or RVs

        a_scalar = np.array(1.0)                            # Single amplitude
        a_vector = np.array([0.9, 0.8])                     # Two amplitudes
        aa_scalar = np.array([[1.0, 0.5, 0.2, 0.1]])        # Vector of four amplitudes
        aa_vector = np.array([[0.9, 0.8, 0.7, 0.6, 0.5], [1.0, 0.5, 0.2, 0.1, 0.0]])

        params_scalar = { 'T_eff': 5000.0, 'M_H': -1.0, 'log_g': 1.0 }
        params_vector = { 'T_eff': np.array([5000.0, 5200.0]), 'M_H': np.array([-1.0, -2.0]), 'log_g': np.array([1.0, 1.5]) }
        params_free = [ 'T_eff', 'M_H', 'log_g' ]
        params_fixed = { 'a_M': 0.0 }

        pack_params, unpack_params, pack_bounds = tempfit.get_param_packing_functions(params_free=params_free, mode='a_params_rv')

        pp = pack_params(a_scalar, params_scalar, rv_scalar)
        a, params, rv = unpack_params(pp)
        self.assertEqual((1, 5), pp.shape)
        self.assertEqual(rv_scalar, rv)
        for k in params:
            self.assertEqual(params_scalar[k], params[k])
        self.assertEqual(a_scalar, a)

        pp = pack_params(aa_vector, params_vector, rv_vector)
        a, params, rv = unpack_params(pp)
        self.assertEqual((2, 9), pp.shape)
        npt.assert_equal(rv_vector, rv)
        for k in params:
            npt.assert_equal(params_vector[k], params[k])
        npt.assert_equal(aa_vector, a)

        pp = pack_params(aa_scalar, params_scalar, rv_scalar)
        a, params, rv = unpack_params(pp)
        self.assertEqual((1, 8), pp.shape)
        npt.assert_equal(rv_scalar, rv)
        for k in params:
            npt.assert_equal(params_scalar[k], params[k])
        npt.assert_equal(aa_scalar[0], a)

    def test_calculate_params_conv(self):
        tempfit = self.get_tempfit()

        # Covariance of C, M_H and log_g, the last two are correlated with C
        sigma = { 'M_H': 0.1, 'T_eff': 50.0, 'log_g': 0.25, 'C': 0.2, 'v_los': 1.0 }
        corr = { ('C', 'log_g'): -0.8, ('C', 'M_H'): -0.4 }

        def get_cov(params):
            return np.array([[ sigma[p] * sigma[q] * (1.0 if p == q else corr.get((p, q), corr.get((q, p), 0.0)))
                               for q in params ] for p in params ])

        def calculate(log_g=1.25, cov_params=[ 'M_H', 'T_eff', 'log_g', 'C', 'v_los' ], cov=None, fixed=[]):
            state = ModelGridTempFitState()
            state.params_fit = { 'M_H': -2.0, 'T_eff': 4500.0, 'log_g': log_g, 'C': -0.1, 'a_M': 0.0 }
            state.params_free = [ p for p in state.params_fit if p not in fixed + [ 'a_M' ] ]
            state.params_scale = { p: 1.0 for p in state.params_fit }
            state.params_flags = { p: TempFitFlag.OK for p in state.params_fit }
            state.params_flags['C'] = TempFitFlag.PARAMEDGE
            state.params_flags['log_g'] = TempFitFlag.UNLIKELYPRIOR
            state.cov_params = cov_params
            state.cov = cov if cov is not None else get_cov(cov_params)
            tempfit.calculate_params_conv(state)
            self.assertEqual([ 'C_M' ], list(state.params_conv))
            self.assertEqual({ 'C_M': TempFitFlag.PARAMEDGE }, state.params_conv_flags)
            return state.params_conv['C_M'], state.params_conv_err['C_M']

        # Calculate the expected error from the slopes over one sigma
        def get_expected(log_g, params):
            grid = self.get_gk2025_grid()
            def conv(M_H, log_g, C):
                return grid.convert_params({ 'M_H': M_H, 'log_g': min(log_g, 5.0), 'C': C })['C_M']
            d = {
                'C': 1.0,
                'M_H': (conv(-1.9, log_g, 0.0) - conv(-2.1, log_g, 0.0)) / 0.2,
                'log_g': (conv(-2.0, log_g + 0.25, 0.0) - conv(-2.0, log_g - 0.25, 0.0)) / 0.5
            }
            J = np.array([ d[p] for p in params ])
            return np.sqrt(J @ get_cov(params) @ J)

        # Giant, the error of C is partly canceled by the error of log_g
        value, err = calculate()
        self.assertAlmostEqual(-0.6, value)
        self.assertAlmostEqual(get_expected(1.25, [ 'C', 'M_H', 'log_g' ]), err)
        self.assertLess(err, sigma['C'])

        # The order of the covariance matrix doesn't matter
        self.assertAlmostEqual(err, calculate(cov_params=[ 'v_los', 'C', 'log_g', 'T_eff', 'M_H' ])[1])

        # Dwarf, the same as C, also at the limit of the grid
        for log_g in [ 4.5, 5.0 ]:
            value, err = calculate(log_g=log_g)
            self.assertAlmostEqual(-0.1, value)
            self.assertAlmostEqual(sigma['C'], err)

        # A parameter is missing from the covariance matrix
        cov_params = [ 'M_H', 'T_eff', 'C', 'v_los' ]
        self.assertTrue(np.isnan(calculate(cov_params=cov_params)[1]))

        # The missing parameter has no effect on C_M
        self.assertAlmostEqual(sigma['C'], calculate(log_g=4.5, cov_params=cov_params)[1])
        self.assertTrue(np.isfinite(calculate(cov_params=[ 'M_H', 'log_g', 'C', 'v_los' ])[1]))

        # The missing parameter is fixed
        self.assertAlmostEqual(get_expected(1.25, [ 'C', 'M_H' ]), calculate(cov_params=cov_params, fixed=[ 'log_g' ])[1])

        # The covariance matrix could not be calculated
        value, err = calculate(cov=np.full((5, 5), np.nan))
        self.assertAlmostEqual(-0.6, value)
        self.assertTrue(np.isnan(err))
