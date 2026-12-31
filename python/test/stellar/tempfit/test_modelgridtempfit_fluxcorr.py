import os
import numpy as np
import numpy.testing as npt
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core.sampling import Parameter, NormalDistribution, UniformDistribution
from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler
from pfs.ga.pfsspec.stellar.tempfit import ModelGridTempFit, ModelGridTempFitState, ModelGridTempFitTrace
from pfs.ga.pfsspec.stellar.tempfit import FluxCorr, EXTINCTION_MODELS, TempFitFlag
from pfs.ga.pfsspec.stellar.fluxcorr import PolynomialFluxCorrection

from .tempfittestbase import TempFitTestBase


class ModelGridTempFitTraceTest(ModelGridTempFitTrace):
    def __init__(self):
        super().__init__()


class TestModelGridTempFitFluxCorr(TempFitTestBase):
    
    def get_tempfit(self,
                    flux_correction=False,
                    use_priors=False,
                    **kwargs):
        
        trace = ModelGridTempFitTraceTest()

        fluxcorr = FluxCorr()
        if flux_correction:
            fluxcorr.use_flux_corr = True
            fluxcorr.flux_corr_type = PolynomialFluxCorrection
        else:
            fluxcorr.use_flux_corr = False

        tempfit = ModelGridTempFit(trace=trace, correction_model=fluxcorr)
        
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

        if flux_correction:
            tempfit.use_flux_corr = True
            tempfit.flux_corr_type = PolynomialFluxCorrection

        if use_priors:
            tempfit.rv_prior = lambda rv: -(rv - self.rv_real)**2 / 100**2
            tempfit.params_priors = {
                'T_eff': lambda T_eff: -(T_eff - 4500)**2 / 300**2
            }
        else:
            tempfit.rv_prior = None
            tempfit.params_priors = None

        tempfit.rv_step = 5
        tempfit.params_steps = {
            'T_eff': 100,
            'log_g': 0.5,
            'M_H': 0.2,
            'C': 0.0,
            'C_M': 0.0,
            'a_M': 0.0
        }

        tempfit.params_fixed = {
            'C': 0,
            'C_M': 0,
            'a_M': 0
        }

        return tempfit

    def init_tempfit_state(self, tempfit, specs, temps):
        return ModelGridTempFitState(specs, temps)

    def tempfit_test_helper(self,
                            ax,
                            flux_correction,
                            normalize,
                            convolve_template,
                            multiple_arms,
                            multiple_exp,
                            use_priors=False,
                            calculate_log_L=False,
                            fit_lorentz=False,
                            guess_rv=False,
                            fit_rv=False,
                            calculate_error=False):

        (tempfit, state, rv_real, specs, temps, psfs,
         phi_shape, chi_shape, params_0) = self.get_initialized_tempfit(
            flux_correction=flux_correction,
            normalize=normalize,
            convolve_template=convolve_template,
            multiple_arms=multiple_arms,
            multiple_exp=multiple_exp,
            use_priors=use_priors
        )

        tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)

        ax.axvline(rv_real, color='r', label='rv real')

        if calculate_log_L:
            def calculate_log_L_helper(rv, shape):
                if np.shape(rv) == ():
                    # Tests specific to FluxCorr correction model
                    pp_specs = tempfit.preprocess_spectra(state, specs)
                    pp_temps = tempfit.preprocess_templates(state, specs, temps, rv)
                    log_L, phi, chi, ndf = tempfit.correction_model.eval_log_L(pp_specs, pp_temps, return_phi_chi=True)
                    a = tempfit.correction_model.eval_a(phi, chi)

                    self.assertEqual(shape, np.shape(log_L))
                    self.assertEqual(shape + phi_shape, np.shape(phi))
                    self.assertEqual(shape + chi_shape, np.shape(chi))

                    # Do not specify the templates here
                    log_L = tempfit.calculate_log_L(state, specs, None, rv, params=params_0)
                    log_L = tempfit.calculate_log_L(state, specs, None, rv, a=a, params=params_0)

                tempfit.calculate_log_L(state, specs, temps, rv, params=params_0)
        
            # Test with scalar
            rv = 100
            calculate_log_L_helper(rv, ())
            
            # Test with vector
            rv = np.linspace(-300, 300, 31)
            calculate_log_L_helper(rv, rv.shape)
            
        if fit_lorentz or guess_rv or fit_rv or calculate_error:
            rv = np.linspace(-300, 300, 31)
            log_L, phi, chi, ndf = tempfit.calculate_log_L(state, specs, temps, rv)
            pp, _ = tempfit.fit_lorentz(rv, log_L)

            y1 = tempfit.lorentz(rv, *pp)

            ax.plot(rv, log_L, 'o')
            ax.plot(rv, y1, '-')
  
        if guess_rv or fit_rv or calculate_error:
            _, _, rv0, lL0 = tempfit.guess_rv(specs, temps)
            ax.axvline(rv0, color='k', label='rv guess')

    def test_init_correction_model(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)
        
        # Test different types of freedom
        model = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=False, per_exp=False,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(1, len(model))
        self.assertIsInstance(model[0], PolynomialFluxCorrection)

        model = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=False, per_exp=True,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(2, len(model))
        self.assertIsInstance(model[0], PolynomialFluxCorrection)

        model = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=True, per_exp=False,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(2, len(model))
        self.assertIsInstance(model[0], PolynomialFluxCorrection)

        model = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=True, per_exp=True,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(4, len(model))
        self.assertIsInstance(model[0], PolynomialFluxCorrection)

    def test_get_coeff_count(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)

        # arms: 2
        # exposures: 2
        # degree = 5

        gt = [
            [ False, False, False, False, 1, 5 ],
            [ False, False, False, True, 1, 10 ],
            [ False, False, True, False, 1, 10 ],
            [ False, False, True, True, 1, 20 ],
            [ False, True, False, False, 2, 5 ],
            [ False, True, False, True, 2, 10 ],
            [ False, True, True, False, 2, 10 ],
            [ False, True, True, True, 2, 20 ],
            [ True, False, False, False, 2, 5 ],
            [ True, False, False, True, 2, 10 ],
            [ True, False, True, False, 2, 10 ],
            [ True, False, True, True, 2, 20 ],
            [ True, True, False, False, 4, 5 ],
            [ True, True, False, True, 4, 10 ],
            [ True, True, True, False, 4, 10 ],
            [ True, True, True, True, 4, 20 ],
        ]

        # Test different types of freedom
        for i, [tempfit.amplitude_per_arm, tempfit.amplitude_per_exp,
                tempfit.correction_model.flux_corr_per_arm, tempfit.correction_model.flux_corr_per_exp,
                gt_amp_count, gt_coeff_count] in enumerate(gt):
            
            tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)
            amp_count = tempfit.get_amp_count(specs)
            coeff_count = tempfit.correction_model.get_coeff_count()

            self.assertEqual(gt_amp_count, amp_count)
            self.assertEqual(gt_coeff_count, coeff_count)        

    def test_calculate_log_L(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, ax = plt.subplots(1, 1)

        for config in configs:
            self.tempfit_test_helper(ax, **config, calculate_log_L=True)

        self.save_fig(f)

    def tempfit_fit_rv_test_helper(self,
                                 ax,
                                 flux_correction, normalize, convolve_template,
                                 multiple_arms, multiple_exp,
                                 use_priors, rv_fixed=False):
        
        (rvfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0) = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors
            )

        ax.axvline(rv_real, color='r', label='rv real')

        res = rvfit.fit_rv(specs,
                           rv_0=rv_real + 10,
                           rv_bounds=(rv_real - 100, rv_real + 100),
                           rv_fixed=rv_fixed,
                           params_0=params_0)
                
        ax.axvline(res.rv_fit, color='b', label='rv fit')
        ax.axvline(res.rv_fit - res.rv_err, color='b')
        ax.axvline(res.rv_fit + res.rv_err, color='b')

        # TODO: create a log_L map instead?
        # # rvv = np.linspace(rv_real - 10 * rv_err, rv_real + 10 * rv_err, 101)
        # rvv = np.linspace(rv - 0.001, rv + 0.001, 101)
        # log_L, phi, chi, ndf = rvfit.calculate_log_L(specs, temps, rvv)
        # ax.plot(rvv, log_L, '.')
        # ax.set_xlim(rvv[0], rvv[-1])

        ax.set_title(f'RV={rv_real:.2f}, RF_fit={res.rv_fit:.3f}+/-{res.rv_err:.3f}')
        # ax.set_xlim(rv_real - 50 * rv_err, rv_real + 50 * rv_err)

    def tempfit_run_ml_test_helper(self,
                                 ax,
                                 flux_correction, normalize, convolve_template,
                                 multiple_arms, multiple_exp,
                                 use_priors, rv_fixed=False):
        
        (rvfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0) = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors
            )

        ax.axvline(rv_real, color='r', label='rv real')

        state = rvfit.init_state(specs,
                           rv_0=rv_real + 10,
                           rv_bounds=(rv_real - 100, rv_real + 100),
                           rv_fixed=rv_fixed,
                           params_0=params_0)
        res, state = rvfit.run_ml(state)
        if not rv_fixed:
            res, state = rvfit.polish_rv_ml(state)
        res, state = rvfit.calculate_error_ml(state)
        res, state = rvfit.calculate_jac_ml(state)
        res, state = rvfit.calculate_cov_ml(state)
        res, state = rvfit.finish_ml(state)
                
        ax.axvline(res.rv_fit, color='b', label='rv fit')
        ax.axvline(res.rv_fit - res.rv_err, color='b')
        ax.axvline(res.rv_fit + res.rv_err, color='b')

        # TODO: create a log_L map instead?
        # # rvv = np.linspace(rv_real - 10 * rv_err, rv_real + 10 * rv_err, 101)
        # rvv = np.linspace(rv - 0.001, rv + 0.001, 101)
        # log_L, phi, chi, ndf = rvfit.calculate_log_L(specs, temps, rvv)
        # ax.plot(rvv, log_L, '.')
        # ax.set_xlim(rvv[0], rvv[-1])

        ax.set_title(f'RV={rv_real:.2f}, RF_fit={res.rv_fit:.3f}+/-{res.rv_err:.3f}')
        # ax.set_xlim(rv_real - 50 * rv_err, rv_real + 50 * rv_err)

    def test_calculate_flux_scale(self):
        params = dict(M_H=-1.5, T_eff=4000, log_g=2.5, a_M=0, C=0, C_M=0)
        scale = 2.5e-22

        tempfit = self.get_tempfit(flux_correction=True, **params)
        grid = tempfit.template_grids['b']
        tempfit.synthmag_filters = self.get_test_filters()
        tempfit.synthmag_grids = { 'hsc': { band: grid for band in tempfit.synthmag_filters['hsc'] } }
        temp = grid.interpolate_model(**params)
        fluxes = self.get_test_fluxes(tempfit.synthmag_filters, temp, scale)

        s, s_err = tempfit.calculate_flux_scale(fluxes, params=params)
        npt.assert_allclose(s, scale, rtol=1e-10)
        npt.assert_allclose(s_err, 0.02 * scale / np.sqrt(3), rtol=1e-10)

        # The likelihood is the highest at the temperature of the template
        log_L = [ tempfit.eval_synth_flux_log_L(fluxes, 0.0, None, { **params, 'T_eff': T_eff }) for T_eff in [ 3900, 4000, 4100 ] ]
        self.assertEqual(1, np.argmax(log_L))
        self.assertEqual(0.0, np.round(log_L[1], 10))

        # Extinction is applied to the templates before calculating the synthetic fluxes, once only
        tempfit.extinction_model = EXTINCTION_MODELS['default']()
        ext_curve = tempfit.extinction_model.eval_extinction_single(temp)
        tempfit.extinction_model.apply_extinction_single(temp, 0.1, ext_curve)
        reddened = self.get_test_fluxes(tempfit.synthmag_filters, temp, scale)
        self.assertLess(reddened['hsc']['g'][0], 0.8 * fluxes['hsc']['g'][0])
        s, _ = tempfit.calculate_flux_scale(reddened, params=params, ebv=0.1)
        npt.assert_allclose(s, scale, rtol=1e-10)

        # Bands without a grid are skipped
        tempfit.synthmag_grids['hsc']['r'] = None
        res = tempfit.eval_synth_fluxes(fluxes, params=params)
        self.assertEqual(['g', 'i'], list(res['hsc'].keys()))

    def test_fit_rv(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.tempfit_fit_rv_test_helper(ax, **config)

        self.save_fig(f)

    def test_run_ml(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.tempfit_run_ml_test_helper(ax, **config)

        self.save_fig(f)

    def test_run_ml_rv_fixed(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.tempfit_run_ml_test_helper(ax, rv_fixed=True, **config)

        self.save_fig(f)

    def rvfit_run_mcmc_test_helper(self, ax, flux_correction, normalize, convolve_template, multiple_arms, multiple_exp, use_priors):
        
        (tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0) = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors
            )

        params_steps = { p: v * 0.01 for p, v in params_0.items() }

        ax.axvline(rv_real, color='r', label='rv real')

        tempfit.mcmc_burnin = 5
        tempfit.mcmc_samples = 5
        res = tempfit.run_mcmc(specs,
                               rv_0=rv_real + 10,
                               rv_bounds=(rv_real - 100, rv_real + 100),
                               rv_step=2,
                               params_0=params_0,
                               params_steps=params_steps)

        ax.plot(res.rv_mcmc.ravel(), res.params_mcmc['T_eff'].ravel(), '.')

    def test_template_interpolation(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)
        tempfit, state = self.get_noiseless_state(params, photometry=True)
        state.rv_step = 1.0
        state.params_steps = state.params_scale
        self.assertIsNone(tempfit.template_interpolation)

        # Linear is the default
        cubic = dict(interpolation='cubic', cubic_params=['T_eff', 'log_g'])
        grid = tempfit.template_grids['b']
        kwargs = dict(psf=tempfit.template_psf['b'] if tempfit.template_psf is not None else None,
                      wlim=state.template_wlim['b'], **params)
        temp, _ = tempfit.get_templates(state, state.spectra, params)
        np.testing.assert_array_equal(grid.interpolate_model(**kwargs).flux, temp['b'].flux)

        tempfit.template_interpolation = cubic['interpolation']
        tempfit.template_cubic_params = cubic['cubic_params']
        temp, _ = tempfit.get_templates(state, state.spectra, params)
        np.testing.assert_array_equal(grid.interpolate_model(**cubic, **kwargs).flux, temp['b'].flux)
        self.assertFalse(np.array_equal(grid.interpolate_model(**kwargs).flux, temp['b'].flux))

        # The method is used everywhere, also by the optimizers and for the photometry
        methods = set()
        for grid in tempfit.template_grids.values():
            def interpolate_model(*args, interpolate_model=grid.interpolate_model, **kwargs):
                methods.add((kwargs['interpolation'], tuple(kwargs['cubic_params'])))
                return interpolate_model(*args, **kwargs)

            grid.interpolate_model = interpolate_model

        def optimizer(x_0, steps, bounds, llh, *args, **kwargs):
            llh(x_0)
            return x_0, TempFitFlag.OK

        tempfit.optimize_nelder_mead = optimizer
        tempfit.optimize_gradient = optimizer

        state.params_priors = {}
        for step in [ tempfit.guess_T_eff_ml,
                      lambda state: tempfit.run_ml(state, method='Nelder-Mead'),
                      lambda state: tempfit.run_ml(state, method='gradient'),
                      tempfit.calculate_cov_ml,
                      tempfit.finish_ml ]:
            methods.clear()
            step(state)
            self.assertEqual({ ('cubic', ('T_eff', 'log_g')) }, methods)

        # Wrong settings raise an exception
        tempfit.template_cubic_params = ['T_Eff']
        with self.assertRaises(ValueError):
            tempfit.get_templates(state, state.spectra, params)

    def test_run_ml_failed(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)
        tempfit, state = self.get_noiseless_state(params)
        state.rv_step = 1.0
        state.params_steps = state.params_scale
        failed = TempFitFlag.NOCONVERGE | TempFitFlag.BADCONVERGE
        mask = failed | TempFitFlag.MAXITER

        def optimizer(shift, flags):
            return lambda x_0, *args, **kwargs: (x_0 + shift, flags)

        # The first result is kept even if the optimizer fails
        tempfit.optimize_nelder_mead = optimizer(0.1, TempFitFlag.NOCONVERGE)
        res, state = tempfit.run_ml(state, method='Nelder-Mead')
        params_fit, rv_fit = res.params_fit, res.rv_fit
        self.assertEqual(failed, res.flags & mask)

        # The second result is dropped if the optimizer fails and log L is worse. The starting point
        # is the best fit, so any step makes log L worse.
        for flag in [ TempFitFlag.NOCONVERGE, TempFitFlag.MAXITER ]:
            tempfit.optimize_gradient = optimizer(0.2, flag)
            res, state = tempfit.run_ml(state, method='gradient', keep_failed=False)
            self.assertEqual(params_fit, res.params_fit)
            self.assertEqual(rv_fit, res.rv_fit)
            self.assertEqual(failed, res.flags & mask)

        # It is kept if log L is better, but the flags still tell that no optimizer succeeded
        state.params_0 = { **params, 'T_eff': 4080 }
        state.rv_0 = 100.0
        step = np.array([ (4050 - 4080) / state.params_scale[p] if p == 'T_eff' else 0.0 for p in state.params_free ] + [ 0.0 ])
        tempfit.optimize_gradient = optimizer(step, TempFitFlag.NOCONVERGE)
        res, state = tempfit.run_ml(state, method='gradient', keep_failed=False)
        self.assertAlmostEqual(4050, res.params_fit['T_eff'], places=6)
        self.assertEqual(failed, res.flags & mask)
        params_fit = res.params_fit

        # When it succeeds, the flags of the first are cleared
        tempfit.optimize_gradient = optimizer(0.2, TempFitFlag.OK)
        res, state = tempfit.run_ml(state, method='gradient', keep_failed=False)
        self.assertNotEqual(params_fit['T_eff'], res.params_fit['T_eff'])
        self.assertEqual(0, res.flags & mask)

        # A failed second fit doesn't invalidate a good first one
        params_fit = res.params_fit
        tempfit.optimize_gradient = optimizer(0.3, TempFitFlag.NOCONVERGE)
        res, state = tempfit.run_ml(state, method='gradient', keep_failed=False)
        self.assertEqual(params_fit, res.params_fit)
        self.assertEqual(0, res.flags & mask)

    def test_check_bounds_edge(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)
        tempfit, state = self.get_noiseless_state(params)
        state.params_scale = dict(M_H=0.05, T_eff=50, log_g=0.1, a_M=0.05, C=0.1)
        bounds = state.params_bounds
        rv_bounds = state.rv_bounds

        for p, flag in [ ('M_H', TempFitFlag.BADCONVERGE), ('T_eff', TempFitFlag.BADCONVERGE),
                         ('log_g', TempFitFlag.BADCONVERGE), ('a_M', TempFitFlag.OK) ]:

            state.params_bounds = { **bounds, p: (params[p], params[p] + 1) }
            tempfit.check_bounds_edge(state)
            self.assertEqual([ p ], [ q for q in state.params_flags if state.params_flags[q] & TempFitFlag.PARAMEDGE ])
            self.assertEqual(flag, state.flags & TempFitFlag.BADCONVERGE)

        # The tolerance is 0.1 times the scale of the parameter, for the bounds and for the prior
        for p in [ 'M_H', 'T_eff', 'log_g', 'a_M' ]:
            for d, edge in [ (0.05, True), (0.2, False) ]:
                limits = (params[p] - d * state.params_scale[p], params[p] + 100 * state.params_scale[p])
                for b, prior in [ (limits, None), (None, UniformDistribution(*limits)), (None, UniformDistribution(-limits[1], -limits[0])) ]:
                    state.params_bounds = { **bounds, p: b }
                    state.params_priors = { p: prior }
                    state.params_fit = { **params, p: -params[p] } if prior is not None and prior.max == -limits[0] else dict(params)
                    tempfit.check_bounds_edge(state)
                    self.assertEqual(edge, bool(state.params_flags[p] & TempFitFlag.PARAMEDGE))

        state.params_fit = dict(params)
        state.params_priors = None

        state.params_bounds = bounds
        for d, edge in [ (0.05, True), (0.2, False) ]:
            state.rv_bounds = (state.rv_fit - d * state.rv_scale, state.rv_fit + 100)
            tempfit.check_bounds_edge(state)
            self.assertEqual(edge, bool(state.rv_flags & TempFitFlag.PARAMEDGE))

        state.params_bounds = bounds
        state.rv_bounds = (state.rv_fit, state.rv_fit + 100)
        tempfit.check_bounds_edge(state)
        self.assertEqual(TempFitFlag.PARAMEDGE, state.rv_flags)
        self.assertEqual(TempFitFlag.BADCONVERGE, state.flags & TempFitFlag.BADCONVERGE)

        # Flags are cleared when the parameter is not at the edge anymore
        state.rv_bounds = rv_bounds
        tempfit.check_bounds_edge(state)
        self.assertEqual(TempFitFlag.OK, state.rv_flags)
        self.assertEqual(TempFitFlag.OK, state.flags & TempFitFlag.BADCONVERGE)

        # An unlikely prior is a warning only
        state.params_priors = { 'log_g': NormalDistribution(-10, 0.1) }
        tempfit.check_prior_unlikely(state)
        tempfit.check_bounds_edge(state)
        self.assertEqual(TempFitFlag.UNLIKELYPRIOR, state.params_flags['log_g'])
        self.assertEqual(TempFitFlag.OK, state.flags & TempFitFlag.BADCONVERGE)

    def test_guess_rv_ml_multimodal(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)
        for peak_gap, multimodal in [ (0.4, False), (0.6, True) ]:
            tempfit, state = self.get_noiseless_state(params)
            tempfit.RV_peak_gap = peak_gap
            tempfit.RV_peak_distance = 123
            tempfit.calculate_peak_gap = lambda x, log_L, distance: 0.5 if distance == 123 else None
            state, _, _ = tempfit.guess_rv_ml(state, method='max')
            self.assertEqual(TempFitFlag.GUESSMULTIMODAL if multimodal else 0,
                             state.flags & TempFitFlag.GUESSMULTIMODAL)
            self.assertIsNone(state.templates)

    def test_guess_T_eff_ml_multimodal(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)
        for peak_gap, multimodal in [ (0.4, False), (0.6, True) ]:
            tempfit, state = self.get_noiseless_state(params, photometry=True)
            state.params_priors = {}
            tempfit.T_eff_peak_gap = peak_gap
            tempfit.T_eff_peak_distance = 123
            tempfit.calculate_peak_gap = lambda x, log_L, distance: 0.5 if distance == 123 else None
            state, _, _, _ = tempfit.guess_T_eff_ml(state)
            self.assertEqual(TempFitFlag.GUESSMULTIMODAL if multimodal else 0,
                             state.flags & TempFitFlag.GUESSMULTIMODAL)

    def test_run_mcmc(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.rvfit_run_mcmc_test_helper(ax, **config)

        self.save_fig(f)

    def test_calculate_fisher(self):

        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
                self.get_initialized_tempfit(**config)
            
            state = tempfit.init_state(specs, rv_0=rv_real)
            res, state = tempfit.run_ml(state)

            F = {}
            C = {}
            err = {}
            for mode, method in zip([
                    'full',
                    'params_rv',
                    'rv',
                    # 'full',
                    # 'params_rv',
                    # 'rv',
                ], [
                    'hessian',
                    'hessian',
                    'hessian',
                    # 'emcee',
                    # 'emcee',
                    # 'sampling',
                ]):
                FF, CC = tempfit.calculate_F(state, specs, None, res.rv_fit, res.params_fit, mode=mode, method=method, step=0.01)
                F[f'{mode}_{method}'] = FF
                C[f'{mode}_{method}'] = CC
                err[f'{mode}_{method}'] = np.sqrt(CC[-1, -1])

            pass

        self.save_fig(f)

    def get_noiseless_state(self, params, rv=100.0, photometry=False, priors=False, **kwargs):
        """
        Initialize the fit with spectra that match the model with `params` and `rv` exactly.
        """

        tempfit = self.get_tempfit(flux_correction=True, **params)
        tempfit.rv_step = None
        tempfit.params_steps = None

        if priors:
            tempfit.rv_prior = lambda rv: -0.5 * (rv - 90) ** 2 / 2.0 ** 2
            tempfit.params_priors = {
                'T_eff': NormalDistribution(4000, 20),
                'log_g': lambda log_g: -0.5 * (log_g - 2.0) ** 2 / 0.02 ** 2,
                'a_M': UniformDistribution(-0.5, 0.5)
            }

        fluxes = None
        if photometry:
            tempfit.synthmag_filters = self.get_test_filters()
            grid = tempfit.template_grids['b']
            tempfit.synthmag_grids = { 'hsc': { band: grid for band in tempfit.synthmag_filters['hsc'] } }
            fluxes = self.get_test_fluxes(tempfit.synthmag_filters, grid.interpolate_model(**params), 1e-22, error=0.002)

        specs = { arm: [ self.get_observation(arm=arm, rv=rv, M_H=-1.5, T_eff=4000, log_g=2.5) for _ in range(2) ] for arm in [ 'b', 'mr' ] }
        state = tempfit.init_state(specs, fluxes=fluxes,
                                   rv_0=rv, rv_bounds=(rv - 100, rv + 100),
                                   params_0=params, params_fixed={ 'C': 0.0 },
                                   **kwargs)

        # Substitute the flux with the model, multiplied by a function that the flux correction,
        # which is the same for both arms, can fit exactly
        templates, _ = tempfit.get_templates(state, specs, params)
        pp_temp = tempfit.preprocess_templates(state, state.pp_spec, templates, rv)
        for arm in state.pp_spec:
            for spec, temp in zip(state.pp_spec[arm], pp_temp[arm]):
                spec.flux = temp.flux * (1.1 + 0.1 * (spec.wave - 6500) / 2500)

        state.rv_fit = rv
        state.params_fit = params.copy()
        state.params_err = { p: np.nan for p in params }

        return tempfit, state

    def test_no_signal(self):
        # Exposures with a negative median flux must be treated the same way as if they were missing
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)

        def get_state(modify):
            tempfit = self.get_tempfit(flux_correction=True, **params)
            tempfit.amplitude_per_arm = True
            tempfit.amplitude_per_exp = True
            tempfit.mask_bits = 1

            specs = {}
            for arm in [ 'b', 'mr' ]:
                specs[arm] = []
                for i in range(3):
                    np.random.seed(i)
                    spec = self.get_observation(arm=arm, rv=100, M_H=-1.5, T_eff=4000, log_g=2.5)
                    spec.mask = np.zeros(spec.wave.shape, dtype=int)
                    spec.flux_corr = None
                    spec.flux_model = None
                    specs[arm].append(spec)
            modify(specs)

            state = tempfit.init_state(specs, rv_0=100, rv_bounds=(0, 200), params_0=params, params_fixed={ 'C': 0.0 })
            state.rv_fit = 100
            state.params_fit = params.copy()
            return tempfit, state

        def negative(specs):
            specs['b'][1].flux = specs['b'][1].flux - 2 * np.nanmedian(specs['b'][1].flux)

        def masked(specs):
            specs['b'][1].mask[:] = 1

        def missing(specs):
            specs['b'][1] = None

        def all_negative(specs):
            for spec in specs['b']:
                spec.flux = spec.flux - 2 * np.nanmedian(spec.flux)

        res = {}
        for name, modify in dict(missing=missing, masked=masked, negative=negative).items():
            tempfit, state = get_state(modify)

            self.assertEqual(TempFitFlag.OK, state.flags)
            self.assertIsNone(state.spec_norm_exp['b'][1])
            self.assertIsNone(state.pp_spec['b'][1])
            self.assertIsNotNone(state.pp_spec['mr'][1])

            specs, temps = tempfit.append_corrections_and_templates(
                state, state.spectra, None, state.rv_fit, state.params_fit, match='template', apply_correction=False)

            self.assertIsNone(temps['b'][1])
            if specs['b'][1] is not None:
                self.assertIsNone(specs['b'][1].flux_corr)
                self.assertIsNone(specs['b'][1].flux_model)
            self.assertIsNotNone(specs['b'][2].flux_corr)
            self.assertIsNotNone(specs['b'][2].flux_model)

            res[name] = [ specs[arm][i].flux_corr for arm, i in [ ('b', 0), ('b', 2), ('mr', 1) ] ]

        for name in [ 'masked', 'negative' ]:
            for a, b in zip(res['missing'], res[name]):
                npt.assert_allclose(a, b, rtol=1e-6)

        # No signal in any of the exposures of the arm, the arm must be treated as if it was missing
        def missing_arm(specs):
            specs['b'] = [ None, None, None ]

        res = {}
        for name, modify in dict(missing=missing_arm, negative=all_negative).items():
            tempfit, state = get_state(modify)
            self.assertEqual([ None, None, None ], state.spec_norm_exp['b'])
            self.assertEqual([ None, None, None ], state.pp_spec['b'])
            self.assertEqual([ 'mr' ], list(state.template_wlim.keys()))

            templates, missing = tempfit.get_templates(state, state.spectra, params)
            self.assertEqual([ 'mr' ], list(templates.keys()))

            state, _, _ = tempfit.guess_rv_ml(state)
            self.assertEqual(name == 'negative', bool(state.flags & TempFitFlag.NOSIGNAL))

            specs, temps = tempfit.append_corrections_and_templates(
                state, state.spectra, None, state.rv_fit, state.params_fit, match='template', apply_correction=False)
            self.assertEqual([ None, None, None ], temps['b'])
            res[name] = [ state.log_L_fun(state.x_0), state.rv_guess, *(s.flux_corr for s in specs['mr']) ]

        for a, b in zip(res['missing'], res['negative']):
            npt.assert_array_equal(a, b)

        # No signal at all
        def nothing(specs):
            for arm in specs:
                for spec in specs[arm]:
                    spec.flux = spec.flux - 2 * np.nanmedian(spec.flux)

        with self.assertRaises(ValueError):
            get_state(nothing)

    def test_calculate_F_jacobian(self):
        # When the model matches the observations, the Hessian of log L is the same as the
        # Fisher matrix calculated from the Jacobian. The parameters are not at the grid
        # points where the derivatives are not continuous.
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)

        for config in [ dict(), dict(photometry=True), dict(photometry=True, priors=True) ]:
            tempfit, state = self.get_noiseless_state(params, **config)

            for mode, step in [
                ('params_rv', np.array([ 0.01, 5.0, 0.01, 0.01, 0.2 ])),
                ('params', np.array([ 0.01, 5.0, 0.01, 0.01 ])),
                ('rv', np.array([ 0.2 ]))
            ]:
                res = {}
                for method in [ 'jacobian', 'hessian' ]:
                    res[method] = tempfit.calculate_F(
                        state, state.spectra, state.fluxes, state.rv_fit, state.params_fit,
                        rv_bounds=state.rv_bounds, rv_prior=state.rv_prior, rv_fixed=False,
                        params_priors=state.params_priors, params_fixed=state.params_fixed,
                        step=step, mode=mode, method=method,
                        pp_spec=state.pp_spec)

                # Compare in units of the errors
                (F_jac, C_jac), (F_hess, C_hess) = res['jacobian'], res['hessian']
                self.assertEqual((step.size, step.size), F_jac.shape)
                norm = np.sqrt(np.outer(np.diag(F_jac), np.diag(F_jac)))
                npt.assert_allclose(F_jac / norm, F_hess / norm, atol=0.01)
                npt.assert_allclose(np.sqrt(np.diag(C_jac)), np.sqrt(np.diag(C_hess)), rtol=0.02)

                # The matrix from the Jacobian does not depend on the step size
                _, C = tempfit.calculate_F(
                    state, state.spectra, state.fluxes, state.rv_fit, state.params_fit,
                    rv_bounds=state.rv_bounds, rv_prior=state.rv_prior, rv_fixed=False,
                    params_priors=state.params_priors, params_fixed=state.params_fixed,
                    step=0.1 * step, mode=mode, method='jacobian',
                    pp_spec=state.pp_spec)
                npt.assert_allclose(np.sqrt(np.diag(C)), np.sqrt(np.diag(C_jac)), rtol=0.02)

    def test_calculate_cov_ml(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)

        tempfit, state = self.get_noiseless_state(params)
        res, state = tempfit.calculate_error_ml(state)
        rv_err, params_err = state.rv_err, state.params_err.copy()
        res, state = tempfit.calculate_cov_ml(state)

        # Errors are updated from the covariance matrix
        self.assertEqual(['M_H', 'T_eff', 'log_g', 'a_M', 'v_los'], res.cov_params)
        self.assertEqual(0, res.flags & TempFitFlag.BADCOV)
        npt.assert_array_equal(np.sqrt(np.diag(res.cov)), [ res.params_err[p] for p in res.cov_params[:-1] ] + [ res.rv_err ])
        self.assertEqual(0.0, res.params_err['C'])

        # Correlated errors are never smaller than the uncorrelated ones
        self.assertGreater(res.params_err['log_g'], 1.05 * params_err['log_g'])

        # The errors from the covariance don't depend on the uncorrelated errors
        params_err = state.params_err.copy()
        state.rv_err = np.nan
        state.params_err = { p: np.nan for p in state.params_err }
        res, state = tempfit.calculate_cov_ml(state)
        self.assertEqual(0, res.flags & TempFitFlag.BADERROR)
        self.assertEqual(params_err, res.params_err)

        # The covariance cannot be calculated, the errors are kept
        tempfit.calculate_F = lambda *args, **kwargs: (np.zeros((5, 5)), None)
        res, state = tempfit.calculate_cov_ml(state)
        self.assertEqual(TempFitFlag.BADCOV, res.flags & (TempFitFlag.BADCOV | TempFitFlag.BADERROR))
        self.assertTrue(np.all(np.isnan(res.cov)))
        self.assertEqual(params_err, res.params_err)

        # There are no errors to keep
        state.params_err['log_g'] = np.nan
        res, state = tempfit.calculate_cov_ml(state)
        self.assertEqual(TempFitFlag.BADERROR, res.flags & TempFitFlag.BADERROR)

        # The uncorrelated errors are the fallback, no error is missing anymore
        tempfit.calculate_F = lambda *args, **kwargs: (np.array([[-4.0]]), np.array([[0.25]]))
        res, state = tempfit.calculate_error_ml(state)
        self.assertEqual(TempFitFlag.BADCOV, res.flags & (TempFitFlag.BADCOV | TempFitFlag.BADERROR))
        self.assertEqual({ 'M_H': 0.5, 'T_eff': 0.5, 'log_g': 0.5, 'a_M': 0.5, 'C': 0.0 }, res.params_err)
        self.assertEqual(0.5, res.rv_err)

        # The uncorrelated errors cannot be calculated either
        tempfit.calculate_F = lambda *args, **kwargs: (np.zeros((1, 1)), None)
        res, state = tempfit.calculate_error_ml(state)
        self.assertEqual(TempFitFlag.BADERROR, res.flags & TempFitFlag.BADERROR)
        self.assertTrue(np.isnan(res.rv_err))
        self.assertTrue(np.isnan(res.params_err['T_eff']))

    def test_calculate_cov_ml_param_edge(self):
        # The best fit is exactly at the upper limit of the bounds and the prior
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)

        tempfit, state = self.get_noiseless_state(params)

        cov = {}
        for a_M_max in [ 0.5, 0.05 ]:
            state.params_bounds = { **state.params_bounds, 'a_M': (-0.5, a_M_max) }
            state.params_priors = { 'a_M': UniformDistribution(-0.5, a_M_max) }
            tempfit.check_bounds_edge(state)
            tempfit.check_prior_unlikely(state)

            edge = TempFitFlag.PARAMEDGE if a_M_max == 0.05 else TempFitFlag.OK
            self.assertEqual(edge, state.params_flags['a_M'])
            self.assertEqual(TempFitFlag.OK, state.params_flags['log_g'])

            # The parameter is part of the covariance and the flag is kept
            res, state = tempfit.calculate_cov_ml(state)
            self.assertEqual(['M_H', 'T_eff', 'log_g', 'a_M', 'v_los'], res.cov_params)
            self.assertEqual(0, res.flags & (TempFitFlag.BADCOV | TempFitFlag.BADERROR))
            self.assertEqual(edge, res.params_flags['a_M'])
            cov[a_M_max] = res.cov

        # The limits have no effect on the covariance
        npt.assert_allclose(cov[0.05], cov[0.5], rtol=1e-6)

    def test_get_params_for_diff(self):
        params = dict(M_H=-1.45, T_eff=4050, log_g=2.2, a_M=0.05, C=0.0)
        tempfit, state = self.get_noiseless_state(params)
        state.params_flags['a_M'] |= TempFitFlag.PARAMEDGE

        # Parameters at the edge are included by default
        *_, params_fixed, _, params_free, diff_params, mode = tempfit.get_params_for_diff(state)
        self.assertEqual({ 'C': 0.0 }, params_fixed)
        self.assertEqual(['M_H', 'T_eff', 'log_g', 'a_M'], params_free)
        self.assertEqual(params_free + [ 'v_los' ], diff_params)
        self.assertEqual('params_rv', mode)

        *_, params_fixed, _, params_free, diff_params, mode = tempfit.get_params_for_diff(state, exclude_edge=True)
        self.assertEqual({ 'C': 0.0, 'a_M': 0.05 }, params_fixed)
        self.assertEqual(['M_H', 'T_eff', 'log_g'], params_free)
        self.assertEqual('params_rv', mode)

        # Parameters with an unlikely prior are never excluded
        state.params_flags['log_g'] |= TempFitFlag.UNLIKELYPRIOR
        state.rv_flags |= TempFitFlag.UNLIKELYPRIOR
        *_, params_free, _, mode = tempfit.get_params_for_diff(state, exclude_edge=True)
        self.assertEqual(['M_H', 'T_eff', 'log_g'], params_free)
        self.assertEqual('params_rv', mode)

        state.rv_flags |= TempFitFlag.PARAMEDGE
        self.assertEqual('params_rv', tempfit.get_params_for_diff(state)[-1])
        self.assertEqual('params', tempfit.get_params_for_diff(state, exclude_edge=True)[-1])

    def test_calculate_cov_ml_grid_edge(self):
        # The model is not available on one side of the parameter
        err = {}
        for log_g in [ 0.0, 0.05 ]:
            params = dict(M_H=-1.45, T_eff=4050, log_g=log_g, a_M=0.05, C=0.0)
            tempfit, state = self.get_noiseless_state(params)
            res, state = tempfit.calculate_cov_ml(state)
            self.assertEqual(0, res.flags & TempFitFlag.BADCOV)
            err[log_g] = np.sqrt(np.diag(res.cov))

        npt.assert_allclose(err[0.0], err[0.05], rtol=0.1)

    def test_map_log_L(self):
        configs = [
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(4, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            rvfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
                self.get_initialized_tempfit(**config)
            
            log_L, axes, labels = rvfit.map_log_L(
                state,
                specs, 
                templates=None,        # Pass in no templates
                rv=rv_real, 
                params={
                    'T_eff': params_0['T_eff'],
                    'a_M': params_0['a_M'],
                    'C_M': params_0['C_M'],
                    'C': params_0['C'],
                },
                params_bounds={
                    'M_H': (params_0['M_H'] - 1.0, params_0['M_H'] + 1.0),
                    'log_g': (params_0['log_g'] - 1.0, params_0['log_g'] + 1.0),
                },
                squeeze=True)
            
            ax.imshow(log_L, aspect='auto', origin='lower',
                      extent=[axes[0][0], axes[0][-1], axes[1][0], axes[1][-1]],)
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])

        self.save_fig(f)