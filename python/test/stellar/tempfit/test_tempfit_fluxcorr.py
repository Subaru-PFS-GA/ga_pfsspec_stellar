import numpy as np
import numpy.testing as npt
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler
from pfs.ga.pfsspec.stellar.tempfit import TempFit, TempFitState, TempFitTrace, TempFitFlag
from pfs.ga.pfsspec.stellar.tempfit import FluxCorr, ContNorm
from pfs.ga.pfsspec.stellar import StellarSpectrum
from pfs.ga.pfsspec.stellar.fluxcorr import PolynomialFluxCorrection

from .tempfittestbase import TempFitTestBase

class TestTempFitFluxCorr(TempFitTestBase):
    # RV fitting with flux correction
    
    def get_tempfit(self,
                    flux_correction=False,
                    use_priors=False,
                    **kwargs):

        trace = TempFitTrace()
        
        fluxcorr = FluxCorr()
        if flux_correction:
            fluxcorr.use_flux_corr = True
            fluxcorr.flux_corr_type = PolynomialFluxCorrection
        
        tempfit = TempFit(trace=trace, correction_model=fluxcorr)
        tempfit.mcmc_burnin = 5       # Just a few MCMC steps to make it fast
        tempfit.mcmc_samples = 5
        tempfit.template_resampler = FluxConservingResampler()

        if use_priors:
            tempfit.rv_prior = lambda rv: -(rv - self.rv_real)**2 / 100**2
        else:
            tempfit.rv_prior = None

        return tempfit

    def init_tempfit_state(self, tempfit, specs, temps):
        return TempFitState(specs, temps)

    def tempfit_test_helper(self, ax, flux_correction, normalize, convolve_template, multiple_arms, multiple_exp, use_priors=False, calculate_log_L=False, fit_lorentz=False, guess_rv=False, fit_rv=False, calculate_error=False):
        (tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0) = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors)
        
        tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)

        ax.axvline(rv_real, color='r', label='rv real')

        if calculate_log_L:
            def calculate_log_L_helper(rv):
                if np.shape(rv) == ():
                    # Tests specific to FluxCorr correction model
                    pp_specs = tempfit.preprocess_spectra(state, specs)
                    pp_temps = tempfit.preprocess_templates(state, specs, temps, rv)
                    log_L, phi, chi, ndf = tempfit.correction_model.eval_log_L(pp_specs, pp_temps, return_phi_chi=True)
                    a = tempfit.correction_model.eval_a(phi, chi)

                    ax.plot(rv, log_L, 'o')

                    log_L = tempfit.correction_model.eval_log_L(pp_specs, pp_temps, a=a)

                tempfit.calculate_log_L(state, specs, temps, rv)
        
            # Test with scalar
            rv = 100
            calculate_log_L_helper(rv)
            
            # Test with vector
            rv = np.linspace(-300, 300, 31)
            calculate_log_L_helper(rv)

        if fit_lorentz or guess_rv or fit_rv or calculate_error:
            rv = np.linspace(-300, 300, 31)
            log_L = tempfit.calculate_log_L(state, specs, temps, rv)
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
        models = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=False, per_exp=False,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(1, len(models))
        self.assertIsInstance(models[0], PolynomialFluxCorrection)

        models = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=False, per_exp=True,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(2, len(models))
        self.assertIsInstance(models[0], PolynomialFluxCorrection)

        models = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=True, per_exp=False,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(2, len(models))
        self.assertIsInstance(models[0], PolynomialFluxCorrection)

        models = tempfit.init_correction_model(specs, rv_bounds=(-500, 500), per_arm=True, per_exp=True,
                                              create_model_func=tempfit.correction_model.create_flux_corr)
        self.assertEqual(4, len(models))
        self.assertIsInstance(models[0], PolynomialFluxCorrection)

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

    def test_flux_corr_degree_per_arm(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)

        model = tempfit.correction_model
        tempfit.amplitude_per_arm = True
        tempfit.amplitude_per_exp = True

        def eval_log_L(degree, per_arm=True, per_exp=False):
            tempfit.reset()
            model.init_from_args(None, None, dict(
                flux_corr_degree=degree, flux_corr_per_arm=per_arm, flux_corr_per_exp=per_exp))
            tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)
            pp_specs = tempfit.preprocess_spectra(state, specs)
            pp_temps = tempfit.preprocess_templates(state, specs, temps, rv_real)
            log_L, phi, chi, ndf = model.eval_log_L(pp_specs, pp_temps, return_phi_chi=True)
            return log_L, phi, chi, model.eval_flux_corr_basis(specs)

        # Same value for each arm gives the same results as a single value
        log_L_1, phi_1, chi_1, _ = eval_log_L(5)
        log_L_2, phi_2, chi_2, _ = eval_log_L(dict(b=5, mr=5))
        self.assertEqual(log_L_1, log_L_2)
        npt.assert_array_equal(phi_1, phi_2)
        npt.assert_array_equal(chi_1, chi_2)

        # Different value for each arm, 4 amplitudes, followed by the coefficients of the arms
        # Arms not observed are allowed in the settings
        _, phi, chi, (_, basis_size, model_mask, _) = eval_log_L(dict(b=3, mr=7, n=2))
        self.assertEqual(10, model.get_coeff_count())
        self.assertEqual(14, basis_size)
        self.assertEqual((14,), phi.shape)
        self.assertEqual((14, 14), chi.shape)
        for ei in range(2):
            npt.assert_array_equal([ei, 4, 5, 6], np.flatnonzero(model_mask['b'][ei]))
            npt.assert_array_equal([2 + ei] + list(range(7, 14)), np.flatnonzero(model_mask['mr'][ei]))

        # The coefficients of the arms are independent of each other
        npt.assert_array_equal(0, chi[4:7, 7:14])

        # Different value for each arm, separate function for each exposure
        _, phi, _, (_, basis_size, model_mask, _) = eval_log_L(dict(b=3, mr=7), per_exp=True)
        self.assertEqual(24, basis_size)
        self.assertEqual((24,), phi.shape)
        npt.assert_array_equal([1, 7, 8, 9], np.flatnonzero(model_mask['b'][1]))
        npt.assert_array_equal([2] + list(range(10, 17)), np.flatnonzero(model_mask['mr'][0]))

        # Value missing for one of the arms
        with self.assertRaises(ValueError):
            eval_log_L(dict(b=3))

        # Single function for all arms cannot have different values
        with self.assertRaises(ValueError):
            eval_log_L(dict(b=3, mr=7), per_arm=False)

    def test_calculate_flux_scale(self):
        tempfit = self.get_tempfit(flux_correction=True)
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=2.5)
        temps = { 'b': temp, 'mr': temp }
        filters = self.get_test_filters()
        scale = 2.5e-22

        # No filters or no photometry
        fluxes = self.get_test_fluxes(filters, temp, scale)
        self.assertEqual((None, None), tempfit.calculate_flux_scale(fluxes, temps))
        tempfit.synthmag_filters = filters
        self.assertEqual((None, None), tempfit.calculate_flux_scale(None, temps))
        self.assertEqual((None, None), tempfit.calculate_flux_scale({}, temps))

        # Same relative error in N bands
        s, s_err = tempfit.calculate_flux_scale(fluxes, temps)
        npt.assert_allclose(s, scale, rtol=1e-10)
        npt.assert_allclose(s_err, 0.02 * scale / np.sqrt(3), rtol=1e-10)
        self.assertEqual(0.0, np.round(tempfit.eval_synth_flux_log_L(fluxes, 0.0, None, templates=temps), 10))

        # Single band
        one = { 'hsc': { 'r': fluxes['hsc']['r'] } }
        s, s_err = tempfit.calculate_flux_scale(one, temps)
        npt.assert_allclose(s, scale, rtol=1e-10)
        npt.assert_allclose(s_err, 0.02 * scale, rtol=1e-10)
        self.assertEqual(0.0, tempfit.eval_synth_flux_log_L(one, 0.0, None, templates=temps))

        # Colors that do not match the template, the scale is the weighted mean of the bands but
        # with weights calculated from the observed fluxes
        factors = { 'g': 0.9, 'r': 1.0, 'i': 1.1 }
        fluxes = self.get_test_fluxes(filters, temp, scale, factors=factors)
        s, s_err = tempfit.calculate_flux_scale(fluxes, temps)
        f = np.array(list(factors.values()))
        npt.assert_allclose(s, scale * np.sum(1 / f) / np.sum(1 / f ** 2), rtol=1e-10)
        npt.assert_allclose(tempfit.eval_synth_flux_log_L(fluxes, 0.0, None, templates=temps),
                            -0.5 * (((0.9 - 1.0) / 0.9) ** 2 + ((1 / 1.1 - 1.0) * 1.1) ** 2) / (2 * 0.02 ** 2),
                            rtol=1e-10)

        # Bands not covered by the templates of the arms are skipped, unless there is a separate template
        def cut(wmin, wmax):
            t = temp.copy()
            mask = (wmin < t.wave) & (t.wave < wmax)
            t.wave, t.wave_edges, t.flux = t.wave[mask], None, t.flux[mask]
            return t

        temps = { 'b': cut(3400, 6500), 'mr': cut(6300, 9500) }
        res = tempfit.eval_synth_fluxes(fluxes, templates=temps)
        self.assertEqual(['g', 'i'], list(res['hsc'].keys()))
        tempfit.synthmag_template = temp
        res = tempfit.eval_synth_fluxes(fluxes, templates=temps)
        self.assertEqual(['g', 'r', 'i'], list(res['hsc'].keys()))

        # Invalid fluxes
        for flux in [ (-1e-28, 1e-29), (1e-28, np.nan), (1e-28, 0.0), (np.nan, 1e-29) ]:
            self.assertEqual((None, None), tempfit.calculate_flux_scale({ 'hsc': { 'r': flux } }, temps))

        # Continuum-normalized templates have no flux scale
        tempfit.correction_model = ContNorm()
        self.assertEqual((None, None), tempfit.calculate_flux_scale(fluxes, temps))

    def test_fit_rv_flux_scale(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)

        # The template is fixed so the photometry must not have an effect on the RV
        res_1 = tempfit.fit_rv(specs, temps, rv_0=rv_real + 10, rv_bounds=(rv_real - 100, rv_real + 100))
        self.assertIsNone(res_1.flux_scale)
        self.assertIsNone(res_1.flux_scale_err)
        self.assertTrue(res_1.flags & TempFitFlag.NOFLUXSCALE)

        tempfit.synthmag_filters = self.get_test_filters()
        fluxes = self.get_test_fluxes(tempfit.synthmag_filters, temps['b'], 2.5e-22)
        res_2 = tempfit.fit_rv(specs, temps, fluxes=fluxes, rv_0=rv_real + 10, rv_bounds=(rv_real - 100, rv_real + 100))
        self.assertEqual(res_1.rv_fit, res_2.rv_fit)
        self.assertFalse(res_2.flags & TempFitFlag.NOFLUXSCALE)
        npt.assert_allclose(res_2.flux_scale, 2.5e-22, rtol=1e-10)
        npt.assert_allclose(res_2.flux_scale_err, 0.02 * 2.5e-22 / np.sqrt(3), rtol=1e-10)

    def test_append_corrections_and_templates_flux_scale(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)

        tempfit.correction_model.flux_corr_per_arm = True
        tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)

        # Spectrum types of the model grids are always calibrated
        specs = { arm: [ StellarSpectrum(orig=spec) for spec in specs[arm] ] for arm in specs }
        for arm in specs:
            for spec in specs[arm]:
                spec.is_flux_calibrated = False

        a, _, _ = tempfit.calculate_coeffs(state, specs, temps, rv_real)

        def append(flux_scale, **kwargs):
            state.flux_scale = flux_scale
            return tempfit.append_corrections_and_templates(state, specs, temps, rv_real, a_fit=a, **kwargs)

        ss_1, tt_1 = append(None, match='template', apply_correction=False)
        ss_2, tt_2 = append(2.5e-22, match='template', apply_correction=False)
        ss_3, _ = append(2.5e-22, match='template', apply_correction=True)
        ss_4, _ = append(None, match='template', apply_correction=True)
        _, tt_5 = append(None, match='spectrum', apply_correction=True)
        _, tt_6 = append(2.5e-22, match='spectrum', apply_correction=True)

        for arm in specs:
            for ei, spec in enumerate(specs[arm]):
                s1, s2, s3, s4 = ss_1[arm][ei], ss_2[arm][ei], ss_3[arm][ei], ss_4[arm][ei]

                # The observed flux is not touched unless the correction is applied
                npt.assert_array_equal(spec.flux, s1.flux)
                npt.assert_array_equal(spec.flux, s2.flux)
                self.assertFalse(s1.is_flux_calibrated)
                self.assertFalse(s2.is_flux_calibrated)
                self.assertFalse(s1.is_flux_corr_calibrated)
                self.assertTrue(s2.is_flux_corr_calibrated)

                # The model is the template multiplied by the flux scale, on the pixels of the spectrum
                temp = tempfit.process_template(state, arm, temps[arm], spec, rv_real, psf=None)
                npt.assert_allclose(s2.flux_model, temp.flux * state.temp_norm * 2.5e-22, rtol=1e-6)

                # The corrected model is independent of the scale
                npt.assert_allclose(s1.flux_model * s1.flux_corr, s2.flux_model * s2.flux_corr, rtol=1e-6)
                npt.assert_allclose(tt_5[arm][ei].flux, tt_6[arm][ei].flux, rtol=1e-6)

                # The correction is applied to the flux and its error
                npt.assert_allclose(s3.flux, spec.flux / s2.flux_corr, rtol=1e-6)
                npt.assert_allclose(s3.flux_err, spec.flux_err / s2.flux_corr, rtol=1e-6)
                self.assertTrue(s3.is_flux_calibrated)

                # Without the flux scale, the flux is not calibrated, otherwise it is the same
                self.assertFalse(s4.is_flux_calibrated)
                ratio = (s3.flux / s4.flux)[np.isfinite(s3.flux)]
                npt.assert_allclose(ratio, np.median(ratio), rtol=1e-6)

    def test_get_valid_mask(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)

        # Mask the ends and a range in the middle, more pixels in the second exposure
        def set_mask(spec, first, last):
            spec.mask = np.full(spec.wave.shape, True)
            spec.mask[:first] = False
            spec.mask[last + 1:] = False
            spec.mask[2000:2100] = False

        for arm in specs:
            set_mask(specs[arm][0], 100, 3900)
            set_mask(specs[arm][1], 200, 3800)

        def get_valid_range(**kwargs):
            for k, v in kwargs.items():
                setattr(tempfit.correction_model, k, v)
            tempfit.reset()
            tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)
            _, _, _, masks = tempfit.eval_correction(state, specs, temps, rv_real)

            res = {}
            for arm in masks:
                res[arm] = []
                for mask in masks[arm]:
                    if mask is not None:
                        ix = np.flatnonzero(mask)
                        # The masked range in the middle must be valid
                        self.assertEqual(ix[-1] - ix[0] + 1, ix.size)
                        res[arm].append((ix[0], ix[-1]))
                    else:
                        res[arm].append(None)
            return res

        # The function is shared by the exposures, so the widest range is valid in both
        res = get_valid_range(flux_corr_per_arm=True, flux_corr_per_exp=False)
        self.assertEqual({ 'b': [(100, 3900)] * 2, 'mr': [(100, 3900)] * 2 }, res)

        # Each exposure has its own function
        res = get_valid_range(flux_corr_per_arm=True, flux_corr_per_exp=True)
        self.assertEqual({ 'b': [(100, 3900), (200, 3800)], 'mr': [(100, 3900), (200, 3800)] }, res)

        # Single function for all arms, the ends facing the other arm are interpolated
        res = get_valid_range(flux_corr_per_arm=False, flux_corr_per_exp=False)
        self.assertEqual({ 'b': [(100, 4095)] * 2, 'mr': [(0, 3900)] * 2 }, res)

        # Constant amplitude only, nothing to extrapolate
        res = get_valid_range(use_flux_corr=False)
        self.assertEqual({ 'b': [(0, 4095)] * 2, 'mr': [(0, 4095)] * 2 }, res)

        # Missing exposure
        specs['b'][0] = None
        res = get_valid_range(use_flux_corr=True, flux_corr_per_arm=True, flux_corr_per_exp=False)
        self.assertEqual({ 'b': [None, (200, 3800)], 'mr': [(100, 3900)] * 2 }, res)

    def test_get_eval_flux_corr_basis(self):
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

            basis, basis_size, model_mask, wave_mask = tempfit.correction_model.eval_flux_corr_basis(specs)

            self.assertEqual(gt_amp_count + gt_coeff_count, basis_size)
            for arm in basis:
                for b in basis[arm]:
                    self.assertEqual(b.ndim, 2)
                    self.assertEqual(b.shape[-1], gt_amp_count + gt_coeff_count)

    def test_eval_flux_corr_basis_with_plot(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False
            )
        tempfit.init_correction_models(specs, rv_bounds=(-500, 500), force=True)

        f, ax = plt.subplots(1, 1)
        
        basis, basis_size, model_mask, wave_mask = tempfit.correction_model.eval_flux_corr_basis(specs)
        for k in specs:
            for ei, ee in enumerate(specs[k] if isinstance(specs[k], list) else [specs[k]]):
                ax.plot(ee.wave, basis[k][ei])

        self.save_fig(f)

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
        
    def test_fit_lorentz(self):
        configs = [
            dict(flux_correction=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(1, len(configs), squeeze=False)

        for ax, config in zip(axs[0], configs):
            self.tempfit_test_helper(ax, **config, fit_lorentz=True)

        self.save_fig(f)

    def test_guess_rv(self):
        configs = [
            dict(flux_correction=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(1, len(configs), squeeze=False)

        for ax, config in zip(axs[0], configs):
            self.tempfit_test_helper(ax, **configs[0], guess_rv=True)

        self.save_fig(f)

    def fit_rv_test_helper(self, ax, flux_correction, normalize, convolve_template, multiple_arms, multiple_exp, use_priors):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors
            )

        res = tempfit.fit_rv(specs, temps)
        
        ax.axvline(rv_real, color='r', label='rv real')
        ax.axvline(res.rv_fit, color='b', label='rv fit')
        ax.axvline(res.rv_fit - res.rv_err, color='b')
        ax.axvline(res.rv_fit + res.rv_err, color='b')

        # rvv = np.linspace(rv_real - 10 * rv_err, rv_real + 10 * rv_err, 101)
        rvv = np.linspace(res.rv_fit - 0.001, res.rv_fit + 0.001, 101)
        log_L = tempfit.calculate_log_L(state, specs, temps, rvv)

        ax.plot(rvv, log_L, '.')
        ax.set_xlim(rvv[0], rvv[-1])

        ax.set_title(f'RV={rv_real:.2f}, RF_fit={res.rv_fit:.3f}+/-{res.rv_err:.3f}')
        # ax.set_xlim(rv_real - 50 * rv_err, rv_real + 50 * rv_err)

    def run_ml_test_helper(self, ax, flux_correction, normalize, convolve_template, multiple_arms, multiple_exp, use_priors):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors
            )

        state = tempfit.init_state(specs, temps)
        res, state = tempfit.run_ml(state)
        res, state = tempfit.calculate_error_ml(state)
        res, state = tempfit.calculate_jac_ml(state)
        res, state = tempfit.calculate_cov_ml(state)
        res, state = tempfit.finish_ml(state)

        ax.axvline(rv_real, color='r', label='rv real')
        ax.axvline(res.rv_fit, color='b', label='rv fit')
        ax.axvline(res.rv_fit - res.rv_err, color='b')
        ax.axvline(res.rv_fit + res.rv_err, color='b')

        # rvv = np.linspace(rv_real - 10 * rv_err, rv_real + 10 * rv_err, 101)
        rvv = np.linspace(res.rv_fit - 0.001, res.rv_fit + 0.001, 101)
        log_L = tempfit.calculate_log_L(state, specs, temps, rvv)

        ax.plot(rvv, log_L, '.')
        ax.set_xlim(rvv[0], rvv[-1])

        ax.set_title(f'RV={rv_real:.2f}, RF_fit={res.rv_fit:.3f}+/-{res.rv_err:.3f}')
        # ax.set_xlim(rv_real - 50 * rv_err, rv_real + 50 * rv_err)

    def test_fit_rv(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.fit_rv_test_helper(ax, **config)

        self.save_fig(f)

    def test_run_ml(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.run_ml_test_helper(ax, **config)

        self.save_fig(f)

    def test_fit_rv_flux_corr(self):
        # Test various types of flux correction

        f, ax = plt.subplots(1, 1, figsize=(6, 4), squeeze=True)

        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=True
            )

        tempfit.correction_model.amplitude_per_arm = True
        tempfit.correction_model.amplitude_per_exp = True
        tempfit.correction_model.flux_corr_per_arm = True
        tempfit.correction_model.flux_corr_per_exp = True

        tempfit.init_correction_models(specs, rv_bounds=(-500, 500))

        res = tempfit.fit_rv(specs, temps)

        ax.axvline(rv_real, color='r', label='rv real')
        ax.axvline(res.rv_fit, color='b', label='rv fit')
        ax.axvline(res.rv_fit - res.rv_err, color='b')
        ax.axvline(res.rv_fit + res.rv_err, color='b')

        # rvv = np.linspace(rv_real - 10 * rv_err, rv_real + 10 * rv_err, 101)
        rvv = np.linspace(res.rv_fit - 0.001, res.rv_fit + 0.001, 101)
        log_L = tempfit.calculate_log_L(state, specs, temps, rvv)
        ax.plot(rvv, log_L, '.')
        ax.set_xlim(rvv[0], rvv[-1])

        ax.set_title(f'RV={rv_real:.2f}, RF_fit={res.rv_fit:.3f}+/-{res.rv_err:.3f}')
        # ax.set_xlim(rv_real - 50 * rv_err, rv_real + 50 * rv_err)

        self.save_fig(f)

    def test_fit_rv_rv_fixed(self):
        f, ax = plt.subplots(1, 1, figsize=(6, 4), squeeze=True)

        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=True)

        tempfit.amplitude_per_arm = True
        tempfit.amplitude_per_exp = True
        tempfit.flux_corr_per_arm = True
        tempfit.flux_corr_per_exp = True

        tempfit.init_correction_models(specs, rv_bounds=(-500, 500))

        # Only fit the continuum correction
        res = tempfit.fit_rv(specs, temps, rv_fixed=True)

        ax.axvline(rv_real, color='r', label='rv real')
        ax.axvline(res.rv_fit, color='b', label='rv fit')
        ax.axvline(res.rv_fit - res.rv_err, color='b')
        ax.axvline(res.rv_fit + res.rv_err, color='b')

        # rvv = np.linspace(rv_real - 10 * rv_err, rv_real + 10 * rv_err, 101)
        rvv = np.linspace(res.rv_fit - 0.001, res.rv_fit + 0.001, 101)
        log_L = tempfit.calculate_log_L(state, specs, temps, rvv)
        ax.plot(rvv, log_L, '.')
        ax.set_xlim(rvv[0], rvv[-1])

        ax.set_title(f'RV={rv_real:.2f}, RF_fit={res.rv_fit:.3f}+/-{res.rv_err:.3f}')
        # ax.set_xlim(rv_real - 50 * rv_err, rv_real + 50 * rv_err)

        self.save_fig(f)

    def run_mcmc_test_helper(self, ax, flux_correction, normalize, convolve_template, multiple_arms, multiple_exp, use_priors):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=flux_correction,
                normalize=normalize,
                convolve_template=convolve_template,
                multiple_arms=multiple_arms,
                multiple_exp=multiple_exp,
                use_priors=use_priors
            )

        ax.axvline(rv_real, color='r', label='rv real')

        tempfit.mcmc_burnin = 5
        tempfit.mcmc_samples = 5
        res = tempfit.run_mcmc(specs, temps,
                               rv_0=rv_real + 10,
                               rv_bounds=(rv_real - 100, rv_real + 100),
                               rv_step=2)

        ax.hist(res.rv_mcmc.flatten())

    def test_run_mcmc(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
            dict(flux_correction=True, use_priors=True, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True)
        ]

        f, axs = plt.subplots(len(configs), 1, figsize=(6, 4 * len(configs)), squeeze=False)

        for ax, config in zip(axs[:, 0], configs):
            self.run_mcmc_test_helper(ax, **config)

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
            
            res = tempfit.fit_rv(specs, temps)
            F = {}
            C = {}
            err = {}

            for mode, method in zip([
                'full',
                'rv',
                # 'full',
                # 'rv',
                'full',
                'full'
            ], [
                'hessian',
                'hessian',
                # 'emcee',
                # 'sampling',
                'phi_chi',
                'alex'
            ]):

                FF, CC = tempfit.correction_model.calculate_F(state, specs, temps, res.rv_fit, mode=mode, method=method)
                F[f'{mode}_{method}'] = FF
                C[f'{mode}_{method}'] = CC
                err[f'{mode}_{method}'] = np.sqrt(CC[-1, -1])

            pass

        self.save_fig(f)

    def test_calculate_rv_bouchy(self):
        configs = [
            dict(flux_correction=False, use_priors=False, normalize=True, convolve_template=True, multiple_arms=True, multiple_exp=True),
        ]

        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(**configs[0])
        tempfit.init_correction_models(specs, rv_bounds=(-500, 500))
        tempfit.calculate_rv_bouchy(state, specs, temps, rv_real)

# Run when profiling

# $ python -m cProfile -o tmp/tmp.prof python/test/pfs/ga/pfsspec/stellar/rvfit/test_rvfit.py
# $ python -m snakeviz --server tmp/tmp.prof

# t = TestTempFit()
# t.setUpClass()
# t.setUp()
# t.test_fit_rv()