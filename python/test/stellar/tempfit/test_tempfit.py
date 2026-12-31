import numpy as np
import numpy.testing as npt
import matplotlib.pyplot as plt

from pfs.ga.pfsspec.core import Spectrum
from pfs.ga.pfsspec.core.obsmod.resampling import FluxConservingResampler
from pfs.ga.pfsspec.stellar.tempfit import TempFit, TempFitFlag, TempFitState, TempFitTrace

from .tempfittestbase import TempFitTestBase

class TestTempFit(TempFitTestBase):

    def get_tempfit(self,
                    flux_correction=False,
                    use_priors=False,
                    **kwargs):
        
        trace = TempFitTrace()

        tempfit = TempFit(trace=trace, correction_model=None)
        tempfit.mcmc_burnin = 5       # Just a few MCMC steps to make it fast
        tempfit.mcmc_samples = 5
        tempfit.template_resampler = FluxConservingResampler()

        if use_priors:
            tempfit.rv_prior = lambda rv: -(rv - self.rv_real)**2 / 100**2
        else:
            tempfit.rv_prior = None

        return tempfit

    def test_calculate_peak_gap(self):
        tempfit = self.get_tempfit()
        x = np.linspace(-750, 750, 76)
        peak = lambda x0, h: h * np.exp(-0.5 * (x - x0)**2 / 40**2)
        gap = lambda log_L, distance=200: tempfit.calculate_peak_gap(x, log_L, distance)

        # Single peak, second peak with different heights, same peak twice, no peak at all
        npt.assert_allclose(1.0, gap(peak(-100, 50)), atol=1e-3)
        npt.assert_allclose(0.7, gap(peak(-100, 50) + peak(300, 15)), atol=1e-2)
        npt.assert_allclose(0.0, gap(peak(-100, 50) + peak(300, 50)), atol=1e-3)
        self.assertEqual(0.0, gap(np.ones_like(x)))

        # Broad slope without a peak
        self.assertLess(gap(0.1 * x), 0.3)

        # The second peak is too close
        npt.assert_allclose(0.0, gap(peak(-100, 50) + peak(80, 50), distance=150), atol=1e-2)
        npt.assert_allclose(1.0, gap(peak(-100, 50) + peak(80, 50), distance=350), atol=1e-2)

        # Independent of the offset and scale of log L, ignores infinite values
        log_L = peak(-100, 50) + peak(300, 15)
        npt.assert_allclose(gap(log_L), gap(-1e4 + 7 * log_L))
        log_L[-5:] = -np.inf
        log_L[0] = np.nan
        npt.assert_allclose(0.7, gap(log_L), atol=1e-2)

        # Nothing to compare to
        self.assertEqual(np.inf, gap(log_L, distance=2000))
        self.assertEqual(np.inf, gap(np.full_like(x, -np.inf)))

    def test_init_from_args_peak(self):
        tempfit = self.get_tempfit()
        tempfit.init_from_args(None, None, dict(RV_peak_gap=0.3, RV_peak_distance=150))
        self.assertEqual((0.3, 150), (tempfit.RV_peak_gap, tempfit.RV_peak_distance))

    def init_tempfit_state(self, tempfit, specs, temps):
        return TempFitState(specs, temps)
    
    def get_dummy_spectrum(self, arm, use_mask=True, all_masked=False):
        # Generate fake spectra for functional testing
        if arm == 'b':
            wave = np.linspace(3000, 6000, 3000)
        elif arm == 'r':
            wave = np.linspace(6000, 9000, 3000)
        flux = np.ones_like(wave)

        if use_mask:
            if all_masked:
                mask = np.full_like(wave, False, dtype=bool)
            else:
                mask = np.full_like(wave, True, dtype=bool)

        spec = Spectrum()
        spec.wave = wave
        spec.flux = flux
        if use_mask:
            spec.mask = mask

        return spec

    def get_dummy_spectra(self, single_exp, single_exp_list, missing_exp, missing_all_exp, missing_arm):
        """
        Generate fake spectra for functional testing

        Parameters
        ----------
        single_exp : bool
            If True, generate a single exposure with two arms
        single_exp_list : bool
            If True, generate a single exposure but returns as a list
        missing_exp : bool
            If True, generate a missing exposure
        missing_all_exp : bool
            If True, generate a missing exposure for all arms
        missing_arm : str
            If not None, generate a missing arm
        """

        if single_exp:
            specs = {
                'b': self.get_dummy_spectrum('b'),
                'r': self.get_dummy_spectrum('r')
            }
        elif single_exp_list:
            specs = {
                'b': [ self.get_dummy_spectrum('b') ],
                'r': [ self.get_dummy_spectrum('r') ]
            }
        elif missing_exp:
            specs = {
                'b': [ self.get_dummy_spectrum('b'), self.get_dummy_spectrum('b') ],
                'r': [ None, self.get_dummy_spectrum('r') ]
            }
        elif missing_all_exp:
            specs = {
                'b': [ self.get_dummy_spectrum('b'), None, None ],
                'r': [ None, self.get_dummy_spectrum('r'), None ]
            }
        elif missing_arm:
            specs = {
                'b': [ None, None ],
                'r': [ self.get_dummy_spectrum('r'), self.get_dummy_spectrum('r') ]
            }
        else:
            specs = {
                'b': [ self.get_dummy_spectrum('b'), self.get_dummy_spectrum('b') ],
                'r': [ self.get_dummy_spectrum('r'), self.get_dummy_spectrum('r') ]
            }

        return specs
    
    def enumerate_spectra_helper(self, tempfit, ground_truth, include_none=False):
        for k1 in ground_truth:
            for k2, gt in ground_truth[k1].items():
                per_arm, per_exp = k1
                single_exp, single_exp_list, missing_exp, missing_all_exp, missing_arm = k2
                
                specs = self.get_dummy_spectra(single_exp, single_exp_list, missing_exp, missing_all_exp, missing_arm)
                spec_list = list(tempfit.enumerate_spectra(specs,
                                                           per_arm=per_arm, per_exp=per_exp,
                                                           include_none=include_none))

                self.assertEqual(gt['count'], len(spec_list))
                for i, (arm, ei, mi, spec) in enumerate(spec_list):
                    self.assertEqual(gt['arm'][i], arm)
                    self.assertEqual(gt['ei'][i], ei)
                    self.assertEqual(gt['mi'][i], mi)
    
    def test_enumerate_spectra(self):
        tempfit = self.get_tempfit()

        ground_truth = {
            # per_arm, per_exp
            (True, True,): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 1, 2, 3 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 3,
                    'arm': [ 'b', 'b', 'r' ],
                    'ei': [ 0, 1, 1 ],
                    'mi': [ 0, 1, 2 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 1 ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 2,
                    'arm': [ 'r', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 1 ]
                },
            },
            # per_arm, per_exp
            (True, False): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 0, 1, 1 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 3,
                    'arm': [ 'b', 'b', 'r' ],
                    'ei': [ 0, 1, 1 ],
                    'mi': [ 0, 0, 1 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 1 ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 2,
                    'arm': [ 'r', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 0 ]
                },
            },
            # per_arm, per_exp
            (False, True): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 1, 0, 1 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 3,
                    'arm': [ 'b', 'b', 'r' ],
                    'ei': [ 0, 1, 1 ],
                    'mi': [ 0, 1, 1 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 1 ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 2,
                    'arm': [ 'r', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 1 ]
                },
            },
            # per_arm, per_exp
            (False, False): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 0, 0, 0 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 3,
                    'arm': [ 'b', 'b', 'r' ],
                    'ei': [ 0, 1, 1 ],
                    'mi': [ 0, 0, 0 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 0 ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 2,
                    'arm': [ 'r', 'r' ],
                    'ei': [ 0, 1 ],
                    'mi': [ 0, 0 ]
                },
            },
        }

        self.enumerate_spectra_helper(tempfit, ground_truth)

    def test_enumerate_spectra_include_none(self):
        tempfit = self.get_tempfit()

        ground_truth = {
            # per_arm, per_exp
            (True, True,): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 1, 2, 3 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 1, None, 2 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 6,
                    'arm': [ 'b', 'b', 'b', 'r', 'r', 'r' ],
                    'ei': [ 0, 1, 2, 0, 1, 2 ],
                    'mi': [ 0, None, None, None, 1, None ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ None, None, 0, 1 ]
                },
            },
            # per_arm, per_exp
            (True, False): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 0, 1, 1 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 1 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 0, None, 1 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 6,
                    'arm': [ 'b', 'b', 'b', 'r', 'r', 'r' ],
                    'ei': [ 0, 1, 2, 0, 1, 2 ],
                    'mi': [ 0, None, None, None, 1, None ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ None, None, 0, 0 ]
                },
            },
            # per_arm, per_exp
            (False, True): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 1, 0, 1 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 1, None, 1 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 6,
                    'arm': [ 'b', 'b', 'b', 'r', 'r', 'r' ],
                    'ei': [ 0, 1, 2, 0, 1, 2 ],
                    'mi': [ 0, None, None, None, 1, None ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ None, None, 0, 1 ]
                },
            },
            # per_arm, per_exp
            (False, False): 
            {
                # All good
                (False, False, False, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 0, 0, 0 ]
                },
                # Single exposure
                (True, False, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Single exposure as list
                (False, True, False, False, False): {
                    'count': 2,
                    'arm': [ 'b', 'r' ],
                    'ei': [ 0, 0 ],
                    'mi': [ 0, 0 ]
                },
                # Missing exposure
                (False, False, True, False, False): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ 0, 0, None, 0 ]
                },
                # Missing all exposures
                (False, False, False, True, False): {
                    'count': 6,
                    'arm': [ 'b', 'b', 'b', 'r', 'r', 'r' ],
                    'ei': [ 0, 1, 2, 0, 1, 2 ],
                    'mi': [ 0, None, None, None, 0, None ]
                },
                # Missing arm
                (False, False, False, False, True): {
                    'count': 4,
                    'arm': [ 'b', 'b', 'r', 'r' ],
                    'ei': [ 0, 1, 0, 1 ],
                    'mi': [ None, None, 0, 0 ]
                },
            },
        }

        self.enumerate_spectra_helper(tempfit, ground_truth, include_none=True)
    
    def test_enumerate_spectra_include_masked(self):
        # Completely masked and missing spectra, each at a different exposure
        tempfit = self.get_tempfit()
        specs = {
            'b': [ self.get_dummy_spectrum('b'), self.get_dummy_spectrum('b', all_masked=True), None, self.get_dummy_spectrum('b') ],
            'r': [ None, self.get_dummy_spectrum('r'), self.get_dummy_spectrum('r', all_masked=True), self.get_dummy_spectrum('r') ]
        }

        # Exposure 2 is bad in both arms so it has no model index when enumerated by exposure
        ground_truth = {
            # per_arm, per_exp
            (True, True): [ 0, None, None, 1, None, 2, None, 3 ],
            (True, False): [ 0, None, None, 0, None, 1, None, 1 ],
            (False, True): [ 0, None, None, 2, None, 1, None, 2 ],
            (False, False): [ 0, None, None, 0, None, 0, None, 0 ],
        }

        index = [ (arm, ei) for arm in specs for ei in range(4) ]

        for preprocessed in [ False, True ]:
            if preprocessed:
                for arm, ei in index:
                    if specs[arm][ei] is not None:
                        specs[arm][ei].is_good = bool(np.any(specs[arm][ei].mask))

            for (per_arm, per_exp), mi in ground_truth.items():
                def enumerate_spectra(**kwargs):
                    return [ (a, e, m, s) for a, e, m, s in tempfit.enumerate_spectra(specs, per_arm=per_arm, per_exp=per_exp, **kwargs) ]

                # Placeholders for everything: as many outputs as inputs
                res = enumerate_spectra(include_none=True, include_masked=True)
                self.assertEqual(index, [ (a, e) for a, e, _, _ in res ])
                self.assertEqual(mi, [ m for _, _, m, _ in res ])
                for a, e, m, s in res:
                    self.assertIs(s, specs[a][e] if m is not None else None)

                # No placeholders
                res = enumerate_spectra()
                self.assertEqual([ i for i, m in zip(index, mi) if m is not None ], [ (a, e) for a, e, _, _ in res ])
                self.assertEqual([ m for m in mi if m is not None ], [ m for _, _, m, _ in res ])

    def test_is_good_spectrum(self):
        tempfit = self.get_tempfit()

        self.assertTrue(tempfit.is_good_spectrum(self.get_dummy_spectrum('b')))
        self.assertTrue(tempfit.is_good_spectrum(self.get_dummy_spectrum('b', use_mask=False)))
        self.assertFalse(tempfit.is_good_spectrum(self.get_dummy_spectrum('b', all_masked=True)))

        # No valid flux
        spec = self.get_dummy_spectrum('b')
        spec.flux[:] = np.nan
        self.assertFalse(tempfit.is_good_spectrum(spec))

        # The mask bits are observed when the spectrum is not preprocessed
        spec = self.get_dummy_spectrum('b')
        spec.mask = np.full(spec.wave.shape, 2, dtype=int)
        self.assertTrue(tempfit.is_good_spectrum(spec, mask_bits=1))
        self.assertFalse(tempfit.is_good_spectrum(spec, mask_bits=2))
        self.assertFalse(tempfit.is_good_spectrum(spec))
        self.assertIsNone(spec.is_good)

        # Everything is excluded
        tempfit.wave_exclude = [ (2000, 7000) ]
        self.assertFalse(tempfit.is_good_spectrum(self.get_dummy_spectrum('b')))
        self.assertTrue(tempfit.is_good_spectrum(self.get_dummy_spectrum('r')))

        # The value stored in the spectrum has precedence
        for is_good in [ True, False ]:
            for all_masked in [ True, False ]:
                spec = self.get_dummy_spectrum('r', all_masked=all_masked)
                spec.is_good = is_good
                self.assertEqual(is_good, tempfit.is_good_spectrum(spec))

    def test_preprocess_spectra_is_good(self):
        tempfit = self.get_tempfit()
        specs = {
            'b': [ self.get_dummy_spectrum('b'), self.get_dummy_spectrum('b', all_masked=True), None ],
            'r': [ self.get_dummy_spectrum('r'), self.get_dummy_spectrum('r'), self.get_dummy_spectrum('r') ]
        }
        specs['r'][1].flux[:] = np.nan

        state = self.init_tempfit_state(tempfit, specs, None)
        pp_spec = tempfit.preprocess_spectra(state, specs)

        # Missing, masked and invalid spectra are all substituted with placeholders
        self.assertEqual([ True, None, None ], [ s.is_good if s is not None else None for s in pp_spec['b'] ])
        self.assertEqual([ True, None, True ], [ s.is_good if s is not None else None for s in pp_spec['r'] ])

        # The original spectra are not modified
        for arm in specs:
            for spec in specs[arm]:
                if spec is not None:
                    self.assertIsNone(spec.is_good)

        # The full mask is empty
        spec = tempfit.process_spectrum(state, 'b', 1, specs['b'][1])
        self.assertIs(False, spec.is_good)

    def test_get_param_packing_functions_rv(self):
        tempfit = self.get_tempfit()

        rv_scalar = 100.0                                   # Single RV
        rv_vector = np.array([100.0, 90.0])                 # Vector of RVs

        pack_params, unpack_params, pack_bounds = tempfit._get_param_packing_functions_rv(mode='rv')

        pp = pack_params(rv_scalar)
        rv = unpack_params(pp)
        self.assertEqual((1, 1), pp.shape)
        self.assertEqual(rv_scalar, rv)

        pp = pack_params(rv_vector)
        rv = unpack_params(pp)
        self.assertEqual((2, 1), pp.shape)
        # npt.assert_equal(rv_vector, rv)       # This test is false because rv_vector is actually in the wrong format

    def test_get_param_packing_functions_a(self):
        tempfit = self.get_tempfit()

        a_scalar = np.array(1.0)                            # Single amplitude
        a_vector = np.array([0.9, 0.8])                     # Two amplitudes
        aa_scalar = np.array([[1.0, 0.5, 0.2, 0.1]])        # Vector of four amplitudes
        aa_vector = np.array([[0.9, 0.8, 0.7, 0.6, 0.5], [1.0, 0.5, 0.2, 0.1, 0.0]])

        pack_params, unpack_params, pack_bounds = tempfit._get_param_packing_functions_a(mode='a')

        pp = pack_params(a_scalar)
        a = unpack_params(pp)
        self.assertEqual((1, 1), pp.shape)
        self.assertEqual(a_scalar, a)

        pp = pack_params(a_vector)
        a = unpack_params(pp)
        self.assertEqual((1, 2), pp.shape)
        npt.assert_equal(a_vector, a)

        pp = pack_params(aa_scalar)
        a = unpack_params(pp)
        self.assertEqual((1, 4), pp.shape)
        npt.assert_equal(aa_scalar[0], a)

        pp = pack_params(aa_vector)
        a = unpack_params(pp)
        self.assertEqual((2, 5), pp.shape)
        npt.assert_equal(aa_vector, a)

    def test_get_param_packing_functions(self):
        tempfit = self.get_tempfit()

        rv_scalar = 100.0                                   # Single RV
        rv_vector = np.array([100.0, 90.0])                 # Vector or RVs

        a_scalar = np.array(1.0)                            # Single amplitude
        a_vector = np.array([0.9, 0.8])                     # Two amplitudes
        aa_scalar = np.array([[1.0, 0.5, 0.2, 0.1]])        # Vector of four amplitudes
        aa_vector = np.array([[0.9, 0.8, 0.7, 0.6, 0.5], [1.0, 0.5, 0.2, 0.1, 0.0]])

        pack_params, unpack_params, pack_bounds = tempfit.get_param_packing_functions(mode='a_rv')

        pp = pack_params(a_scalar, rv_scalar)
        a, rv = unpack_params(pp)
        self.assertEqual((1, 2,), pp.shape)
        self.assertEqual(rv_scalar, rv)
        self.assertEqual(a_scalar, a)

        pp = pack_params(aa_vector, rv_vector)
        a, rv = unpack_params(pp)
        self.assertEqual((2, 6), pp.shape)
        npt.assert_equal(rv_vector, rv)
        npt.assert_equal(aa_vector, a)

        pp = pack_params(aa_scalar, rv_scalar)
        a, rv = unpack_params(pp)
        self.assertEqual((1, 5), pp.shape)
        npt.assert_equal(rv_scalar, rv)
        npt.assert_equal(aa_scalar[0], a)

        pp = pack_params(aa_vector, rv_vector)
        a, rv = unpack_params(pp)
        self.assertEqual((2, 6), pp.shape)
        npt.assert_equal(rv_vector, rv)
        npt.assert_equal(aa_vector, a)

        pack_params, unpack_params, pack_bounds = tempfit.get_param_packing_functions(mode='a')

        pp = pack_params(a_scalar)
        a = unpack_params(pp)
        self.assertEqual((1, 1), np.shape(pp))
        self.assertEqual((), np.shape(a))
        npt.assert_equal(a_scalar, a)

        pp = pack_params(aa_scalar)
        a = unpack_params(pp)
        self.assertEqual((1, 4,), pp.shape)
        npt.assert_equal(aa_scalar[0], a)

        pp = pack_params(a_vector)
        a = unpack_params(pp)
        self.assertEqual((1, 2), pp.shape)
        npt.assert_equal(a_vector, a)

        pp = pack_params(aa_vector)
        a = unpack_params(pp)
        self.assertEqual((2, 5), pp.shape)
        npt.assert_equal(aa_vector, a)

        pack_params, unpack_params, pack_bounds = tempfit.get_param_packing_functions(mode='rv')

        pp = pack_params(rv_scalar)
        rv = unpack_params(pp)
        self.assertEqual((1, 1), pp.shape)
        self.assertEqual(rv_scalar, rv)

        pp = pack_params(rv_vector)
        rv = unpack_params(pp)
        self.assertEqual((2, 1), pp.shape)
        # npt.assert_equal(rv_vector, rv)           # This test is false because rv_vector is actually in the wrong format
    
    def test_get_observation(self):
        spec = self.get_observation()
        
        spec.plot(xlim=(7000, 9000))
        self.save_fig()

    def test_get_normalization(self):
        tempfit = self.get_tempfit()
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)
        spec = self.get_observation(rv=125)

        state = self.init_tempfit_state(tempfit, {'mr': spec}, {'mr': temp})
        state.spec_norm, state.temp_norm, state.spec_norm_exp = tempfit.get_normalization(state, {'mr': spec}, {'mr': temp})

        # No scales are calculated when the amplitudes are the same for every exposure
        self.assertIsNone(state.spec_norm_exp)

    def test_get_normalization_per_exp(self):
        def get_spectrum(level, mask=None):
            spec = Spectrum()
            spec.wave = np.linspace(3000, 6000, 3000)
            spec.flux = np.full_like(spec.wave, level)
            spec.flux_err = np.full_like(spec.wave, 0.1)
            spec.mask = np.zeros(spec.wave.shape, dtype=int) if mask is None else mask
            return spec

        tempfit = self.get_tempfit()
        tempfit.amplitude_per_arm = True
        tempfit.amplitude_per_exp = True
        state = TempFitState(None, None)
        state.flags = TempFitFlag.OK

        # Each arm is normalized independently, the mean is one and missing exposures are skipped
        specs = { 'b': [ get_spectrum(1.0), None, get_spectrum(3.0) ], 'r': [ None, get_spectrum(5.0), None ] }
        norm = tempfit.get_normalization_per_exp(state, specs)
        self.assertEqual({ 'b': [ 0.5, None, 1.5 ], 'r': [ None, 1.0, None ] }, norm)

        # Single exposures which are not in a list
        self.assertEqual({ 'b': [ 1.0 ] }, tempfit.get_normalization_per_exp(state, { 'b': get_spectrum(1.0) }))

        # Pixels masked by the normalization bits are ignored, even if they are used for fitting
        mask = np.zeros(3000, dtype=int)
        mask[:2000] = 2
        specs = { 'b': [ get_spectrum(1.0, mask=mask), get_spectrum(3.0) ] }
        specs['b'][0].flux[:2000] = 100.0
        tempfit.mask_bits = 1
        tempfit.norm_mask_bits = 3
        self.assertEqual({ 'b': [ 0.5, 1.5 ] }, tempfit.get_normalization_per_exp(state, specs))

        # Negative pixels are included
        specs = { 'b': [ get_spectrum(1.0), get_spectrum(3.0) ] }
        specs['b'][0].flux[:1400] = -1.0
        specs['b'][0].flux[1400:1600] = 0.5
        npt.assert_allclose(tempfit.get_normalization_per_exp(state, specs)['b'], [ 0.5 / 1.75, 3.0 / 1.75 ])

        self.assertEqual(TempFitFlag.OK, state.flags)

        # Exposures without signal are left out, the mean is calculated from the rest
        specs = { 'b': [ get_spectrum(-1.0), get_spectrum(1.0), get_spectrum(3.0) ], 'r': [ get_spectrum(2.0), get_spectrum(0.0), None ] }
        self.assertEqual({ 'b': [ None, 0.5, 1.5 ], 'r': [ 1.0, None, None ] }, tempfit.get_normalization_per_exp(state, specs))
        self.assertEqual(TempFitFlag.OK, state.flags)

        # No signal in any of the exposures of an arm, all of them are left out
        specs = { 'b': [ get_spectrum(-1.0), get_spectrum(-3.0), None ], 'r': [ get_spectrum(1.0), get_spectrum(3.0), None ] }
        self.assertEqual({ 'b': [ None, None, None ], 'r': [ 0.5, 1.5, None ] }, tempfit.get_normalization_per_exp(state, specs))
        self.assertEqual(TempFitFlag.NOSIGNAL, state.flags)

        # No signal at all
        with self.assertRaises(ValueError):
            tempfit.get_normalization_per_exp(state, { 'b': [ get_spectrum(-1.0) ] })

        # The same amplitude for all arms
        tempfit.amplitude_per_arm = False
        specs = { 'b': [ get_spectrum(1.0), get_spectrum(3.0) ], 'r': [ None, get_spectrum(3.0) ] }
        self.assertEqual({ 'b': [ 0.5, 1.5 ], 'r': [ None, 1.5 ] }, tempfit.get_normalization_per_exp(state, specs))

    def test_process_spectrum(self):
        tempfit = self.get_tempfit()
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)
        spec = self.get_observation()

        state = self.init_tempfit_state(tempfit, {'mr': spec}, {'mr': temp})
        sp = tempfit.process_spectrum(state, '', 0, spec)

        state.spec_norm, state.temp_norm, state.spec_norm_exp = tempfit.get_normalization(state, {'mr': spec}, {'mr': temp})
        sp = tempfit.process_spectrum(state, '', 0, spec)

    def test_process_template(self):
        spec = self.get_observation(arm='mr')
        
        tempfit = self.get_tempfit()
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)
        state = self.init_tempfit_state(tempfit, {'mr': spec}, {'mr': temp})
        tm = tempfit.process_template(state, 'mr', temp, spec, 100)

        psf = self.get_test_psf(arm='mr')
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)
        state = self.init_tempfit_state(tempfit, {'mr': spec}, {'mr': temp})
        tm = tempfit.process_template(state, 'mr', temp, spec, 100, psf=psf)

        state.spec_norm, state.temp_norm, state.spec_norm_exp = tempfit.get_normalization(state, {'mr': spec}, {'mr': temp})
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)
        state = self.init_tempfit_state(tempfit, {'mr': spec}, {'mr': temp})
        tm = tempfit.process_template(state, 'mr', temp, spec, 100, psf=psf)

    def test_diff_template(self):
        tempfit = self.get_tempfit()
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)

        wave, dfdl = tempfit.diff_template(temp)
        wave, dfdl = tempfit.diff_template(temp, np.linspace(3000, 9000, 6000))

    def test_log_diff_template(self):
        tempfit = self.get_tempfit()
        temp = self.get_template(M_H=-1.5, T_eff=4000, log_g=1, a_M=0, C_M=0)

        wave, dfdl = tempfit.log_diff_template(temp)
        wave, dfdl = tempfit.log_diff_template(temp, np.linspace(3000, 9000, 6000))

    def test_determine_wlim(self):
        tempfit, state, rv_real, specs, temps, psfs, phi_shape, chi_shape, params_0 = \
            self.get_initialized_tempfit(
                flux_correction=True,
                normalize=True,
                convolve_template=True,
                multiple_arms=True,
                multiple_exp=True,
                use_priors=False)
        
        # Test different types of freedom

        # Single model fitted to all arms and exposures
        wlim = tempfit.determine_wlim(specs, rv_bounds=(-500, 500), per_arm=False, per_exp=False)
        self.assertEqual(len(wlim), 1)

        # Single model fitted to all arms, but per exposure
        wlim = tempfit.determine_wlim(specs, rv_bounds=(-500, 500), per_arm=False, per_exp=True)
        self.assertEqual(len(wlim), 2)

        # Different model fitted to each arm but same for all exposures
        wlim = tempfit.determine_wlim(specs, rv_bounds=(-500, 500), per_arm=True, per_exp=False)
        self.assertEqual(len(wlim), 2)

        # Different model fitted to each arm and each exposure
        wlim = tempfit.determine_wlim(specs, rv_bounds=(-500, 500), per_arm=True, per_exp=True)
        self.assertEqual(len(wlim), 4)