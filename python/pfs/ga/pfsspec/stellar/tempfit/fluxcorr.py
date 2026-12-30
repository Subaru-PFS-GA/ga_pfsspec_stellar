import numpy as np
import numdifftools as nd
from collections.abc import Iterable

from pfs.ga.pfsspec.core.util.copy import safe_deep_copy
from pfs.ga.pfsspec.core.util.args import get_arg
from ..fluxcorr import PolynomialFluxCorrection
from .correctionmodel import CorrectionModel

from .setup_logger import logger

class FluxCorr(CorrectionModel):
    """
    Model class for flux correction based stellar template fitting.
    """

    def __init__(self, trace=None, orig=None):
        super().__init__(trace=trace, orig=orig)

        if not isinstance(orig, FluxCorr):
            self.use_flux_corr = True           # Use flux correction. Scalar if no basis is provided, otherwise linear combination of basis functions
            self.flux_corr_type = PolynomialFluxCorrection
            self.flux_corr_degree = 5           # Flux correction degree, a single value for all arms or a dict with a value for each arm
            self.flux_corr_rcond = 1e-12        # Regularization parameter for least squares solution
            self.flux_corr_per_arm = False      # Do flux correction independently for each arm
            self.flux_corr_per_fiber = False    # Do flux correction independently for each fiber
            self.flux_corr_per_exp = False      # Do flux correction independently for each exposure

            self.flux_corr = None               # Flux correction model, optionally for each arm and/or exposure
        else:
            self.use_flux_corr = orig.use_flux_corr
            self.flux_corr_type = orig.flux_corr_type
            self.flux_corr_degree = orig.flux_corr_degree
            self.flux_corr_rcond = orig.flux_corr_rcond
            self.flux_corr_per_arm = orig.flux_corr_per_arm
            self.flux_corr_per_fiber = orig.flux_corr_per_fiber
            self.flux_corr_per_exp = orig.flux_corr_per_exp

            self.flux_corr = safe_deep_copy(orig.flux_corr)

        self.reset()

    def reset(self):
        super().reset()

        self.flux_corr_basis_cache = None
        self.param_count_cache = None
        self.masked_spectrum_cache = None
        self.einsum_path_info_cache = None
        self.tensor_cache = {}

    def add_args(self, config, parser):
        super().add_args(config, parser)

        parser.add_argument('--flux-corr', action='store_true', dest='flux_corr', help='Do flux correction.\n')
        parser.add_argument('--no-flux-corr', action='store_false', dest='flux_corr', help='No flux correction.\n')
        parser.add_argument('--flux-corr-degree', type=int, help='Degree of flux correction polynomial, same for all arms.\n')
        parser.add_argument('--flux-corr-per-arm', action='store_true', dest='flux_corr_per_arm', help='Flux correction per arm.\n')
        parser.add_argument('--flux-corr-per-fiber', action='store_true', dest='flux_corr_per_fiber', help='Flux correction per fiber.\n')
        parser.add_argument('--flux-corr-per-exp', action='store_true', dest='flux_corr_per_exp', help='Flux correction per exposure.\n')
        parser.add_argument('--flux-corr-rcond', type=float, help='Regularization parameter for least squares solution.\n')

    def init_from_args(self, script, config, args):
        super().init_from_args(script, config, args)

        self.use_flux_corr = get_arg('flux_corr', self.use_flux_corr, args)
        self.flux_corr_degree = get_arg('flux_corr_degree', self.flux_corr_degree, args)
        self.flux_corr_rcond = get_arg('flux_corr_rcond', self.flux_corr_rcond, args)
        self.flux_corr_per_arm = get_arg('flux_corr_per_arm', self.flux_corr_per_arm, args)
        self.flux_corr_per_fiber = get_arg('flux_corr_per_fiber', self.flux_corr_per_fiber, args)
        self.flux_corr_per_exp = get_arg('flux_corr_per_exp', self.flux_corr_per_exp, args)

    def get_flux_corr_degree(self, arm=None):
        """
        Return the degree of the flux correction of an arm.

        Parameters
        ----------
        arm : str
            Arm key, None if the same flux correction model is used for all arms.
        """

        if not isinstance(self.flux_corr_degree, dict):
            return self.flux_corr_degree
        elif arm is None:
            raise ValueError('`flux_corr_degree` can only be different for each arm when `flux_corr_per_arm` is True.')
        elif arm not in self.flux_corr_degree:
            raise ValueError(f'No value is specified in `flux_corr_degree` for arm `{arm}`.')
        else:
            return self.flux_corr_degree[arm]

    def create_flux_corr(self, wlim, arm=None):
        """
        Instantiate a flux correction model.

        Parameters
        ----------
        wlim : tuple
            Wavelength limits of the model
        arm : str
            Arm key, None if the same model is used for all arms.
        """

        return self.flux_corr_type(degree=self.get_flux_corr_degree(arm), wlim=wlim)

    def init_models(
            self,
            spectra,
            rv_bounds=None,
            force=False):
        """
        Initialize the flux correction model for each arm and exposure. This consits of
        calculating the basis functions at the wavelength grid of each exposure.
        """

        if self.use_flux_corr and (self.flux_corr is None or force):
            self.flux_corr = self.tempfit.init_correction_model(spectra,
                                                                per_arm=self.flux_corr_per_arm,
                                                                per_exp=self.flux_corr_per_exp,
                                                                rv_bounds=rv_bounds,
                                                                round_to=100,
                                                                create_model_func=self.create_flux_corr)
        elif self.flux_corr is not None:
            logger.info("Flux correction model is already initialized, skipping reinitialization.")

    def get_cov_method(self):
        """
        Return the method to calculate the Fisher matrix.

        The model is linear in the flux correction coefficients, so the Jacobian can be used.
        """

        return 'jacobian'

    def get_coeff_count(self):
        """
        Determine the number of linear coefficients of the flux correction. Even when flux correction
        is not used, the amplitude (absolute calibration) can very from arm to arm.

        Flux correction can be an overall model for all arms or different for each arm and the same
        amplitude and coefficients can be used for all exposures made with that arm, or a different
        amplitude for every single exposure.
        """
        
        if self.use_flux_corr:
            # Sum up the flux correction model parameters
            coeff_count = sum([ model.get_coeff_count() for mi, model in self.flux_corr.items() ])
        else:
            coeff_count = 0

        return coeff_count
    
    def eval_flux_corr_basis(self, pp_spec):
        """
        Evaluate the basis functions for each exposure of each arm on the wavelength
        grid of the actual exposure. The basis will have the size of the total number of
        linear coefficients, taking config options such as `amplutide_per_exp` and 
        `flux_corr_per_exp` into account. Basis vectors which correspond to a 
        different arms or exposures will be set to zero.

        Parameters
        ----------
        spectra : dict of list of Spectra
            Dictionary of spectra for each arm and exposure.

        Returns
        -------
        basis : dict of list of np.ndarray
            Dictionary of basis vectors, in a form of ndarray for each arm and exposure.
        basis_size: int
            Size of the basis matrix.
        model_mask : dict of list of np.ndarray
            Dictionary of model masks for each arm and exposure. The mask is a boolean
            array that selects the coefficients belonging to the arm/exposure.
        wave_mask : dict of list of np.ndarray
            Dictionary of wavelength masks for each arm and exposure. The mask is a boolean
            array that selects the valid values of the basis function.

        The structure of the basis matrix is determined by the configuration options
        `amplitude_per_arm`, `amplitude_per_exp`, `flux_corr_per_arm` and `flux_corr_per_exp`.
        First, the number of different amplitudes is determined from `amplitude_per_arm`,
        `amplitude_per_exp` and also from the number of arms and exposures in `spectra`.
        The first k rows of the basis are set to 1.0, where k is the number of amplitudes
        and the spectrum matches that arm and exposure id.


        Note, that the flux correction model's `get_basis_callable˙ returns a function
        that returns a basis that doesn't include the constant function, those are
        added separately to the basis based on `amplitude_per_arm` and `amplitude_per_exp`.
        """

        # Calculate the total number of amplitudes and linear coefficients
        amp_count = self.tempfit.get_amp_count(pp_spec)
        
        if self.use_flux_corr:
            coeff_count = [ model.get_coeff_count() for mi, model in self.flux_corr.items() ]
            coeff_count_cum = np.cumsum([0] + coeff_count)
            basis_size = amp_count + np.sum(coeff_count)
        else:
            basis_size = amp_count

        logger.info(f'Flux correction basis size: {basis_size}')
        
        basis = { arm: [] for arm in pp_spec}       # dict of lists of basis vectors for each spectrum
        wave_mask = { arm: [] for arm in pp_spec}   # mask for each spectrum along the wavelength axis
        model_mask = { arm: [] for arm in pp_spec}  # mask that selects the coefficients belonging to the arm/exposure
        
        # Fill in the basis vectors belonging to the amplitudes first.
        # Since the correction is multiplicative, the basis vectors corresponding
        # to amplitudes are then constant.
        for arm, ei, mi, spec in self.tempfit.enumerate_spectra(pp_spec,
                                                                per_arm=self.tempfit.amplitude_per_arm,
                                                                per_exp=self.tempfit.amplitude_per_exp,
                                                                include_none=True,
                                                                include_masked=True,
                                                                mask_bits=self.tempfit.mask_bits):
            # `ei` indexes the exposures
            # `mi` indexes the different models

            if spec is not None:
                # Basis function for the amplitude
                bb = np.zeros((spec.wave.shape[0], basis_size), dtype=spec.flux.dtype)
                bb[:, mi] = 1.0
                basis[arm].append(bb)

                # Basis mask that selects the non-zero basis functions for the model mi
                mm = np.zeros((basis_size), dtype=bool)
                mm[mi] = True
                model_mask[arm].append(mm)

                # Wave mask that selects the valid values of the basis function
                wave_mask[arm].append(~np.any(np.isnan(bb), axis=-1))
            else:
                basis[arm].append(None)
                model_mask[arm].append(None)
                wave_mask[arm].append(None)

        # Fill in the basis vectors for the flux correction coefficients
        if self.use_flux_corr:
            for arm, ei, mi, spec in self.tempfit.enumerate_spectra(pp_spec,
                                                                    per_arm=self.flux_corr_per_arm,
                                                                    per_exp=self.flux_corr_per_exp,
                                                                    include_none=True,
                                                                    include_masked=True,
                                                                    mask_bits=self.tempfit.mask_bits):
                
                # `ei` indexes the exposures
                # `mi` indexes the different flux correction models

                if spec is not None:
                    bb = basis[arm][ei]
                    mm = model_mask[arm][ei]

                    # Get the flux correction model
                    flux_corr = self.flux_corr[mi]

                    # Get the basis vector generator function
                    f = flux_corr.get_basis_callable()

                    # Determine the slice where the basis vectors go into the matrix
                    fr = amp_count + coeff_count_cum[mi]
                    to = amp_count + coeff_count_cum[mi] + coeff_count[mi]

                    # Evaluate the basis vector generator function and set the
                    # items in the basis_mask to True for model mi
                    bb[:, fr:to] = f(spec.wave)
                    mm[fr:to] = True

        return basis, basis_size, model_mask, wave_mask

    def get_flux_corr_basis(self, pp_spec):
        if self.flux_corr_basis_cache is None:
            self.flux_corr_basis_cache = self.eval_flux_corr_basis(pp_spec)

        bases, basis_size, model_mask, wave_mask = self.flux_corr_basis_cache
        return bases, basis_size, model_mask, wave_mask

    def get_masked_flux_corr_basis(self):
        pass

    def get_param_counts(self, pp_spec):
        if self.param_count_cache is None:
            # Size of phi and chi is amp_count + coeff_count
            amp_count = self.tempfit.get_amp_count(pp_spec)
            param_count = self.get_coeff_count()
            coeff_count = amp_count + param_count

            self.param_count_cache = amp_count, param_count, coeff_count

            logger.info(f'Flux correction parameter counts: amp_count={amp_count}, param_count={param_count}, coeff_count={coeff_count}')

        amp_count, param_count, coeff_count = self.param_count_cache
        return amp_count, param_count, coeff_count

    def get_fit_mask(self, state, pp_spec, pp_temp):

        # Evaluate the basis functions or look them up in the cache
        bases, basis_size, model_masks, basis_masks = self.get_flux_corr_basis(pp_spec)

        mask = { arm: [ None ] * len(pp_spec[arm]) for arm in pp_spec }
        for arm, ei, mi, spec in self.tempfit.enumerate_spectra(pp_spec,
                                                                per_arm=False, per_exp=False,
                                                                include_none=False,
                                                                include_masked=False,
                                                                mask_bits=self.tempfit.mask_bits):

            temp = pp_temp[arm][ei]
            basis = bases[arm][ei]
            model_mask = model_masks[arm][ei]
            basis_mask = basis_masks[arm][ei]

            # Combine masks
            mask[arm][ei] = spec.mask & temp.mask & basis_mask

        return mask

    def get_valid_mask(self, state, pp_spec, pp_temp):
        """
        Return the mask of the pixels where the flux correction can be trusted, for each
        arm and exposure. The value is None for the exposures that are not included in the fit.

        The flux correction is trusted between the first and last pixels it was fitted to,
        including any masked or excluded range in between, where it is interpolated. It is not
        trusted outside this range because extrapolated polynomials can take any value.

        The range is determined for each flux correction function, so when multiple exposures
        or arms share the same function, all of their pixels are considered together.
        """

        def enumerate_spectra():
            return self.tempfit.enumerate_spectra(pp_spec,
                                                  per_arm=self.flux_corr_per_arm,
                                                  per_exp=self.flux_corr_per_exp,
                                                  include_none=False,
                                                  include_masked=False,
                                                  mask_bits=self.tempfit.mask_bits)

        fit_mask = self.get_fit_mask(state, pp_spec, pp_temp)

        # Find the wavelength range covered by the fitted pixels of each flux correction function
        wlim = {}
        for arm, ei, mi, spec in enumerate_spectra():
            wave = spec.wave[fit_mask[arm][ei]]
            if wave.size > 0:
                wmin, wmax = wlim.get(mi, (np.inf, -np.inf))
                wlim[mi] = (min(wmin, wave.min()), max(wmax, wave.max()))

        mask = { arm: [ None ] * len(pp_spec[arm]) for arm in pp_spec }
        for arm, ei, mi, spec in enumerate_spectra():
            if not self.use_flux_corr:
                # The amplitude is constant, there is nothing to extrapolate
                mask[arm][ei] = np.full(spec.wave.shape, True)
            elif mi in wlim:
                mask[arm][ei] = (wlim[mi][0] <= spec.wave) & (spec.wave <= wlim[mi][1])
            else:
                mask[arm][ei] = np.full(spec.wave.shape, False)

        return mask

    def calculate_phi_chi(self, state, spectra, templates, rv):
        """
        Calculate the log-likelihood of an observed spectrum for a template with RV.
        """

        pp_specs = self.tempfit.preprocess_spectra(state, spectra)
        pp_temps = self.tempfit.preprocess_templates(state, pp_specs, templates, rv)
        phi_0, chi_0, ndf_0 = self.eval_phi_chi(pp_specs, pp_temps)
        return self.eval_phi_chi(pp_specs, pp_temps)

    def eval_phi_chi(self, pp_spec, pp_temp, fit_mask=None):
        """
        Calculate the log-likelihood of an observed spectrum for a template with RV.

        It assumes that the templates are already convolved down to the instrumental
        resolution, shifted to some RV and resampled to the detector pixels.

        If `fit_mask` is not provided, it is calculated with `get_fit_mask`.
        """

        if fit_mask is None:
            fit_mask = self.get_fit_mask(None, pp_spec, pp_temp)

        # Size of phi and chi is amp_count + coeff_count
        amp_count, param_count, coeff_count = self.get_param_counts(pp_spec)

        # Evaluate the basis functions or look them up in the cache
        bases, basis_size, model_masks, _ = self.get_flux_corr_basis(pp_spec)

        # Sum up log_L contributions from spectrum - template pairs
        phi = np.zeros((coeff_count,))
        chi = np.zeros((coeff_count, coeff_count))
        ndf = np.zeros((1,))
    
        for arm, ei, mi, spec in self.tempfit.enumerate_spectra(pp_spec,
                                                                per_arm=False, per_exp=False,
                                                                include_none=False,
                                                                include_masked=False,
                                                                mask_bits=self.tempfit.mask_bits):
            
            temp = pp_temp[arm][ei]
            basis = bases[arm][ei]
            model_mask = model_masks[arm][ei]
            wave_mask = fit_mask[arm][ei]

            # Weight from the spectrum (flux_err)
            if spec.sigma2 is not None:
                sigma2 = spec.sigma2
            else:
                sigma2 = None

            # Weight from template (optional)
            if self.tempfit.use_weight and temp.weight is not None:
                weight = temp.weight / temp.weight[temp.mask].sum() * temp.mask.sum()
            else:
                weight = None

            # Verify that the mask is not empty or too few points to fit
            if wave_mask.sum() == 0:
                raise Exception("Too few unmasked values to fit the spectrum.")

            # Degrees of freedom
            ndf += wave_mask.sum()
            
            # Calculate phi and chi and sum up along wavelength
            pp = spec.flux * temp.flux
            cc = temp.flux ** 2
            
            if weight is not None:
                pp *= weight
                cc *= weight
            
            if sigma2 is not None:
                with np.errstate(divide='ignore', invalid='ignore'):
                    pp /= sigma2
                    cc /= sigma2

            pp = pp[wave_mask]
            cc = cc[wave_mask]

            # Calculate the model mask, this is somewhat expensive, so we cache it
            mm = model_mask
            key = (arm, ei, 'mmx')
            if key in self.tensor_cache:
                mmx = self.tensor_cache[key]
            else:
                mmx = np.ix_(mm, mm)
                self.tensor_cache[key] = mmx

            # Although wave_mask might depend on the template, it currently does not
            # We cache the bb matrix here because it's expensive to calculate.
            key = (arm, ei, 'bb')
            if key not in self.tensor_cache:
                self.tensor_cache[key] = basis[:, mm]
            bb = self.tensor_cache[key][wave_mask]
            
            # When we have a different basis for each arm or exposure, most of the
            # bb matrix would be 0 because the coefficients of the rest of the arms
            # should be zero. This can be optimized to speed things up a bit by
            # slicing down the arrays to the rows and columns that have non-zero
            # contribution to phi and chi

            # This is without einsum, calculating phi this way is much faster
            phi[mm] += np.matmul(pp, bb)
            # chi[mmx] += np.sum(cc[:, None, None] * bb[:, :, None] * bb[:, None, :], axis=0)

            # Cache einsum path info, this shaves off about 10% of the time
            if self.einsum_path_info_cache is None:
                self.einsum_path_info_cache = {    
                    'phi': np.einsum_path('i,ij->j', pp, bb, optimize=True)[0],
                    'chi': np.einsum_path('i,ij,ik->jk', cc, bb, bb, optimize=True)[0]
                }

            # With einsum, calculating chi is about 15% faster
            # phi[mm] += np.einsum('i,ij->j', pp, bb, optimize=self.einsum_path_info_cache['phi'])
            chi[mmx] += np.einsum('i,ij,ik->jk', cc, bb, bb, optimize=self.einsum_path_info_cache['chi'])

        if not self.use_flux_corr:
            ndf -= 1
        else:
            ndf -= basis_size

        if np.size(phi) == 1:
            phi = phi.item()

        if np.size(chi) == 1:
            chi = chi.item()

        if np.size(ndf) == 1:
            ndf = ndf.item()

        if self.trace is not None:
            self.trace.on_eval_phi_chi(pp_spec, pp_temp, bases, phi, chi)

        return phi, chi, ndf
    
    def eval_M(self, pp_spec, pp_temp, fit_mask=None):
        """
        Evaluate the design matrix of the linear model of the flux correction, i.e. the basis
        functions multiplied by the template and divided by the flux error. The product with
        the flux correction coefficients is the best fit model in units of the flux error.

        Parameters
        ----------
        pp_spec : dict of list of Spectrum
            Preprocessed spectra for each arm and exposure
        pp_temp : dict of list of Spectrum
            Preprocessed templates for each arm and exposure
        fit_mask : dict of list of ndarray
            Mask of the pixels included in the fit. If not provided, it is calculated
            with `get_fit_mask`.

        Returns
        -------
        ndarray
            Design matrix with the shape of (pixels, coefficients). Pixels of all arms and
            exposures are concatenated.
        """

        # NOTE: this should be consistent with eval_phi_chi

        if fit_mask is None:
            fit_mask = self.get_fit_mask(None, pp_spec, pp_temp)

        bases, _, _, _ = self.get_flux_corr_basis(pp_spec)

        A = []
        for arm, ei, mi, spec in self.tempfit.enumerate_spectra(pp_spec,
                                                                per_arm=False, per_exp=False,
                                                                include_none=False,
                                                                include_masked=False,
                                                                mask_bits=self.tempfit.mask_bits):

            temp = pp_temp[arm][ei]
            mask = fit_mask[arm][ei]

            weight = np.ones(mask.sum())
            if spec.sigma2 is not None:
                weight /= spec.sigma2[mask]
            if self.tempfit.use_weight and temp.weight is not None:
                weight *= temp.weight[mask] / temp.weight[temp.mask].sum() * temp.mask.sum()

            A.append(bases[arm][ei][mask] * (temp.flux[mask] * np.sqrt(weight))[:, None])

        return np.concatenate(A)

    def eval_a(self, phi, chi):
        if not self.use_flux_corr:
            a = phi / chi
        else:
            a, _, _, _ = np.linalg.lstsq(chi, phi, rcond=self.flux_corr_rcond)
        return a

    def eval_nu2(self, phi, chi):
        # Importance at the optimum in the flux amplitude / correction parameters.
        if not self.use_flux_corr:
            nu2 = phi ** 2 / chi
        else:
            nu2 = np.empty(phi.shape[:-1])
            for i in np.ndindex(nu2.shape):
                a, _, _, _ = np.linalg.lstsq(chi[i], phi[i], rcond=self.flux_corr_rcond)
                nu2[i] = np.dot(phi[i], a)
        
        if self.trace is not None:
            self.trace.on_eval_nu2(phi, chi, nu2)
        
        return nu2
    
    def eval_log_L_phi_chi(self, phi, chi):
        # Likelihood at the optimum in the flux amplitude / correction parameters.
        log_L = 0.5 * self.eval_nu2(phi, chi)

        if self.trace is not None:
            self.trace.on_eval_log_L_phi_chi(phi, chi, log_L)

        return log_L
    
    def eval_log_L_a(self, phi, chi, a):
        # Likelihood as a function of flux correction coefficients
        if not self.use_flux_corr:
            log_L = a * phi - 0.5 * a * a * chi
        else:
            log_L = np.squeeze(np.matmul(a[..., None, :], phi[..., :, None]) -
                               0.5 * np.matmul(a[..., None, :], np.matmul(chi, a[..., :, None])))

        if self.trace is not None:
            self.trace.on_eval_log_L_a(phi, chi, a, log_L)
        
        return log_L
    
    def eval_log_L(self, pp_spec, pp_temp, /, a=None, return_phi_chi=False):
        """
        Calculate the value of the likelihood function given a the preprocessed exposures
        and templates.

        Templates are assumed to be Doppler shifted to a certain RV and resampled to
        the same grid as the spectra.
        
        This function does not add the log of priors and must not be called directly.
        """

        # Depending on whether the flux correction coefficients `a`
        # are supplied, calculate the log likelihood at the optimum of
        # flux correction or at the specified flux correction values.
        phi, chi, ndf = self.eval_phi_chi(pp_spec, pp_temp)

        if a is None:
            log_L = self.eval_log_L_phi_chi(phi, chi)
        else:
            log_L = self.eval_log_L_a(phi, chi, a)

        if return_phi_chi:
            return log_L, phi, chi, ndf
        else:
            return log_L

    def calculate_coeffs(self, state, pp_spec, pp_temp, a=None):
        """
        Given a set of spectra and preprocessed templates, calculate the
        flux correction coefficients.

        If flux correction coefficients are provided in `a`, they're returned
        without modification.
        """

        if a is None:
            phi, chi, ndf = self.eval_phi_chi(pp_spec, pp_temp)
            a = self.eval_a(phi, chi)

        if np.ndim(a) > 1:
            a = a.squeeze(0)

        return a
    
    def eval_flux_corr(self, spectra, templates, rv, a=None):
        """
        Evaluate the flux correction for each exposure in each arm
        """

        if a is None:
            phi, chi, ndf = self.eval_phi_chi(spectra, templates, rv)
            a = self.eval_a(phi, chi)
        
        flux_corr = {}
        for arm in spectra:
            flux_corr[arm] = []
            ei = 0
            for ii, spec in enumerate(spectra[arm] if isinstance(spectra[arm], list) else [spectra[arm]]):
                if spec is not None:
                    flux_corr[arm].append(np.dot(self.flux_corr_basis_cache[arm][ei], a))
                    ei += 1
                else:
                    flux_corr[arm].append(None)

        return flux_corr

    def calculate_F_full_phi_chi(self, state, spectra, templates, rv_0, step=None):
        # Evaluate the Fisher matrix from the first and second derivatives of
        # phi and chi around rv_0, based on the flux correction formulate

        # We need to pack and unpack phi and chi because numdifftools don't
        # properly handle multivariate functions of higher dimensions.

        def pack_phi_chi(phi, chi):
            return np.concatenate([np.ravel(phi), np.ravel(chi)])

        def unpack_phi_chi(phi_chi, size):
            return phi_chi[:size], phi_chi[size:].reshape((size, size))

        def phi_chi(rv):
            phi, chi, ndf = self.calculate_phi_chi(state, spectra, templates, rv)
            return pack_phi_chi(phi, chi)

        # Calculate a_0
        phi_0, chi_0, ndf_0 = self.calculate_phi_chi(state, spectra, templates, rv_0)
        a_0 = self.eval_a(phi_0, chi_0)

        # First and second derivatives of the matrix elements by RV
        d_phi_chi = nd.Derivative(phi_chi, step=step)
        dd_phi_chi = nd.Derivative(phi_chi, step=step, n=2)

        d_phi_0, d_chi_0 = unpack_phi_chi(d_phi_chi(np.atleast_1d(rv_0)), np.size(phi_0))
        dd_phi_0, dd_chi_0 = unpack_phi_chi(dd_phi_chi(np.atleast_1d(rv_0)), np.size(phi_0))

        if not self.use_flux_corr:
            # TODO: use special calculations from Alex
            # Get the dtype from phi_0, even if it's a scalar
            np.dtype
            F = np.empty((2, 2), dtype=float)
            F[0, 0] = chi_0
            F[1, 0] = F[0, 1] = d_phi_0   # TODO: is this correct here?
            F[1, 1] = -a_0 * dd_phi_0 + 0.5 * a_0**2 * dd_chi_0
        else:
            # Assemble the Fisher matrix
            ndf = phi_0.size
            F = np.empty((ndf + 1, ndf + 1), dtype=phi_0.dtype)

            F[:ndf, :ndf] = chi_0
            F[-1, :-1] = F[:-1, -1] = -d_phi_0 + np.matmul(d_chi_0, a_0)
            F[-1, -1] = - np.dot(a_0, dd_phi_0) + 0.5 * np.dot(a_0, np.matmul(dd_chi_0, a_0))

        return F, np.linalg.inv(F)
    
    def calculate_F_full_alex(self, state, spectra, templates, rv, step=None):
        # Calculate the Fisher matrix numerically from a local finite difference
        # around `rv` in steps of `step`.

        # TODO: what if we are fitting the continuum as well?

        if not isinstance(spectra, Iterable):
            spectra = [ spectra ]
        if not isinstance(templates, Iterable):
            templates = [ templates ]

        if step is None:
            step = 0.001 * rv

        # TODO: Verify math in sum over spectra - templates

        psi00 = 0.0
        psi01 = 0.0
        psi11 = 0.0
        psi02 = 0.0
        phi02 = 0.0
        phi00 = 0.0

        for arm in spectra:
            temp = templates[arm]
            for ei, spec in enumerate(spectra[arm] if isinstance(spectra[arm], list) else [spectra[arm]]):
                spec = self.tempfit.process_spectrum(state, arm, ei, spec)

                temp0 = self.tempfit.process_template(state, arm, temp, spec, rv)
                temp1 = self.tempfit.process_template(state, arm, temp, spec, rv + step)
                temp2 = self.tempfit.process_template(state, arm, temp, spec, rv - step)

                # Calculate the centered diffence of the flux
                d1 = 0.5 * (temp2.flux - temp1.flux) / step
                d2 = (temp1.flux + temp2.flux - 2 * temp0.flux) / step

                # Build the different terms
                s2 = spec.flux_err ** 2
                psi00 += np.sum(temp0.flux * temp0.flux / s2)
                psi01 += np.sum(temp0.flux * d1 / s2)
                psi11 += np.sum(d1 * d1 / s2)
                psi02 += np.sum(temp0.flux * d2 / s2)
                phi02 += np.sum(spec.flux * d2 / s2)
                phi00 += np.sum(spec.flux * temp0.flux / s2)
        
        chi = psi00
        a0 = phi00 / psi00
        
        F00 = psi00
        F01 = a0 * psi01
        F11 = a0 ** 2 * (psi02 - phi02 / a0 + psi11)

        F = np.array([[F00, F01], [F01, F11]])

        return -F, np.linalg.inv(F)
       
    def calculate_F(self, state, spectra, templates,
                    rv_0, rv_fixed=None,
                    step=None, mode='full', method='hessian'):
                    
        # Calculate the Fisher matrix using different methods

        if mode == 'full' and method == 'phi_chi':
            return self.calculate_F_full_phi_chi(state, spectra, templates, rv_0, step=step)
        elif mode == 'full' and method == 'alex':
            return self.calculate_F_full_alex(state, spectra, templates, rv_0, step=step)
        else:
            # Revert back to numeric differentiation
            return self.tempfit.calculate_F(state, spectra, templates,
                                            rv_0, rv_fixed=rv_fixed,
                                            step=step, mode=mode, method=method)

    def eval_rv_error_alex(self, spectra, templates, rv_0, step=1.0):
        """
        Calculate the RV fitting error around the best fit value using
        numerical differentiation of the matrix elements of phi and chi.
        """

        def nu(rv):
            phi, chi, ndf = self.eval_phi_chi(spectra, templates, rv)
            return np.sqrt(self.eval_nu2(phi, chi))

        # Second derivative by RV
        dd_nu = nd.Derivative(nu, step=step, n=2)

        nu_0 = nu(rv_0)
        dd_nu_0 = dd_nu(rv_0)

        return -1.0 / (nu_0 * dd_nu_0)
    
    def eval_correction(self, state, pp_specs, pp_temps, a=None):
        """
        Evaluate the flux correction for each arm and exposure.

        Parameters
        ----------
        state : object
            Fitting state used to calculate flux correction coefficients.
        pp_specs : dict
            Preprocessed spectra, keyed by arm.
        pp_temps : dict
            Preprocessed templates, keyed by arm.
        a : array-like, optional
            Flux correction coefficients. If None, calculate them from state.

        Returns
        -------
        corrections : dict
            Flux corrections, keyed by arm and exposure.
        correction_masks : dict
            Masks of the pixels where the flux correction can be trusted, keyed by arm
            and exposure. See `get_valid_mask`.
        """

        def eval_flux_corr(basis, a):
            # Evaluate the flux correction model

            if self.use_flux_corr:
                # Full flux correction
                corr = np.dot(basis, a)
            else:
                # This is an amplitude only
                corr = a

            return corr

        if a is None:
            a = self.calculate_coeffs(state, pp_specs, pp_temps)

        bases, basis_size, basis_mask, wave_mask = self.get_flux_corr_basis(pp_specs)

        corrections = { arm: [] for arm in pp_specs }
        correction_masks = self.get_valid_mask(state, pp_specs, pp_temps)

        for arm in pp_specs:
            for ei, spec in enumerate(pp_specs[arm]):
                if spec is not None and bases[arm][ei] is not None:
                    corrections[arm].append(eval_flux_corr(bases[arm][ei], a))
                else:
                    corrections[arm].append(None)

        return corrections, correction_masks

    def _append_model_impl(self, spec, corr, normalization, apply_normalization=False):
        super()._append_model_impl(spec, corr, normalization, apply_normalization=apply_normalization)

        if apply_normalization and normalization is not None:
            spec.flux_corr = corr * normalization
        else:
            spec.flux_corr = corr

    def _apply_correction_impl(self, spec, template=False):
        if spec.flux_corr is not None:
            if not template:
                spec.multiply(1.0 / spec.flux_corr, observed_only=True)
            else:
                spec.multiply(spec.flux_corr, observed_only=True)