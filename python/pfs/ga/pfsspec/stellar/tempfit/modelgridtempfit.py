import logging
from deprecated import deprecated
from types import SimpleNamespace
import numpy as np
from numpy.linalg import LinAlgError
from scipy.optimize import curve_fit, minimize
from scipy.optimize import minimize_scalar, basinhopping
from scipy.special import factorial
import numdifftools as nd

from pfs.ga.pfsspec.core.sampling import MCMC
from pfs.ga.pfsspec.core import Physics
from pfs.ga.pfsspec.core.sampling import Parameter, Distribution
from pfs.ga.pfsspec.core.util.timer import Timer
from pfs.ga.pfsspec.core.util.args import get_arg

from .tempfit import TempFit
from .tempfitflag import TempFitFlag
from .modelgridtempfitstate import ModelGridTempFitState
from .modelgridtempfitresults import ModelGridTempFitResults
from .modelgridtempfittrace import ModelGridTempFitTrace

from .setup_logger import logger

class ModelGridTempFit(TempFit):
    """
    Performs radial velocity fitting by interpolating templates from
    a model spectrum grid. It can either maximize the likelihood function
    or the significance function of Kaiser (2004).

    Variables
    ---------
    template_grids : dict
        Dictionary of model grids for each spectrograph arm
    params_0 : dict
        Initial template parameters
    params_fixed : dict
        Template parameters that are fixed
    params_bounds : dict
        Bounds for the template parameters
    params_priors : dict
        Prior distributions for the template parameters
    params_steps : dict
        Step sizes for MCMC and numerical differentiation of the template parameters
    """

    PARAM_SCALE_DEFAULT = {
        'T_eff': 1000.0,
        'log_g': 1.0,
        'M_H': 1.0,
        'Fe_H': 1.0,
        'a_M': 1.0,
        'C_M': 1.0,
        'C': 1.0,
        'ebv': 0.1
    }

    PARAM_BIAS_DEFAULT = {
        'T_eff': 4000.0,
        'log_g': 2.5,
        'M_H': 0.0,
        'Fe_H': 0.0,
        'a_M': 0.0,
        'C_M': 0.0,
        'C': 0.0,
        'ebv': 0.0
    }

    def __init__(
            self,
            trace=None,
            correction_model=None,
            extinction_model=None,
            orig=None
    ):
        
        """
        Initialize the template fitting problem.
        """
        
        super().__init__(
            trace=trace,
            correction_model=correction_model,
            extinction_model=extinction_model,
            orig=orig)

        if not isinstance(orig, ModelGridTempFit):
            self.push_down_convolution = True
            self.template_grids = None       # Model grids for each spectrograph arm
            self.synthmag_grids = None       # Template grids to calculate synthetic magnitudes

            self.template_interpolation = None      # Template interpolation used everywhere: 'linear', 'cubic' or None for the default of the grid
            self.template_cubic_params = None       # List of template parameters to use cubic interpolation along
            
            self.params_0 = None             # Dict of initial template parameters
            self.params_fixed = None         # List of names of template params not fitted
            self.params_bounds = None        # Template parameter bounds
            self.params_priors = None        # Dict of callables for each parameter
            self.params_steps = None         # Spec size for each parameter
            self.params_scale = None         # Scaling factor for each parameter to improve numerical stability
            self.params_bias = None          # Bias for each parameter to improve numerical stability
            self.params_main = [ 'M_H', 'T_eff', 'log_g' ]      # The fit is bad if any of these is at the edge

            self.T_eff_peak_gap = 0.5        # Minimum gap between the peak of log L and the second peak when guessing T_eff, see `calculate_peak_gap`
            self.T_eff_peak_distance = 1500  # Minimum distance of the second peak, in K
        else:
            self.push_down_convolution = orig.push_down_convolution
            self.template_grids = orig.template_grids
            self.synthmag_grids = orig.synthmag_grids

            self.template_interpolation = orig.template_interpolation
            self.template_cubic_params = orig.template_cubic_params

            self.params_0 = orig.params_0
            self.params_fixed = orig.params_fixed
            self.params_bounds = orig.params_bounds
            self.params_priors = orig.params_priors
            self.params_steps = orig.params_steps
            self.params_scale = orig.params_scale
            self.params_bias = orig.params_bias
            self.params_main = orig.params_main

            self.T_eff_peak_gap = orig.T_eff_peak_gap
            self.T_eff_peak_distance = orig.T_eff_peak_distance
            
    def reset(self):
        super().reset()

    def __enumerate_params(self):
        grid = self.template_grids[list(self.template_grids.keys())[0]]
        for i, p, ax in grid.enumerate_axes():
            yield p, Parameter(p)

        if self.extinction_model is not None:
            yield 'ebv', Parameter('ebv')

    def add_args(self, config, parser):
        super().add_args(config, parser)

        parser.add_argument('--T_eff_peak_gap', type=float, help='Minimum gap to the second peak of log L when guessing T_eff, relative to the height of the peak above the median.\n')
        parser.add_argument('--T_eff_peak_distance', type=float, help='Minimum distance of the second peak of log L when guessing T_eff, K.\n')
    
    def init_from_args(self, script, config, args):
        super().init_from_args(script, config, args)

        self.T_eff_peak_gap = get_arg('T_eff_peak_gap', self.T_eff_peak_gap, args)
        self.T_eff_peak_distance = get_arg('T_eff_peak_distance', self.T_eff_peak_distance, args)
    
        # Look up template parameters from the command-line. Figure out the ones that
        # are sampled randomly and ones that are fixed
        params = { k: param for k, param in self.__enumerate_params() }

        grid = self.template_grids[list(self.template_grids.keys())[0]]
        for i, p, ax in grid.enumerate_axes():
            params[p].init_from_args(args)

        if self.extinction_model is not None:
            params['ebv'].init_from_args(args)

        self.params_0 = {}
        self.params_fixed = {}
        self.params_bounds = {}
        self.params_priors = {}
        self.params_steps = {}
        self.params_scale = {}
        self.params_bias = {}
        
        # Add parameters and priors
        for p in params:
            x_0, bounds, fixed = params[p].generate_initial_value()
            step = params[p].generate_step_size(step_size_factor=0.1)
            self.params_0[p] = x_0
            self.params_bounds[p] = bounds
            self.params_steps[p] = step

            if params[p].has_scale():
                self.params_scale[p] = params[p].scale
            elif p in self.PARAM_SCALE_DEFAULT:
                self.params_scale[p] = self.PARAM_SCALE_DEFAULT[p]
            else:
                self.params_scale[p] = 1.0

            if params[p].has_bias():
                self.params_bias[p] = params[p].bias
            elif p in self.PARAM_BIAS_DEFAULT:
                self.params_bias[p] = self.PARAM_BIAS_DEFAULT[p]
            else:
                self.params_bias[p] = 0.0

            if fixed:
                self.params_fixed[p] = x_0

            if params[p].has_dist():
                self.params_priors[p] = params[p].get_dist()

    def create_trace(self):
        return ModelGridTempFitTrace()

    def interpolate_template(self, grid, **kwargs):
        # Interpolate a template with the interpolation method that is currently set
        return grid.interpolate_model(
            interpolation=self.template_interpolation,
            cubic_params=self.template_cubic_params,
            **kwargs)

    def get_templates(self, state, spectra, params):
        # Return the templates corresponding to the parameters.
        # Different grids are used for the different arms

        templates = {}
        missing = False
        for arm in spectra:
            # There are no wavelength limits for the arms that are left out of the fit
            if state.template_wlim is not None and arm not in state.template_wlim:
                continue

            grid = self.template_grids[arm]

            if self.template_psf is not None:
                psf = self.template_psf[arm]
            else:
                psf = None 

            if state.template_wlim is not None:
                wlim = state.template_wlim[arm]
            else:
                wlim = None

            temp = self.interpolate_template(grid, psf=psf, wlim=wlim, **params)

            # Interpolation failed
            if temp is None:
                missing = True
                break

            templates[arm] = temp

        return templates, missing

    def get_normalization(self, state, spectra, templates=None, rv_0=None, params_0=None, params_fixed=None, **kwargs):
        # Calculate a normalization factor for the spectra, as well as
        # the templates assuming an RV=0 and params_0 for the template.
        # This is just a factor to bring spectra to the same scale and avoid
        # very large numbers in the Fisher matrix

        if params_0 is not None:
            params = params_0
        elif kwargs is not None and len(kwargs) > 0:
            params = kwargs
        elif self.params_0 is not None:
            params = self.params_0
        else:
            params = None

        if params_fixed is not None:
            pass
        elif self.params_fixed is not None:
            params_fixed = self.params_fixed

        if params is not None and params_fixed is not None:
            params = { **params, **params_fixed }

        if templates is not None:
            missing = False
        else:
            templates, missing = self.get_templates(state, spectra, params)
            
        if missing:
            raise Exception(f"Template parameters {params} are outside the grid.")
        else:
            return super().get_normalization(state, spectra, templates, rv_0=rv_0)
        
    def process_template_impl(self, state, arm, template, spectrum, rv, psf=None, wlim=None):
        # Skip convolution because convolution is pushed down to the
        # model interpolator to support caching            
        if self.push_down_convolution:
            psf = None

        return super().process_template_impl(state, arm, template, spectrum, rv, psf=psf, wlim=wlim)
        
    def calculate_log_L(
            self,
            state,
            spectra,
            templates,
            rv, rv_prior=None,
            params=None, params_fixed=None, params_priors=None,
            a=None,
            pp_spec=None,
            fluxes=None,
            ignore_missing_template=False
    ):
        
        """
        Calculate the logarithm of the likelihood at the given values of RV.
        
        The function calls into the underlying correction model to calculate log L
        and adds the contribution of the priors. While RV can be a vector, the
        model parameters are assumed to be fixed.
        """

        rv_prior = rv_prior if rv_prior is not None else state.rv_prior
        params = params if params is not None else state.params_0
        params_fixed = params_fixed if params_fixed is not None else state.params_fixed
        params_priors = params_priors if params_priors is not None else state.params_priors

        if params is not None and params_fixed is not None:
            params = { **params, **params_fixed }

        if templates is None:
            templates, missing = self.get_templates(state, spectra, params)
        else:
            missing = False

        if missing:
            msg = f"Template parameters {params} are outside the grid."
            if ignore_missing_template:
                log_L = np.nan
                logger.debug(msg)
            else:
                raise Exception(msg)
        else:
            ebv = params['ebv'] if 'ebv' in params else None
            ebv = params_fixed['ebv'] if params_fixed is not None and 'ebv' in params_fixed else ebv
            ebv_prior = params_priors['ebv'] if params_priors is not None and 'ebv' in params_priors else None

            # NOTE: superclass can apply the extinction to the templates but cannot
            #       optimize it so we pass in the value but the prior is calculated
            #       after

            log_L = super().calculate_log_L(state,
                                            spectra, templates,
                                            rv, rv_prior=rv_prior,
                                            ebv=ebv,
                                            a=a,
                                            pp_spec=pp_spec)
            
            # Add the contribution from the parameter priors, including ebv
            if params_priors is not None:
                for p in params_priors.keys():
                    if p in params:
                        log_L += self.eval_prior(params_priors[p], params[p])

            # Calculate the synthetic magnitudes and compare them to the observed ones
            # Do it instrument by instrument and only take into account colors calculated
            # from adjacent filters, only when the corresponding observed fluxes are available
            if self.synthmag_filters is not None and fluxes is not None:
                log_L += self.eval_synth_flux_log_L(
                    fluxes,
                    rv,
                    params['ebv'] if 'ebv' in params else None,
                    params)

        return log_L

    def get_synthmag_templates(self, instrument, bands, templates=None, params=None, ebv=None):
        """
        Interpolate the templates to calculate the synthetic fluxes from. The templates of the
        spectrograph arms are not used here because they are often limited in wavelength.

        See `TempFit.get_synthmag_templates` for the parameters.
        """

        res = {}
        grid = None
        temp = None
        for band in bands:
            # Find the template that covers the band
            if temp is not None:
                # Only reuse the template if it is from the same grid and covers the filter
                filter = self.synthmag_filters[instrument][band]
                if grid is not self.synthmag_grids[instrument][band] or \
                   temp.wave[0] >= filter.wave[0] or temp.wave[-1] <= filter.wave[-1]:
                    
                    temp = None
            
            if temp is None:
                # Otherwise interpolate a new template
                grid = self.synthmag_grids[instrument][band]
                if grid is not None:
                    
                    # Make sure all parameters of the grid are constrained, regardless of
                    # the fitted parameters
                    # TODO: add method to ModelGrid to return default parameters
                    pp = { p: 0.0 for i, p, ax in grid.enumerate_axes() }
                    pp.update(params)

                    temp = self.interpolate_template(grid, **pp)

                    if temp is not None:
                        # Apply extinction
                        if self.extinction_model is not None and ebv is not None:
                            # TODO: we could cache the extinction curve for each grid
                            ext_curve = self.extinction_model.eval_extinction_single(temp)
                            self.extinction_model.apply_extinction_single(temp, ebv, ext_curve)

            # Skip bands without a template
            if temp is not None:
                res[band] = temp

        return res
        
    def map_log_L(self, state, spectra, templates=None, fluxes=None, size=10,
                  rv=None, rv_prior=None, rv_bounds=None,
                  params=None, params_fixed=None, params_priors=None, params_bounds=None,
                  squeeze=False):
        
        # Evaluate log L on a grid

        rv_prior = rv_prior if rv_prior is not None else state.rv_prior
        rv_bounds = rv_bounds if rv_bounds is not None else state.rv_bounds
        params_priors = params_priors if params_priors is not None else state.params_priors
        params_bounds = params_bounds if params_bounds is not None else state.params_bounds
        params_fixed = params_fixed if params_fixed is not None else state.params_fixed

        params_fixed = params_fixed if params_fixed is not None else {}
        params_free = self.determine_free_params(params_fixed)

        # Initialize flux correction or continuum models for each arm and exposure
        self.init_correction_models(spectra, rv_bounds=rv_bounds)
        self.init_extinction_curves(spectra)

        # Generate the map axes
        def get_axis(name, value, bounds, prior):
            if value is None:
                if bounds is not None:
                    min, max = bounds
                elif prior is not None and prior.has_min_max():
                    min, max = prior.get_min_max()
                else:
                    raise Exception(f"Can't determine bounds for parameter `{name}` for map generation.")
                
                value = np.linspace(min, max, size + 1, endpoint=True)

            return np.atleast_1d(value)

        axes = []
        labels = []

        rvv = get_axis('rv', rv, rv_bounds, rv_prior)
        if not squeeze or rvv.size > 1:
            axes.append(rvv)
            labels.append('rv')
        shape = rvv.shape
        
        ppv = {}
        for p in params_free:
            v = get_axis(p, params[p] if params is not None and p in params else None, 
                         params_bounds[p] if params_bounds is not None and p in params_bounds else None,
                         params_priors[p] if params_priors is not None and p in params_priors else None)
            ppv[p] = v
            if not squeeze or v.size > 1:
                axes.append(v)
                labels.append(p)
            shape += v.shape
            
        # Construct the data cube    
        log_L = np.empty(shape)
        
        # Iterate over the grid and evaluate the function
        for ix in np.ndindex(*shape):
            rv = rvv[ix[0]]
            pp = {}
            for i, (p, v) in enumerate(ppv.items()):
                pp[p] = v[ix[i + 1]]

            lp = self.calculate_log_L(state,
                                      spectra, templates, fluxes=fluxes,
                                      rv=rv,
                                      rv_prior=rv_prior,
                                      params={ **pp, **params_fixed },
                                      params_priors=params_priors,
                                      ignore_missing_template=True)
            log_L[ix] = lp
            
        if squeeze:
            log_L = log_L.squeeze()

        if self.trace is not None:
            params = { l: v for l, v in zip(labels, axes) }
            self.trace.on_map_log_L(spectra, templates, params, log_L)

        return log_L, axes, labels
        
    #region Fisher matrix evaluation

    def determine_grid_bounds(self, params_bounds, params_free):
        # Param bounds are taken from grid limits, which is not the best solution
        # with grids having jagged edges

        # Silently assume that grids have the same axis for each arm
        grid = self.template_grids[list(self.template_grids.keys())[0]]

        bounds = {}
        for p in params_free:
            if grid.has_axis(p):
                # Use grid bounds if params_bounds is None
                if params_bounds is None or p not in params_bounds or params_bounds[p] is None:
                    # Use axis limits from the grid
                    bounds[p] = (grid.get_axis(p).values.min(), grid.get_axis(p).values.max())
                else:
                    # Override bounds if outside the grid
                    bounds[p] = (max(params_bounds[p][0], grid.get_axis(p).values.min()),
                                min(params_bounds[p][1], grid.get_axis(p).values.max()))

        return bounds
    
    def determine_free_params(self, params_fixed):
        # Enumerate grid parameters in order and filter out values that should be kept fixed
        # Order is important because arguments are passed by position to the cost function

        for k, grid in self.template_grids.items():
            params_free = [p for i, p, ax in grid.enumerate_axes() if params_fixed is None or p not in params_fixed]
            break  # return from loop after very first iter!

        if self.extinction_model is not None and (params_fixed is None or 'ebv' not in params_fixed):
            params_free.append('ebv')

        return params_free
            
    def get_param_packing_functions(self, params_free, mode='full'):
        # Correction model packing functions
        pp_a, up_a, pb_a = self._get_param_packing_functions_a(mode=mode)

        # Other parameter packing functions
        pp_params, up_params, pb_params = self._get_param_packing_functions_params(params_free, mode=mode)
        pp_rv, up_rv, pb_rv = self._get_param_packing_functions_rv(mode=mode)

        if pp_params is None:
            # If we don't optimize for the model parameters
            return super().get_param_packing_functions(mode=mode)
        else:
            if mode == 'full' or (pp_a is not None and pp_rv is not None):
                def pack_params(a, params, rv):
                    return np.concatenate([ pp_a(a), pp_params(params), pp_rv(rv) ], axis=-1)
                
                def unpack_params(a_params_rv):
                    rv = up_rv(a_params_rv[..., -1])
                    params = up_params(a_params_rv[..., :-1])
                    a = up_a(a_params_rv[..., :-1 - len(params)])
                    
                    return a, params, rv

                def pack_bounds(a_bounds, params_bounds, rv_bounds):
                    return pb_a(a_bounds) + pb_params(params_bounds) + pb_rv(rv_bounds)
            elif pp_a is None and pp_rv is not None:
                # params + RV only
                def pack_params(params, rv):
                    return np.concatenate([ pp_params(params), pp_rv(rv) ], axis=-1)
                
                def unpack_params(params_rv):
                    rv = up_rv(params_rv[..., -1])
                    params = up_params(params_rv[..., :-1])
                    
                    return params, rv

                def pack_bounds(params_bounds, rv_bounds):
                    return pb_params(params_bounds) + pb_rv(rv_bounds)
            elif pp_a is not None and pp_rv is None:
                # coefficients + params only
                def pack_params(a, params):
                    return np.concatenate([ pp_a(a), pp_params(params) ], axis=-1)
                
                def unpack_params(a_params):
                    params = up_params(a_params)
                    a = up_a(a_params[:-len(params)])
                    
                    return a, params

                def pack_bounds(a_bounds, params_bounds):
                    return pb_a(a_bounds) + pb_params(params_bounds)
            elif pp_a is None and pp_rv is None:
                # params only
                pack_params, unpack_params, pack_bounds = pp_params, up_params, pb_params
            else:
                pack_params, unpack_params, pack_bounds = None, None, None

        return pack_params, unpack_params, pack_bounds
        
    def _get_param_packing_functions_params(self, params_free, mode='full'):
        """
        Return functions that pack and unpack the parameters subject to optimization
        into a single 1d or 2d array and back.
        """

        modes = mode.split('_')

        if mode == 'full' or 'params' in modes:
            def pack_params(params):
                pp = np.array([ params[k] for k in params_free ])
                if np.ndim(pp) == 2:
                    pp = pp.T
                elif np.ndim(pp) < 2:
                    pp = pp[None, :]
                return pp
            
            def unpack_params(params):
                pp = {}
                for i, p in enumerate(params_free):
                    pp[p] = params[..., -len(params_free) + i]
                    if pp[p].size == 1:
                        pp[p] = pp[p].item()
                return pp

            def pack_bounds(params_bounds):
                if params_bounds is not None:
                    bounds = [ params_bounds[k] if k in params_bounds else None for k in params_free ]
                else:
                    bounds = [ None for k in params_free ]
                                
                return bounds
        elif 'params' not in modes:
            pack_params, unpack_params, pack_bounds = None, None, None
        else:
            raise NotImplementedError()
        
        return pack_params, unpack_params, pack_bounds
        
    def get_objective_function(self, state,
                               spectra, fluxes,
                               rv_0, rv_fixed, rv_prior,
                               params_0, params_priors, params_free, params_fixed=None,
                               mode='full',
                               pp_spec=None):
    
        """
        Return the objective function and parameter packing/unpacking functions for optimizers

        Parameters
        ----------
        spectra : dict or dict of list
            Dictionary of spectra for each arm and exposure
        """
        
        # Return the objection functionfor optimizers
        # log_L: evaluate the log likelihood

        pack_params, unpack_params, pack_bounds = self.get_param_packing_functions(params_free, mode=mode)
        
        if mode == 'full' or mode == 'a_params_rv':
            def log_L(a_params_rv):
                a, params, rv = unpack_params(a_params_rv)
                params = { **params, **params_fixed }
                templates, missing = self.get_templates(state, spectra, params)

                if missing:
                    # Trying to extrapolate outside the grid
                    return -np.inf
                else:
                    log_L = self.calculate_log_L(state,
                                                 spectra, templates, fluxes=fluxes,
                                                 rv=rv, rv_prior=rv_prior,
                                                 params=params, params_priors=params_priors,
                                                 a=a,
                                                 pp_spec=pp_spec)
                    return log_L
        elif mode == 'params_rv':
            def log_L(params_rv):
                params, rv = unpack_params(params_rv)
                params = { **params, **params_fixed }
                templates, missing = self.get_templates(state, spectra, params)

                if missing:
                    # Trying to extrapolate outside the grid
                    return -np.inf
                else:
                    log_L = self.calculate_log_L(state,
                                                 spectra, templates, fluxes=fluxes,
                                                 rv=rv, rv_prior=rv_prior,
                                                 params=params, params_priors=params_priors,
                                                 pp_spec=pp_spec)
                    return log_L
        elif mode == 'params':
            def log_L(params):
                params = unpack_params(params)
                params = { **params, **params_fixed }
                templates, missing = self.get_templates(state, spectra, params)

                if missing:
                    # Trying to extrapolate outside the grid
                    return -np.inf
                else:
                    log_L = self.calculate_log_L(state,
                                                 spectra, templates, fluxes=fluxes,
                                                 rv=rv_0, rv_prior=rv_prior,
                                                 params=params, params_priors=params_priors,
                                                 pp_spec=pp_spec)
                    return log_L
        elif mode == 'rv':
            def log_L(rv):
                rv = unpack_params(rv)
                params = { **params_0, **params_fixed }
                templates, missing = self.get_templates(state, spectra, params)

                if missing:
                    # Trying to extrapolate outside the grid
                    return -np.inf
                else:
                    log_L = self.calculate_log_L(state,
                                                 spectra, templates, fluxes=fluxes,
                                                 rv=rv, rv_prior=rv_prior,
                                                 params=params, params_priors=params_priors,
                                                 pp_spec=pp_spec)
                    return log_L
        else:
            raise NotImplementedError()
        
        return log_L, pack_params, unpack_params, pack_bounds

    def check_bounds_edge(self, state, tol=0.1):
        """
        Check if the fitted parameters are at the edge of the bounds.
        """

        super().check_bounds_edge(state, tol=tol)

        for p in state.params_free:
            state.params_flags[p], state.flags = self._check_param_bounds_edge(
                name=p,
                fixed=False,
                fit=state.params_fit[p],
                bounds=state.params_bounds[p] if state.params_bounds is not None and p in state.params_bounds else None,
                prior=state.params_priors[p] if state.params_priors is not None and p in state.params_priors else None,
                param_flags=state.params_flags[p],
                all_flags=state.flags,
                scale=state.params_scale[p],
                main=p in self.params_main,
                tol=tol
            )

    def check_prior_unlikely(self, state, lp_limit=-5):
        """
        Check if the priors are unlikely. This is a warning only, not an error.
        """

        super().check_prior_unlikely(state, lp_limit=lp_limit)
        
        if state.params_fit is not None and state.params_priors is not None:
            for p in state.params_fit:
                state.params_flags[p], state.flags = self._check_param_prior_unlikely(
                    name=p,
                    fixed=False,
                    fit=state.params_fit[p],
                    prior=state.params_priors[p] if state.params_priors is not None and p in state.params_priors else None,
                    param_flags=state.params_flags[p] if state.params_flags is not None and p in state.params_flags else TempFitFlag.OK,
                    all_flags=state.flags,
                    lp_limit=lp_limit)

    def calculate_F(self, state,
                    spectra, fluxes,
                    rv_0, params_0,
                    rv_bounds=None, rv_prior=None, rv_fixed=None,
                    params_bounds=None, params_priors=None, params_fixed=None,
                    step=None, mode='full', method='hessian',
                    pp_spec=None):
        
        """
        Evaluate the Fisher matrix around the provided rv_0 and params_0
        values. The corresponding a_0 best fit flux correction will be
        evaluated at the optimum. The Hessian will be calculated wrt either
        RV only, or rv and the template parameters or rv, the template parameters
        and the flux correction coefficients. Alternatively, the covariance
        matrix will be determined using MCMC.

        When `method` is 'jacobian', the matrix is calculated from the first derivatives
        of the model instead of the second derivatives of log L, see `eval_F_jacobian`.
        """

        # Collect fixed and free template parameters
        rv_fixed = rv_fixed if rv_fixed is not None else self.rv_fixed
        rv_prior = rv_prior if rv_prior is not None else self.rv_prior
        rv_bounds = rv_bounds if rv_bounds is not None else self.rv_bounds

        params_priors = params_priors if params_priors is not None else self.params_priors
        
        params_fixed = params_fixed if params_fixed is not None else self.params_fixed
        params_free = self.determine_free_params(params_fixed)
        
        params_bounds = params_bounds if params_bounds is not None else self.params_bounds
        params_bounds = self.determine_grid_bounds(self.params_bounds, params_free)
        
        # Get objective function
        log_L, pack_params, unpack_params, pack_bounds = self.get_objective_function(
            state,
            spectra, fluxes,
            rv_0, rv_fixed, rv_prior,
            params_0, params_priors, params_free, params_fixed=params_fixed,
            mode=mode,
            pp_spec=pp_spec)

        if mode == 'full' or mode == 'a_params_rv':
            # Calculate a_0
            templates, missing = self.get_templates(state, spectra, params_0)
            a_0, _, _ = self.calculate_coeffs(state, spectra, templates, rv_0, pp_spec=pp_spec)
            x_0 = pack_params(a_0, params_0, rv_0)[0]
            bounds = pack_bounds(np.size(a_0) * [(-np.inf, np.inf)], params_bounds, rv_bounds)
        elif mode == 'params_rv':
            x_0 = pack_params(params_0, rv_0)[0]
            bounds = pack_bounds(params_bounds, rv_bounds)
        elif mode == 'params':
            x_0 = pack_params(params_0)[0]
            bounds = pack_bounds(params_bounds)
        elif mode == 'rv':
            x_0 = pack_params(rv_0)[0]
            bounds = pack_bounds(rv_bounds)
        else:
            raise NotImplementedError()

        bounds = self.get_bounds_array(bounds)

        with Timer(f"Calculating the fisher matrix for {x_0.size} parameter(s) with mode `{mode}` using method `{method}`.",
                   logger=logger,
                   level=logging.INFO):

            # TODO: count function evaluations to record in the trace
            if method == 'jacobian':
                # Return the template parameters and the RV from the parameter vector
                def get_params_rv(x):
                    if mode == 'params_rv':
                        params, rv = unpack_params(x)
                    elif mode == 'params':
                        params, rv = unpack_params(x), rv_0
                    elif mode == 'rv':
                        params, rv = params_0, unpack_params(x)
                    else:
                        raise NotImplementedError()
                    return { **params, **params_fixed }, rv

                # Priors in the order of the parameter vector
                priors = []
                if 'params' in mode:
                    priors += [ params_priors.get(p) if params_priors is not None else None for p in params_free ]
                if 'rv' in mode:
                    priors += [ rv_prior ]

                F, C = self.eval_F_jacobian(state, spectra, fluxes, x_0, get_params_rv, priors, step, pp_spec=pp_spec)
            else:
                F, C = self.eval_F_dispatch(x_0, log_L, step, method, bounds)

        return F, C

    def eval_F_jacobian(self, state, spectra, fluxes, x_0, get_params_rv, priors, step, pp_spec=None):
        """
        Evaluate the Fisher matrix from the first derivatives of the model.

        The Fisher matrix is J^T J, where J is the Jacobian of the model with the flux correction
        projected out, see `eval_J`, plus the same from the broadband flux ratios, plus the priors.

        As opposed to the numerical Hessian of log L, this only requires first derivatives, so it
        is not sensitive to the rounding errors of log L. It neglects the terms with the second
        derivatives of the model, hence it is always positive semi-definite.

        Parameters
        ----------
        state : TempFitState
            State of the fit
        spectra : dict of list of Spectrum
            Observed spectra for each arm and exposure
        fluxes : dict of dict of tuple
            Observed broadband flux and its error for each instrument and band
        x_0 : ndarray
            Parameter vector at the best fit
        get_params_rv : callable
            Function that returns the template parameters and the RV from the parameter vector
        priors : list of Distribution or callable
            Prior for each element of the parameter vector
        step : ndarray
            Step size for each element of the parameter vector
        pp_spec : dict of list of Spectrum
            Preprocessed spectra

        Returns
        -------
        ndarray
            Second derivatives of log L, i.e. the Fisher matrix with a negative sign, consistently
            with `eval_F_hessian`
        ndarray
            Inverse of the Fisher matrix (covariance matrix), None if the matrix is singular
        """

        step = np.broadcast_to(step, x_0.shape).astype(float)

        if pp_spec is None:
            pp_spec = self.preprocess_spectra(state, spectra)

        def get_pp_temp(x):
            params, rv = get_params_rv(x)
            templates, missing = self.get_templates(state, spectra, params)
            if missing:
                return None
            else:
                return self.preprocess_templates(state, pp_spec, templates, rv, params.get('ebv'))

        J, _ = self.eval_J(state, pp_spec, get_pp_temp, x_0, step)

        if np.any(np.isnan(J)):
            logger.warning('The model is not available around the best fit parameters, cannot calculate its derivatives.')
            F = np.full((x_0.size, x_0.size), np.nan)
            return F, F.copy()

        F = J.T @ J

        # Broadband flux ratios
        if self.synthmag_filters is not None and fluxes is not None:
            def flux_ratios(x):
                params, rv = get_params_rv(x)
                ratios = self.eval_synth_flux_ratios(fluxes, params=params, ebv=params.get('ebv'))
                return np.array([ synth_ratio / np.sqrt(var) for synth_ratio, _, var in ratios ])

            ratio_count = flux_ratios(x_0).size
            if ratio_count > 0:
                def flux_ratios_or_nan(x):
                    # Bands are left out when the model is not available
                    ratios = flux_ratios(x)
                    return ratios if ratios.size == ratio_count else np.full(ratio_count, np.nan)

                J = self._eval_derivatives(flux_ratios_or_nan, x_0, step)
                F += J.T @ J

        # Priors
        F -= np.diag([ self.eval_prior_dd(prior, x, h) for prior, x, h in zip(priors, x_0, step) ])

        try:
            C = np.linalg.inv(F)
        except LinAlgError:
            logger.warning("Fisher matrix is singular and cannot be inverted.")
            C = None

        return -F, C
    
    def calculate_F_full(self, state, spectra, fluxes,
                    rv_0, params_0,
                    rv_bounds=None, rv_prior=None, rv_fixed=None,
                    params_bounds=None, params_priors=None, params_fixed=None,
                    step=None,
                    pp_spec=None):
        """
        Evaluate the Fisher matrix that includes the RV, the template parameters, as well
        as the flux correction coefficients.
        """

        # This is specific to the flux correction model
        # Consider moving it elsewhere
        raise NotImplementedError()
        
        def matinv_safe(a):
            if isinstance(a, np.ndarray):
                return np.linalg.inv(a)
            else:
                return 1.0 / a
            
        def matmul_safe(*aa):
            m = None
            for a in aa:
                if m is None:
                    m = a
                elif not isinstance(m, np.ndarray) or not isinstance(a, np.ndarray):
                    m = m * a
                else:
                    m = np.matmul(m, a)
            return m
        
        def matshape_safe(a):
            if isinstance(a, np.ndarray):
                return a.shape[0]
            else:
                return 1
        
        # Evaluate the Fisher matrix using Eq. 28 from the paper

        # Collect fixed and free template parameters
        rv_fixed = rv_fixed if rv_fixed is not None else self.rv_fixed
        rv_prior = rv_prior if rv_prior is not None else self.rv_prior
        rv_bounds = rv_bounds if rv_bounds is not None else self.rv_bounds

        params_priors = params_priors if params_priors is not None else self.params_priors
        
        params_fixed = params_fixed if params_fixed is not None else self.params_fixed
        params_free = self.determine_free_params(params_fixed)
        
        params_bounds = params_bounds if params_bounds is not None else self.params_bounds
        params_bounds = self.determine_grid_bounds(self.params_bounds, params_free)
        
        # Get objective function
        log_L, pack_params, unpack_params, pack_bounds = self.get_objective_function(
            state,
            spectra, fluxes,
            rv_0, rv_fixed, rv_prior,
            params_0, params_priors, params_free, params_fixed=params_fixed,
            mode='full',
            pp_spec=pp_spec)
        
        # Calculate derivatives by the model params and RV only, compose Fisher
        # matrix according to Eq. 28
        
        templates, missing = self.get_templates(state, spectra, params_0)
        phi_0, chi_0, ndf_0 = self.eval_phi_chi(spectra, templates, rv_0)
        nu_0 = np.sqrt(self.eval_nu2(phi_0, chi_0))
        chi_0_inv = matinv_safe(chi_0)

        x_0 = pack_params(params_0, rv_0)[0]
        bounds = pack_bounds(params_bounds, rv_bounds)

        # Calculate Eq. 33

        # Evaluate the Hessian of nu
        def nu(params_rv):
            params, rv = unpack_params(params_rv)
            params = { **params, **params_fixed }
            templates, missing = self.get_templates(state, spectra, params)
            phi, chi, _ = self.eval_phi_chi(spectra, templates, rv)
            nu2 = self.eval_nu2(phi, chi)
            return np.sqrt(nu2)
        
        dd_nu = nd.Hessian(nu, step=step)
        dd_nu_0 = dd_nu(x_0)

        # Evaluate the Jacobian of phi
        def phi(params_rv):
            params, rv = unpack_params(params_rv)
            params = { **params, **params_fixed }
            templates, missing = self.get_templates(state, spectra, params)
            phi, _, _ = self.eval_phi_chi(spectra, templates, rv)
            return phi
        
        d_phi = nd.Jacobian(phi, step=step)
        d_phi_0 = d_phi(x_0)

        # Evaluate the Hessian of the priors
        # Here we assume independent priors so really just take the second derivatives
        if params_priors is not None:
            def pi(params_rv):
                params, rv = unpack_params(params_rv)
                
                pi_rv = np.exp(self.eval_prior(rv_prior, rv))

                pi_params = {}
                for i, p in enumerate(params_free):
                    if p in params_priors:
                        pi_params[p] = np.exp(self.eval_prior(params_priors[p], params[p]))
                    else:
                        pi_params[p] = 1.0

                return pack_params(pi_params, pi_rv)

            dd_pi = nd.Derivative(pi, order=2)
            dd_pi_0 = dd_pi(x_0)
        else:
            dd_pi_0 = np.zeros_like(d_phi_0)

        # Assemble the Fisher matrix
        
        # Number of coeff, number of params
        da = matshape_safe(chi_0)
        dp = dd_nu_0.shape[0]
        
        F = np.full((da + dp, da + dp), np.nan, dtype=chi_0.dtype)
        
        F[:da, :da] = chi_0
        F[:da, da:] = -d_phi_0
        F[da:, :da] = -d_phi_0.T
        F[da:, da:] = -nu_0 * dd_nu_0 + matmul_safe(d_phi_0.T, chi_0_inv, d_phi_0) + np.diag(dd_pi_0)

        return F, np.linalg.inv(F)

    #endregion

    def sample_params_prior(self, p, params_priors, params_fixed, bounds=None):
        # TODO: what if the prior is a callable and not a distribution?
        d = params_priors[p]
        v = d.sample()
        if bounds is not None and p in bounds:
            if bounds[p][0] is not None:
                v = max(v, bounds[p][0])
            if bounds[p][1] is not None:
                v = min(v, bounds[p][1])
        return v
    
    def init_state(self, spectra, /,
                    fluxes=None,
                    rv_0=None, rv_bounds=None, rv_prior=None, rv_step=None, rv_fixed=None, rv_scale=None, rv_bias=None,
                    params_0=None, params_bounds=None, params_priors=None, params_steps=None, params_fixed=None, params_scale=None, params_bias=None,
                    pp_spec=None):
        
        """
        Prepare the template fitting problem. This function initializes the
        template fitting problem and returns a state object that contains
        all the information needed to run the fitting.

        Parameters
        ----------
        spectra : dict or dict of list
            Dictionary of spectra for each arm and exposure
        fluxes : dict
            Dictionary of broadband fluxes for each instrument and filter
        rv_0 : float
            Initial guess for the RV
        rv_bounds : tuple
            Tuple of bounds for the RV
        rv_prior : callable
            Callable that returns the prior for the RV
        rv_step : float
            Step size for the RV
        rv_fixed : bool
            If True, the RV is fixed to the initial guess
        rv_scale : float
            Scale factor for the RV for optimization
        rv_bias : float
            Bias value for the RV for optimization
        params_0 : dict
            Dictionary of initial values for the template parameters
        params_bounds : dict
            Dictionary of tuples, parameters bounds
        params_priors : dict
            Dictionary of priors for the template parameters
        params_steps : dict
            Dictionary of step sizes for the template parameters
        params_fixed : dict
            Dictionary of fixed parameter values
        params_scale : dict
            Dictionary of scale factors for the template parameters
        params_bias : dict
            Dictionary of bias values for the template parameters
        pp_spec : dict of list
            Preprocessed spectra

        Returns
        -------
        state : ModelGridTempFitState
            State object that contains all the information needed to run the fitting
        """

        assert isinstance(spectra, dict)

        state = ModelGridTempFitState(
            spectra=spectra,
            fluxes=fluxes
        )

        state.rv_0 = rv_0 if rv_0 is not None else self.rv_0
        state.rv_fixed = rv_fixed if rv_fixed is not None else self.rv_fixed
        state.rv_bounds = rv_bounds if rv_bounds is not None else (self.rv_bounds if self.rv_bounds is not None else (-500, 500))
        state.rv_prior = rv_prior if rv_prior is not None else self.rv_prior
        state.rv_step = rv_step if rv_step is not None else self.rv_step
        
        rv_scale = rv_scale if rv_scale is not None else self.rv_scale
        rv_bias = rv_bias if rv_bias is not None else self.rv_bias

        if rv_scale is not None and rv_bias is not None:
            state.rv_scale = rv_scale
            state.rv_bias = rv_bias
        else:
            state.rv_scale = self.RV_SCALE_DEFAULT
            state.rv_bias = self.RV_BIAS_DEFAULT
        
        state.params_0 = params_0 if params_0 is not None else self.params_0
        state.params_fixed = params_fixed if params_fixed is not None else self.params_fixed
        state.params_bounds = params_bounds if params_bounds is not None else self.params_bounds
        state.params_priors = params_priors if params_priors is not None else self.params_priors
        state.params_steps = params_steps if params_steps is not None else self.params_steps
        
        params_scale = params_scale if params_scale is not None else self.params_scale
        params_bias = params_bias if params_bias is not None else self.params_bias

        state.params_scale = {}
        state.params_bias = {}
        for p, param in self.__enumerate_params():
            if params_scale is not None and p in params_scale:
                state.params_scale[p] = params_scale[p]
            else:
                state.params_scale[p] = self.PARAM_SCALE_DEFAULT[p] if p in self.PARAM_SCALE_DEFAULT else 1.0

            if params_bias is not None and p in params_bias:
                state.params_bias[p] = params_bias[p]
            else:
                state.params_bias[p] = self.PARAM_BIAS_DEFAULT[p] if p in self.PARAM_BIAS_DEFAULT else 0.0

        if state.params_0 is None:
            # TODO
            raise NotImplementedError()

        if state.params_fixed is None:
            state.params_fixed = {}

        # Determine the list of free parameters
        state.params_free = self.determine_free_params(state.params_fixed)

        # Update the parameter bounds based on the grid limits
        
        params_bounds = state.params_bounds if state.params_bounds is not None else {}
        
        # TODO: this doesn't account for any possible holes
        grid_bounds = self.determine_grid_bounds(state.params_bounds, state.params_free)
        
        # Add the rest of the bounds
        for p in state.params_free:
            if p in grid_bounds:
                if p not in params_bounds:
                    params_bounds[p] = grid_bounds[p] if p in grid_bounds else None
                else:
                    params_bounds[p] = (max(params_bounds[p][0], grid_bounds[p][0]),
                                        min(params_bounds[p][1], grid_bounds[p][1]))

        state.params_bounds = params_bounds

        # Set default values of the flags
        state.flags = TempFitFlag.OK
        state.rv_flags = TempFitFlag.OK
        state.params_flags = { p: TempFitFlag.OK for p in state.params_0 }

        # Calculate the pre-normalization constants. This is only here to make sure that the
        # matrix elements during calculations stay around unity
        # TODO: this has side effect, should add spec_norm and temp_norm to the state instead?
        if self.spec_norm is None or self.temp_norm is None:
            state.spec_norm, state.temp_norm, state.spec_norm_exp = self.get_normalization(
                state,
                spectra,
                rv_0=state.rv_0,
                params_0=state.params_0,
                params_fixed=state.params_fixed)
        elif self.amplitude_per_exp and self.spec_norm_exp is None:
            raise ValueError('When the normalization is specified, `spec_norm_exp` is also required to fit the amplitudes per exposure.')
        else:
            state.spec_norm = self.spec_norm
            state.temp_norm = self.temp_norm
            state.spec_norm_exp = self.spec_norm_exp

        # Preprocess the spectra
        state.pp_spec = self.preprocess_spectra(state, spectra)

        # Initialize flux correction or continuum models for each arm and exposure
        self.init_correction_models(state.pp_spec, rv_bounds=rv_bounds, force=True)
        self.init_extinction_curves(state.pp_spec, force=True)

        self._init_template_wlim(state, rv_bounds)

        # Get objective function, etc
        if not state.rv_fixed and len(state.params_free) > 0:
            mode = 'params_rv'
        elif state.rv_fixed:
            mode = 'params'
        elif len(state.params_fixed) == 0:
            mode = 'rv'
        else:
            raise NotImplementedError("Unsupported combination of RV and parameter settings.")
        
        state.log_L_fun, state.pack_params, state.unpack_params, state.pack_bounds = self.get_objective_function(
            state,
            spectra, fluxes,
            state.rv_0, state.rv_fixed, state.rv_prior,
            state.params_0, state.params_priors, state.params_free, params_fixed=state.params_fixed,
            mode=mode,
            pp_spec=state.pp_spec)

        self.__pack_everything(state)

        return state

    def __pack_everything(self, state):
        # Initial values
        if state.rv_fixed and state.params_0 is not None:
            state.x_0 = state.pack_params(state.params_0)[0]
        elif state.params_0 is not None and state.rv_0 is not None:
            state.x_0 = state.pack_params(state.params_0, state.rv_0)[0]
        else:
            state.x_0 = None

        if state.x_0 is not None:
            state.log_L_0 = state.log_L_fun(state.x_0)
        else:
            state.log_L_0 = None

        # Step size for MCMC
        if state.rv_fixed and state.params_steps is not None:
            state.steps = state.pack_params(state.params_steps)[0]
        elif state.params_steps is not None and state.rv_step is not None:
            state.steps = state.pack_params(state.params_steps, state.rv_step)[0]
        else:
            state.steps = None

        # Parameter scale and bias for optimization
        if state.rv_fixed:
            state.scale = state.pack_params(state.params_scale)[0]
            state.bias = state.pack_params(state.params_bias)[0]
        else:
            state.scale = state.pack_params(state.params_scale, state.rv_scale)[0]
            state.bias = state.pack_params(state.params_bias, state.rv_bias)[0]

        # Parameter bounds
        if state.rv_fixed:
            bounds = state.pack_bounds(state.params_bounds)
        else:
            bounds = state.pack_bounds(state.params_bounds, state.rv_bounds)
        
        state.bounds = self.get_bounds_array(bounds)

    @deprecated("Use `guess_ml` instead.")
    def guess_rv(self, spectra, templates=None, /,
                rv_bounds=None, rv_prior=None, rv_step=None,
                params_0=None, params_fixed=None,
                steps=None,
                method='lorentz',
                pp_spec=None):

        """
        Guess an initial RV to close best RV, either using the supplied set of templates or
        initial model parameters.

        Parameters
        ----------
        spectra : dict or dict of list
            Dictionary of spectra for each arm and exposure
        templates : dict or dict of list
            Dictionary of templates for each arm and exposure
        rv_bounds : tuple
            Tuple of bounds for the RV
        rv_prior : callable or Distribution
            Callable that returns the prior for the RV
        rv_step : float
            Step size for the RV
        params_0 : dict
            Dictionary of initial values for the template parameters
        params_fixed : dict
            Dictionary of fixed parameter values
        steps : int
            Number of steps to use for the RV guess
        method : str
            Method to use for the RV guess: 'lorentz' or 'max'
        pp_spec : dict of list
            Preprocessed spectra

        Returns
        -------
        float
            Guessed radial velocity
        float
            Log likelihood at the guessed radial velocity
        float
            Internal state guessed radial velocity
        float
            Internal state log likelihood at the guessed radial velocity
        """

        state = self.init_state(
                spectra,
                rv_bounds=rv_bounds, rv_prior=rv_prior,
                params_0=params_0,
                params_fixed=params_fixed,
                pp_spec=pp_spec)

        state.templates = templates

        state, rv, log_L = self.guess_ml(
            state,
            steps=steps,
            method=method)
        
        return rv, log_L, state.rv_guess, state.log_L_guess

    @deprecated("Use `run_ml` instead.")
    def fit_rv(self, spectra, /,
               fluxes=None,
               rv_0=None, rv_bounds=None, rv_prior=None, rv_fixed=None,
               params_0=None, params_bounds=None, params_priors=None, params_fixed=None,
               method="Nelder-Mead",
               calculate_error=True,
               calculate_cov=True):

        state = self.init_state(
                spectra,
                fluxes=fluxes,
                rv_0=rv_0, rv_fixed=rv_fixed,
                rv_bounds=rv_bounds, rv_prior=rv_prior,
                params_0=params_0, params_bounds=params_bounds,
                params_priors=params_priors, params_steps=None,
                params_fixed=params_fixed)

        state, _, _ = self.guess_ml(state, method='max', smooth=True)
        
        res, state = self.run_ml(state)

        if calculate_error:
            res, state = self.calculate_error_ml(state)

        if calculate_cov:
            res, state = self.calculate_cov_ml(state)

        res, state = self.finish_ml(state)

        return res

    def guess_ml(self, state, steps=None, method='lorentz', smooth=False):
        return self.guess_rv_ml(state, steps=steps, method=method, smooth=smooth)

    def guess_T_eff_ml(self, state, steps=None, method='max'):
        """
        Guess the initial T_eff.
        """

        method = method if method is not None else 'lorentz'

        if state.fluxes is None:
            raise Exception("Fluxes are required to guess T_eff.")

        # We should have the bounds defined, either by the user or by the grid limits.
        bounds = state.params_bounds['T_eff']

        # Calculate the number of steps for the RV grid
        steps = steps if steps is not None else 31

        logger.info(f"Guessing T_eff with method `{method}`. "
                    f"T_eff bounds are {bounds} K, number of steps is {steps}.")

        T_eff = np.linspace(bounds[0], bounds[1], steps)
        log_L = np.zeros_like(T_eff)

        # Calculate the likelihood for each T_eff
        for i in range(len(T_eff)):
            params = { **state.params_0, 'T_eff': T_eff[i] }

            log_L[i] = self.eval_synth_flux_log_L(
                state.fluxes,
                0.0,
                params['ebv'] if 'ebv' in params else None,
                params
            )

            # Add the contribution from the parameter priors, including ebv
            if 'T_eff' in state.params_priors:
                log_L[i] += self.eval_prior(state.params_priors['T_eff'], params['T_eff'])

        mask = np.isfinite(log_L)

        # In case the synth mags are missing, use mean as T_eff guess
        if mask.sum() == 0:
            logger.warning("Synthetic fluxes are unavailable; using the mean T_eff as the initial guess.")
            method = 'mean'
        elif np.all(log_L[mask] == 0.0):
            logger.warning("Synthetic fluxes are unavailable; using the mean T_eff as the initial guess.")
            method = 'mean'
        else:
            # Check if log L has a second peak which is almost as good as the best guess
            peak_gap = self.calculate_peak_gap(T_eff, log_L, self.T_eff_peak_distance)
            logger.info(f"Gap between the best guess T_eff and the second peak of log L is {peak_gap:0.3f}.")

            if peak_gap < self.T_eff_peak_gap:
                state.flags |= TempFitFlag.GUESSMULTIMODAL
                logger.warning("Log likelihood is multimodal when guessing T_eff.")

        T_eff_guess = None
        good = False
        
        if method == 'max':
            imax = np.argmax(log_L[mask])
            if imax == 0 or imax == mask.sum() - 1:
                logger.warning("Guess for T_eff is at the edge of the grid; using the mean value instead.")
                method = 'mean'
            else:
                T_eff_guess = T_eff[mask][imax]
                good = True
        
        if method == 'mean':
            T_eff_guess = np.mean(T_eff[mask])

        if T_eff_guess is None:
            raise NotImplementedError()

        logger.info(f"Guess for T_eff using the method `{method}` is {T_eff_guess:0.3f} K.")

        # TODO: add trace hook
        # if self.trace is not None:
        #     self.trace.on_guess_rv(rv, log_L, rv_guess, log_L_guess, log_L_curve, method, pp, pcov)

        state.params_guess = { 'T_eff': T_eff_guess }

        return state, T_eff, log_L, good

    def guess_rv_ml(self, state, steps=None, method='lorentz', smooth=False):
        """
        Guess an initial state to close best RV, either using the supplied set of templates or
        initial model parameters.
        """

        # TODO: Maybe extend this to do a grid search in model parameters

        # Make a copy of the state because we will override some parameters
        orig_state = state
        state = ModelGridTempFitState(orig=orig_state)

        if state.templates is None:
            # Look up the templates from the grid and pass those to the the parent class
            if state.params_fixed is not None:
                state.params_0.update(state.params_fixed)
            state.templates, missing = self.get_templates(state, state.spectra, state.params_0)
            if missing:
                raise Exception('Cannot find an initial matching template to start TempFit.')

            logger.info(f"Using template with parameters {state.params_0} to guess RV.")

        state, rv, log_L = super().guess_ml(state, steps=steps, method=method, smooth=smooth)
        
        orig_state.rv_guess = state.rv_guess
        orig_state.params_guess = state.params_guess
        orig_state.log_L_guess = state.log_L_guess
        orig_state.flags |= state.flags

        return orig_state, rv, log_L

    def run_ml(self, state, method="Nelder-Mead", keep_failed=True):
        """
        Given a set of spectra and template grid, find the best fit RV, as well as template
        parameters by maximizing the likelihood function. Spectra are assumed to be of the same
        object in different wavelength ranges, with multiple exposures.

        Parameters
        ----------
        state: TempFitState
            State initialized by `init_state`
        method : str
            Optimization method to use: 'Nelder-Mead', 'gradient' or 'global'
        keep_failed : bool
            If False and the optimizer fails, including when it reaches the maximum number of
            iterations, keep the new best fit only if its log L is better than at the starting
            point, otherwise keep the best fit of the previous run. In both cases, the flags of
            the previous run are kept. Use it only when refining an existing fit, starting from
            the previous best fit.

        Returns
        -------
        results : ModelGridTempFitResults
            Object containing the fitting results

        If no initial guess is provided, `rv_0` is determined automatically. If `rv_fixed` is
        `True`, the radial velocity is not fitted. If a template parameter is specified in
        `params_fixed`, no optimization is performed for that parameter.
        """
        
        # If rv_0 is not provided, guess it
        if state.rv_0 is None:
            state, rv, log_L = self.guess_ml(state, method='max', smooth=True)
            state.rv_0 = state.rv_guess
            state.params_0 = state.params_guess
            
            if state.rv_fixed:
                logger.warning("No value of RV is provided, yet not fitting RV. The guessed value will be used.")

        self.__pack_everything(state)

        if self.trace is not None:
            # When tracing, create a full list of included and excluded wavelengths, independent
            # of any masks defines by the spectra. This is for visualization purposes only.
            wave_include, wave_exclude = self.get_wave_include_exclude()
            self.trace.on_fit_rv_start(state.spectra, None,
                                       state.rv_0, state.rv_bounds, state.rv_prior, state.rv_step,
                                       state.params_0, state.params_bounds, state.params_priors, state.params_steps,
                                       state.log_L_0, state.log_L_fun,
                                       wave_include=wave_include, wave_exclude=wave_exclude)

        # Optimization is done in the scaled and biased space, so we need to transform
        # all parameters accordingly.

        x_0 = (state.x_0 - state.bias) / state.scale
        steps = state.steps / state.scale
        bounds = (state.bounds - state.bias[:, None]) / state.scale[:, None]
        
        # Cost function - here we don't have to distinguish between the two cases of `rv_fixed`
        # because `init_state` already returns the right function.
        def llh(x):
            # Transform the parameters back to the original space
            x = x * state.scale + state.bias
            return -state.log_L_fun(x)
        
        # Verify that the starting point is valid
        log_L_0 = llh(x_0)
        if np.isinf(log_L_0) or np.isnan(log_L_0):
            all_params = {**state.params_0, **state.params_fixed}
            raise Exception(f"Invalid starting point for template fitting. Are the parameters {all_params} outside the grid?")
        
        if self.trace is not None:
            # When tracing, record the log likelihood at each iteration of the
            # optimization to verify the convergence. The parameter must be named
            # `intermediate_result` so that scipy passes the current point and the
            # objective value it has already calculated, instead of just `x`, which
            # would require evaluating the likelihood again.
            def callback(intermediate_result):
                x = intermediate_result.x * state.scale + state.bias
                log_L = -intermediate_result.fun                        # llh returns -log L

                if state.rv_fixed:
                    params = state.unpack_params(x)
                    rv = state.rv_0
                else:
                    params, rv = state.unpack_params(x)

                self.trace.on_fit_rv_iter(rv, params, log_L, state.log_L_fun)
        else:
            callback = None

        # Call the optimizer

        params_string = ", ".join([f"{p}={state.params_0[p]}" for p in state.params_free])
        params_free_string = ", ".join(state.params_free)
        logger.info(f"Starting optimization from rv={state.rv_0}, params={params_string} using method {method}. "
                    f"Free parameters are {params_free_string}.")

        if method == 'Nelder-Mead':        
            x_fit, flags_fit = self.optimize_nelder_mead(x_0, steps, bounds,
                                                  llh,
                                                  self.max_iter,
                                                  callback=callback)
        elif method == 'gradient':
            x_fit, flags_fit = self.optimize_gradient(x_0, steps, bounds,
                                              llh,
                                              self.max_iter,
                                              self.ftol,
                                              callback=callback)
        elif method == 'global':
            x_fit, flags_fit = self.optimize_global(x_0, steps, bounds,
                                            llh,
                                            self.max_iter,
                                            callback=callback)
        else:
            raise NotImplementedError()
        
        # DEBUG: Calculate the Jacobian at the end of the optimization to check for convergence
        # jac = nd.Jacobian(llh)(x_fit)

        if not keep_failed and (flags_fit & (TempFitFlag.NOCONVERGE | TempFitFlag.MAXITER)) != 0:
            # The optimizer often fails very close to the optimum, so the result can still be better.
            # Note, that `llh` returns -log L.
            log_L_diff = log_L_0 - llh(x_fit)
            if not log_L_diff > 0:
                logger.warning(f"Optimization using method {method} failed, keeping the previous best fit.")
                return ModelGridTempFitResults.from_state(state), state

            logger.warning(f"Optimization using method {method} failed but log L is better by {log_L_diff:.4g}, keeping the new best fit.")
        else:
            # The flags must describe the current fit, not the previous ones
            state.flags &= ~(TempFitFlag.NOCONVERGE | TempFitFlag.MAXITER)
            state.flags |= flags_fit

        # Scale back the optimized parameters to the original space
        x_fit = x_fit * state.scale + state.bias
        
        # Unpack the optimized parameters
        if state.rv_fixed:
            state.params_fit = state.unpack_params(x_fit)
            state.rv_fit = state.rv_0
        else:
            state.params_fit, state.rv_fit = state.unpack_params(x_fit)
        state.params_fit = { **state.params_fit, **state.params_fixed }
        state.a_fit = None

        # Set the errors to NaN for now
        state.rv_err = np.nan
        state.params_err = {}
        for p in state.params_free:
            state.params_err[p] = np.nan
        for p in state.params_fixed:
            state.params_err[p] = np.nan
        state.a_err = None
        state.cov = None
        state.cov_params = None

        params_string = ", ".join([f"{p}={state.params_fit[p]}" for p in state.params_fit])
        logger.info(f"Optimization ended with rv={state.rv_fit}, params={params_string} using method {method}. "
                    f"Free parameters were {params_free_string}.")

        # Check if the fit is not at the edge of the bounds or priors and
        # that the results are not very unlikely by the priors
        # Set flags accordingly
        self.check_bounds_edge(state)
        self.check_prior_unlikely(state)

        # TODO: check if log_L decreased
        # TODO: flags for error and covariance

        return ModelGridTempFitResults.from_state(state), state

    def polish_rv_ml(self, state):
        """
        Optimize RV only. This method is for polishing the best fit RV after the main optimization.

        We would normally fall back to the superclass implementation but we need
        different packing functions, etc. here to run the optimization in 1d.
        """

        # If rv_fit is not provided, raise an error because we don't want to guess it here
        if state.rv_fit is None:
            raise Exception("Initial RV is not provided. Cannot guess RV in `polish_rv_ml`.")

        params = { **state.params_fit, **state.params_fixed }

        # Get the single parameter objective function for RV optimization
        log_L_fun, pack_params, unpack_params, pack_bounds = self.get_objective_function(
            state,
            state.spectra, state.fluxes,
            state.rv_fit, state.rv_fixed, state.rv_prior,
            params, state.params_priors, [], params_fixed=params,
            mode='rv',
        )

        # TODO: replace hook function, this is before polish
        # if self.trace is not None:
        #     # When tracing, create a full list of included and excluded wavelengths, independent
        #     # of any masks defines by the spectra. This is for visualization purposes only.
        #     wave_include, wave_exclude = self.get_wave_include_exclude()
        #     self.trace.on_fit_rv_start(state.spectra, None,
        #                                state.rv_0, state.rv_bounds, state.rv_prior, state.rv_step,
        #                                state.params_fit, state.params_bounds, state.params_priors, state.params_steps,
        #                                state.log_L_0, state.log_L_fun,
        #                                wave_include=wave_include, wave_exclude=wave_exclude)

        ####

        x_0 = pack_params(state.rv_fit)[0]
        bounds = pack_bounds(state.rv_bounds)

        # Cost function
        def llh(x):
            return -log_L_fun(x)
        
        # Verify that the starting point is valid
        log_L_0 = llh(x_0)
        if np.isinf(log_L_0) or np.isnan(log_L_0):
            all_params = {**state.params_0, **state.params_fixed}
            raise Exception(f"Invalid starting point for rv polishing. Are the parameters {all_params} outside the grid?")


        if self.trace is not None:
            # When tracing, record the log likelihood at each iteration of the
            # optimization to verify the convergence. See `run_ml` for why the
            # parameter is named `intermediate_result`.
            def callback(intermediate_result):
                x = intermediate_result.x
                log_L = -intermediate_result.fun                        # llh returns -log L
                rv = unpack_params(x)
                params = state.params_fit
                self.trace.on_fit_rv_iter(rv, params, log_L, state.log_L_fun)
        else:
            callback = None

        # Call the optimizer
        flags = 0

        # With a single parameter, Powell's method reduces to a bounded Brent line search.
        # With finite RV bounds, SciPy runs the line search with an absolute tolerance of
        # xtol, i.e. in km/s. The relative ftol stops the outer iteration; much below 1e-8
        # it would chase the numerical noise of log L (~1e4 in magnitude) and only add
        # function evaluations.
        with Timer(f'Starting polishing RV with Powell and {x_0.size} parameter(s).', logger=logger, level=logging.INFO):
            out = minimize(llh,
                           x0=x_0,
                           bounds=bounds,
                           method='Powell',
                           callback=callback,
                           options=dict(
                               maxiter=self.max_iter,
                               xtol=1e-3,
                               ftol=1e-8,
                            ))

        # with Timer(f'Starting polishing RV with bounded scalar optimization.', logger=logger, level=logging.INFO):
        #     out = minimize_scalar(
        #         llh,
        #         bounds=[ state.rv_fit - 3, state.rv_fit + 3 ],
        #         method='Bounded',
        #         options=dict(maxiter=self.max_iter)
        #     )
            
        if out.success or out.nit == self.max_iter:
            # Even if the number of max iterations reached, we should have a somewhat valid result
            logger.info(f"Optimizer message: {out.message}")
            logger.info(f"Optimizer number of iterations: {out.nit}, "
                        f"number of function evaluations: {out.nfev}")

            if self.max_iter == out.nit:
                logger.warning("Optimization reached the maximum number of iterations.")
                flags |= TempFitFlag.MAXITER
        else:
            logger.error(f"Optimization failed, optimizer message: {out.message}")
            logger.warning("Polishing RV failed, keeping the previous best fit.")
            flags |= TempFitFlag.NORVPOLISH

        x_fit = out.x if (flags & TempFitFlag.NORVPOLISH) == 0 else x_0
        state.flags &= ~TempFitFlag.NORVPOLISH
        state.flags |= flags
        
        # Unpack the optimized parameters, leave everything else the same
        state.rv_fit = unpack_params(x_fit)
        state.a_fit = None

        # Reset the errors to NaN for now
        state.rv_err = np.nan
        state.params_err = {}
        for p in state.params_free:
            state.params_err[p] = np.nan
        for p in state.params_fixed:
            state.params_err[p] = np.nan
        state.a_err = None
        state.cov = None
        state.cov_params = None

        # Check if the fit is not at the edge of the bounds or priors and
        # that the results are not very unlikely by the priors
        # Set flags accordingly
        self.check_bounds_edge(state)
        self.check_prior_unlikely(state)

        # TODO: check if log_L decreased
        # TODO: flags for error and covariance

        return ModelGridTempFitResults.from_state(state), state
        
    def finish_ml(self, state):
        # Calculate the flux correction or continuum fit coefficients at best fit values
        templates, missing = self.get_templates(state, state.spectra, state.params_fit)
        state.a_fit, _, _ = self.calculate_coeffs(state,
                                                  state.spectra, templates,
                                                  state.rv_fit,
                                                  ebv=state.params_fit['ebv'] if 'ebv' in state.params_fit else None,
                                                  pp_spec=state.pp_spec)
        state.a_err = np.full_like(state.a_fit, np.nan)

        # Calculate the absolute flux scale from the broadband fluxes
        state.flux_scale, state.flux_scale_err = self.calculate_flux_scale(
            state.fluxes,
            params=state.params_fit,
            ebv=state.params_fit['ebv'] if 'ebv' in state.params_fit else None)
        if state.flux_scale is None:
            state.flags |= TempFitFlag.NOFLUXSCALE

        def log_L_fun(rv):
            return self.calculate_log_L(state,
                                        state.spectra, templates, fluxes=state.fluxes,
                                        rv=rv, rv_prior=state.rv_prior, params=state.params_fit,
                                        params_priors=state.params_priors,
                                        pp_spec=state.pp_spec)

        # Check if log L around the best fit RV is multimodal
        multimodal = self.test_rv(state, log_L_fun=log_L_fun)

        if multimodal:
            state.flags |= TempFitFlag.RVFITMULTIMODAL
            logger.warning("Log likelihood around the best fit RV is multimodal.")

        # Calculate the standard parameters which are not fitted directly
        self.calculate_params_conv(state)

        if self.trace is not None:
            # If tracing, evaluate the template at the best fit parameters for each exposure
            ss, tt = self.append_corrections_and_templates(state,
                                                           state.spectra, templates,
                                                           state.rv_fit,
                                                           params_fit=state.params_fit,
                                                           a_fit=state.a_fit,
                                                           match='template',
                                                           apply_correction=False)

            self.trace.on_fit_rv_finish(ss, tt,
                                        state.rv_0, state.rv_fit, state.rv_err, state.rv_bounds, state.rv_prior, state.rv_step, state.rv_fixed,
                                        state.params_0, state.params_fit, state.params_err, state.params_bounds, state.params_priors, state.params_steps, state.params_free,
                                        state.cov, state.cov_params,
                                        state.log_L_0, log_L_fun(state.rv_fit), log_L_fun,
                                        flags=state.flags, rv_flags=state.rv_flags, params_flags=state.params_flags)

        return ModelGridTempFitResults.from_state(state), state

    def optimize_nelder_mead(self, x_0, steps, bounds,
                             llh,
                             max_iter,
                             callback=None):
        
        """
        Run the Nelder-Mead optimizer to fit the RV and template parameters.
        """

        flags = 0

        # Generate the initial simplex for the Nelder-Mead method. The size of
        # the simplex is determined from the bounds, not the step size. One of the
        # vertices is the initial guess, and the remaining vertices are offset along
        # each parameter axis.
        if bounds is not None:
            xx_0 = np.empty((x_0.size + 1, x_0.size))
            xx_0[-1] = x_0
            d_lo = x_0 - bounds[:, 0]
            d_hi = bounds[:, 1] - x_0
            xx_0[:x_0.size] = x_0 + np.eye(x_0.size) * np.where(d_hi >= d_lo, 0.3 * d_hi, -0.3 * d_lo)

            assert np.all(xx_0 >= bounds[:, 0])
            assert np.all(xx_0 <= bounds[:, 1])
        else:
            logger.warning('No bounds are specified, cannot generate initial simplex.')
            xx_0 = None
            flags |= TempFitFlag.BADINIT

        with Timer(f'Starting optimization with Nelder-Mead and {x_0.size} parameter(s).', logger=logger, level=logging.INFO):
            out = minimize(
                llh,
                x0 = x_0,
                bounds = bounds,
                method = 'Nelder-Mead',
                callback = callback,
                options = dict(
                    maxiter = max_iter,
                    initial_simplex = xx_0,
                    fatol = 0.5,                # \Delta log L
                    xatol = 1.0                 # sigma units
                )
            )

        # Calculate the volume of the initial and final simplex
        def vol(xx):
            if xx is not None:
                return np.abs(np.linalg.det(xx[:-1] - xx[-1]) / factorial(xx.shape[1]))
            else:
                return np.nan

        try:
            vol_0 = vol(xx_0)
            vol_f = vol(out.final_simplex[0])
        except Exception:
            vol_0 = np.nan
            vol_f = np.nan
    
        logger.info(f"Nelder-Mead initial simplex volume: {vol_0:0.6f}, final simplex volume: {vol_f:0.6f}")
        
        if out.success or out.nit == max_iter:
            # Even if the number of max iterations reached, we should have a somewhat valid result
            logger.info(f"Optimizer message: {out.message}")
            logger.info(f"Optimizer number of iterations: {out.nit}, "
                        f"number of function evaluations: {out.nfev}")

            if max_iter == out.nit:
                logger.warning("Optimization reached the maximum number of iterations.")
                flags |= TempFitFlag.MAXITER
        else:
            logger.error(f"Optimization failed, optimizer message: {out.message}")
            flags |= TempFitFlag.NOCONVERGE

        return out.x, flags

    def optimize_gradient(self, x_0, steps, bounds,
                          llh,
                          max_iter,
                          ftol=1e-14,
                          callback=None):

        flags = 0

        with Timer(f'Starting optimization with gradient L-BFGS-B and {x_0.size} parameter(s).', logger=logger, level=logging.INFO):
            out = minimize(
                llh,
                x0 = x_0,
                bounds = bounds,
                callback = callback,
                method = 'L-BFGS-B',
                options = dict(
                    maxiter = max_iter,
                    eps = 1e-4,         # in sigma units
                    gtol = 0.05,        # in sigma units
                    ftol = ftol         # in log L units
                )
            )

        logger.info(f"Optimizer final Jacobian: {out.jac}".replace('\n', ' '))
            
        if out.success or out.nit == max_iter:
            # Even if the number of max iterations reached, we should have a somewhat valid result
            logger.info(f"Optimizer message: {out.message}")
            logger.info(f"Optimizer number of iterations: {out.nit}, "
                        f"number of function evaluations: {out.nfev}")

            if max_iter == out.nit:
                logger.warning("Optimization reached the maximum number of iterations.")
                flags |= TempFitFlag.MAXITER
        else:
            logger.error(f"Optimization failed, optimizer message: {out.message}")
            flags |= TempFitFlag.NOCONVERGE

        return out.x, flags

    def optimize_global(self, x_0, steps, bounds,
                          llh,
                          max_iter,
                          callback=None):

        flags = 0

        with Timer(f'Starting optimization with gradient L-BFGS-B and {x_0.size} parameter(s).', logger=logger, level=logging.INFO):
            out = basinhopping(
                llh,
                x0=x_0,
                # callback=callback,
                minimizer_kwargs={
                    "method": "Powell",
                    "bounds": bounds,
                    "options": {
                        "maxiter": max_iter,
                        "ftol": 1e-2
                    }
                })
            
        if out.success or out.nit == max_iter:
            # Even if the number of max iterations reached, we should have a somewhat valid result
            logger.info(f"Optimizer message: {out.message}")
            logger.info(f"Optimizer number of iterations: {out.nit}, "
                        f"number of function evaluations: {out.nfev}")

            if max_iter == out.nit:
                logger.warning("Optimization reached the maximum number of iterations.")
                flags |= TempFitFlag.MAXITER
        else:
            logger.error(f"Optimization failed, optimizer message: {out.message}")
            flags |= TempFitFlag.NOCONVERGE

        return out.x, flags

    def calculate_error_ml(self, state):
        """
        Given the best fit parameters, calculate the errors of the RV and
        template parameters one by one, while all other parameters are kept fixed.

        These errors neglect the correlations between the parameters, so they are usually too
        small. They are a fallback for the case when `calculate_cov_ml` cannot calculate the
        covariance matrix. The flag BADERROR is updated based on the new errors.
        """

        method = self.correction_model.get_cov_method()
        
        if state.rv_fixed:
            state.rv_err = np.nan
        else:
            # Error of RV only!
            F, C = self.calculate_F(
                state,
                state.spectra, state.fluxes, 
                state.rv_fit, state.params_fit,
                rv_bounds=state.rv_bounds, rv_prior=state.rv_prior, rv_fixed=state.rv_fixed,
                params_fixed=state.params_fixed,
                step=0.1 * state.rv_scale if method == 'jacobian' else state.rv_step,
                mode='rv', method=method,
                pp_spec=state.pp_spec)
            
            # If the Hessian is singular or negative, we cannot determine the error
            if C is None or np.isnan(C.item()) or C.item() <= 0:
                state.rv_err = np.nan
                logger.warning("Could not calculate the error for the RV, possibly singular Hessian.")
            else:
                state.rv_err = np.sqrt(C.item())

        # Error of the parameters one by one
        state.params_err = {}
        for i, p in enumerate(state.params_free):

            # In case the parameter is on the edge of the parameter range (or the grid)
            # we skip the error calculation because the numerical Hessian of log L is not
            # finite there. This is not a problem for the Jacobian.
            if method == 'hessian' and (state.params_flags[p] & TempFitFlag.PARAMEDGE) != 0:
                state.params_err[p] = np.nan
                logger.warning(f"Skipping error calculation for parameter {p} at the edge of the bounds.")
                continue

            pp = { p: state.params_fit[p] }
            pf = { s: state.params_fit[s] for j, s in enumerate(state.params_free) if j != i }
            pf.update({ s: state.params_fixed[s] for j, s in enumerate(state.params_fixed) })

            F, C = self.calculate_F(
                state,
                state.spectra, state.fluxes,
                state.rv_fit, pp,
                rv_bounds=state.rv_bounds, rv_prior=state.rv_prior, rv_fixed=state.rv_fixed,
                params_bounds=state.params_bounds, params_priors=state.params_priors, params_fixed=pf,
                step=0.1 * state.params_scale[p] if method == 'jacobian' else 1e-3,
                mode='params', method=method,
                pp_spec=state.pp_spec)

            # If the Hessian is singular or negative, we cannot determine the error
            if C is None or np.isnan(C.item()) or C.item() <= 0:
                state.params_err[p] = np.nan
                logger.warning(f"Could not calculate the error for parameter {p}, possibly singular Hessian.")
            else:
                state.params_err[p] = np.sqrt(C.item())
                logger.info(f"Uncorrelated error for the parameter {p} around {state.params_fit[p]} is {state.params_err[p]}")
                
        # Fixed parameters have zero error
        for i, p in enumerate(state.params_fixed):
            state.params_err[p] =  0.0

        self._check_errors_missing(state, state.params_free + ([] if state.rv_fixed else [ 'v_los' ]))

        return ModelGridTempFitResults.from_state(state), state

    def _check_errors_missing(self, state, params):
        """
        Set the flag BADERROR if the error of any of the listed parameters is missing,
        otherwise clear it.
        """

        errors = [ state.rv_err if p == 'v_los' else state.params_err[p] for p in params ]
        if not np.all(np.isfinite(errors)):
            state.flags |= TempFitFlag.BADERROR
            logger.warning(f"Some of the errors of the parameters {params} could not be calculated.")
        else:
            state.flags &= ~TempFitFlag.BADERROR

    def get_params_for_diff(self, state, exclude_edge=False):
        """
        Collect the parameters for which the derivatives can be calculated,
        i.e. not fixed and, optionally, not at the edge of the parameter range.

        The derivatives should be centered around the union of params_0 and params_free

        Parameters
        ----------
        state : ModelGridTempFitState
            State of the fit
        exclude_edge : bool
            If True, treat the parameters at the edge of the bounds as fixed. This is necessary
            for the numerical Hessian of log L, which is not finite there, but it makes the errors
            of the other parameters too small.

        Returns:
        --------
        params_0 : dict
            Dictionary of initial values for the free parameters, except the excluded ones.
        params_fixed : dict
            Dictionary of fixed parameters and the excluded parameters.
        params_free : list
            List of non-rv parameters that are free, except the excluded ones.
        diff_params : list
            Same as `params_free` but with the RV, if it's free.
        """

        params_0 = {}
        params_free = []
        diff_params = []
        params_fixed = { p: state.params_fixed[p] for p in state.params_fixed }
        
        for i, p in enumerate(state.params_free):
            if exclude_edge and (state.params_flags[p] & TempFitFlag.PARAMEDGE) != 0:
                params_fixed[p] = state.params_fit[p]
                logger.info(f"Excluding parameter {p} from the covariance matrix because it's at the edge of the bounds.")
            else:
                params_0[p] = state.params_fit[p]
                params_free.append(p)
                diff_params.append(p)

        # Only include rv if it's not fixed and not excluded
        if state.rv_fixed:
            rv_fixed = True
            rv_0 = state.rv_0
            mode = 'params'
        elif exclude_edge and (state.rv_flags & TempFitFlag.PARAMEDGE) != 0:
            rv_fixed = True
            rv_0 = state.rv_fit
            mode = 'params'
        else:
            rv_fixed = False
            rv_0 = state.rv_fit
            mode = 'params_rv'
            diff_params.append('v_los')

        # TODO: rv only?

        if state.rv_step is None:
            rv_step = 0.01 * state.rv_fit
        else:
            rv_step = state.rv_step

        if state.params_steps is None:
            params_steps = {p: 0.01 * state.params_fit[p] for p in state.params_fit}
        else:
            params_steps = state.params_steps

        return rv_0, rv_fixed, rv_step, params_0, params_fixed, params_steps, params_free, diff_params, mode

    def calculate_jac_ml(self, state, normalize_continuum=False):
        """
        Calculate the Jacobian of the flux for each independent variable.

        To conform with the rest of the class, we return the jacobian as a dict of
        list of arrays that correspond to the independent arms and exposures.
        The relevant masks are also returned.
        """

        # TODO: It works for multiple exposures but it doesn't make too much sense

        (rv_0, rv_fixed, rv_step,
         params_0, params_fixed, params_steps, params_free,
         state.jac_params, mode) = self.get_params_for_diff(state)
        
        logger.info(f"Calculating the Jacobian of the flux for parameters {state.jac_params} with mode `{mode}`.")

        # Get the parameter pack and unpack functions
        log_L, pack_params, unpack_params, pack_bounds = self.get_objective_function(
            state,
            state.spectra, state.fluxes,
            rv_0, rv_fixed, state.rv_prior,
            params_0, state.params_priors, params_fixed=params_fixed, params_free=params_free,
            mode=mode)

        def eval_model(rv, params):
            ss, tt = self.append_corrections_and_templates(
                state,
                state.spectra,
                templates=None,
                rv_fit=rv,
                params_fit=params,
                a_fit=None,
                match='spectrum',
                apply_correction=True)

            return tt

        def try_eval_model(rv, params):
            # Catch the case when the model is not available (outside the grid)
            # TODO: try to handle this by limiting the list of parameters
            try:
                return eval_model(rv, params)
            except ValueError:
                return None

        if mode == 'params_rv':
            def get_model(params_rv):
                params, rv = unpack_params(params_rv)
                params.update(params_fixed)
                return try_eval_model(rv, params)

            x_0 = pack_params(state.params_fit, state.rv_fit)[0]
            steps = pack_params(
                { p: params_steps[p] for p in params_steps if p in state.jac_params},
                rv_step
            )
        elif mode == 'params':
            def get_model(params):
                params = unpack_params(params)
                params.update(params_fixed)
                return try_eval_model(rv_0, params)
        
            x_0 = pack_params(state.params_fit)[0]
            steps = pack_params(
                { p: params_steps[p] for p in params_steps if p in state.jac_params},
            )
        elif mode == 'rv':
            def get_model(rv):
                return try_eval_model(rv, params_fixed)

            x_0 = pack_params(state.rv_fit)[0]
            steps = pack_params(
                rv_step
            )
        else:
            raise ValueError(f"Unknown mode `{mode}` for Jacobian calculation.")

        # Evaluating the model at the center sets pp_spec and pp_temp
        state.jac = self._calculate_jac(
            state,
            eval_model(state.rv_fit, state.params_fit), get_model, x_0,
            normalize_continuum=normalize_continuum,
            method='central', order=2, step=steps[0])

        return ModelGridTempFitResults.from_state(state), state

    def calculate_cov_ml(self, state):
        """
        Given the best fit parameters, calculate the covariance matrix of the RV and
        template parameters using the Fisher matrix.

        The errors of the parameters included in the covariance matrix are updated from the
        diagonal, so they account for the correlations between the parameters. If the covariance
        matrix cannot be calculated, the flag BADCOV is set and the errors are left unchanged. In
        this case, call `calculate_error_ml` to get the uncorrelated errors.
        The flag BADERROR is set if any of the errors is missing.
        """
        
        method = self.correction_model.get_cov_method()

        # Calculate the correlated errors from the Fisher matrix
        # Parameters that are on the edge would make the Hessian singular or nan but
        # they are not a problem for the Jacobian

        (rv_0, rv_fixed, rv_step,
         params_0, params_fixed, params_steps, params_free,
         state.cov_params, mode) = self.get_params_for_diff(state, exclude_edge=(method == 'hessian'))
        
        logger.info(f"Calculating the covariance matrix for parameters {state.cov_params} with mode `{mode}`.")

        if method == 'jacobian':
            # The model is linear in the flux correction coefficients. The step size is a fraction of
            # the scale, i.e. the expected error, of each parameter.
            step = [ state.params_scale[p] for p in params_free ]
            if mode == 'params_rv':
                step.append(state.rv_scale)
            step = 0.1 * np.array(step)
        else:
            step = 1e-3

        state.F, state.cov = self.calculate_F(
            state,
            state.spectra, state.fluxes,
            rv_0=rv_0, rv_bounds=state.rv_bounds, rv_prior=state.rv_prior, rv_fixed=rv_fixed,
            params_0=params_0, params_fixed=params_fixed,
            params_bounds=state.params_bounds, params_priors=state.params_priors,
            step=step,
            mode=mode, method=method,
            pp_spec=state.pp_spec)

        # Check if the covariance matrix is positive definite
        if state.cov is None or np.any(np.isnan(state.cov)):
            state.cov = np.full_like(state.F, np.nan)
            state.flags |= TempFitFlag.BADCOV
            logger.warning(f"Could not calculate the covariance of the parameters {state.cov_params}, possibly singular Fisher matrix.")
        else:
            with np.errstate(all='raise'):
                try:
                    np.linalg.cholesky(state.cov)
                except LinAlgError as ex:
                    # Matrix is not positive definite
                    state.cov = np.full_like(state.F, np.nan)
                    state.flags |= TempFitFlag.BADCOV
                    logger.warning(f"Covariance matrix for parameters {state.cov_params} is not positive definite.")

        # Update the errors from the covariance matrix
        if not np.any(np.isnan(state.cov)):
            for p, err in zip(state.cov_params, np.sqrt(np.diag(state.cov))):
                if p == 'v_los':
                    state.rv_err = err
                else:
                    state.params_err[p] = err

            logger.info("Errors from the covariance matrix are " +
                        ", ".join([ f"{p}={err:.4g}" for p, err in zip(state.cov_params, np.sqrt(np.diag(state.cov))) ]))

        # Fixed parameters have zero error
        for p in state.params_fixed:
            state.params_err[p] = 0.0

        # Flag the results if any of the errors is missing
        self._check_errors_missing(state, state.cov_params)

        return ModelGridTempFitResults.from_state(state), state

    def calculate_params_conv(self, state):
        """
        Calculate the standard parameters which are not axes of the grid from the best fit parameters,
        see `ModelGrid.convert_params`. An example is C_M of the GK2025 grid, which depends on C, M_H
        and log_g.

        The errors are propagated from the covariance matrix. The derivatives are calculated over
        plus/minus one sigma, because the conversion is not necessarily smooth. The error is NaN if there
        is no covariance matrix, or a free parameter that the converted one depends on is missing from it.
        The covariance matrix itself is not extended because that would make it singular.

        The converted parameters get the flags of the parameters they replace.
        """

        # The axes are the same in the grids of all arms
        grid = self.template_grids[list(self.template_grids.keys())[0]]

        params_conv = grid.convert_params(state.params_fit)
        names = [ p for p in params_conv if p not in state.params_fit ]
        replaced = [ p for p in state.params_fit if p not in params_conv ]

        # Derivatives of the converted parameters, only the axes of the grid have an effect on them
        params_free = [ p for p in state.params_free if grid.has_axis(p) ]
        grid_bounds = self.determine_grid_bounds(None, params_free)
        cov_params = state.cov_params if state.cov is not None else []

        jac = { p: {} for p in names }
        for s in params_free:
            i = cov_params.index(s) if s in cov_params else None
            if i is not None and np.isfinite(state.cov[i, i]):
                step = np.sqrt(state.cov[i, i])
            else:
                step = state.params_scale[s]

            # The conversion is not defined outside the grid
            lo = max(state.params_fit[s] - step, grid_bounds[s][0])
            hi = min(state.params_fit[s] + step, grid_bounds[s][1])
            conv_lo = grid.convert_params({ **state.params_fit, s: lo })
            conv_hi = grid.convert_params({ **state.params_fit, s: hi })
            for p in names:
                jac[p][s] = (conv_hi[p] - conv_lo[p]) / (hi - lo)

        state.params_conv = {}
        state.params_conv_err = {}
        state.params_conv_flags = {}
        for p in names:
            # Find the elements of the covariance matrix by name because some of the parameters
            # can be missing from it, see `get_params_for_diff`
            deps = [ s for s in params_free if jac[p][s] != 0 ]
            if all(s in cov_params for s in deps):
                idx = [ cov_params.index(s) for s in deps ]
                J = np.array([ jac[p][s] for s in deps ])
                err = np.sqrt(J @ state.cov[np.ix_(idx, idx)] @ J) if len(deps) > 0 else 0.0
            else:
                err = np.nan
                logger.warning(f"Could not calculate the error of {p} because some of the parameters {deps} are not in the covariance matrix.")

            state.params_conv[p] = float(params_conv[p])
            state.params_conv_err[p] = float(err)
            state.params_conv_flags[p] = TempFitFlag.OK
            for s in replaced:
                state.params_conv_flags[p] |= state.params_flags.get(s, TempFitFlag.OK)

    def randomize_init_params(
        self,
        state,
        spectra, fluxes,
        rv_0=None, rv_bounds=None, rv_prior=None, rv_step=None, rv_fixed=None,
        params_0=None, params_bounds=None, params_priors=None, params_steps=None, params_fixed=None,
        cov=None, randomize=False, random_size=(),
        pp_spec=None
    ):
        
        """
        Randomize the initial parameters for MCMC.

        If no initial guess is provided, an initial state is generated automatically.

        Parameters
        ----------
        spectra : dict or dict of list
            Dictionary of spectra for each arm and exposure
        rv_0 : float
            Initial guess for the RV
        rv_bounds : tuple
            RV limits for the fitting algorithm.
        rv_prior : Distribution or callable
            Prior distribution for the RV
        rv_step : float
            Step size for MCMC or numerical differentiation
        rv_fixed : bool
            Whether the RV is fixed
        params_0 : dict
            Initial guess for the template parameters
        params_bounds : dict
            Bounds for the template parameters
        params_priors : dict
            Prior distributions for the template parameters
        params_steps : dict
            Step sizes for MCMC or numerical differentiation
        params_fixed : dict
            Fixed template parameters with values
        cov : array
            Covariance matrix of the parameters
        randomize : bool
            Randomize the initial parameters, if False this function is just a pass through unless
            some of the parameters are None because then an initial value is randomly generated.
        random_size : tuple
            Size of the random array to generate

        Returns
        -------
        rv : float
            Randomized RV
        params : dict
            Randomized template parameters
        cov : array
            Initial covariance for adaptive parameter sampling
        """
        
        params_fixed = params_fixed if params_fixed is not None else self.params_fixed
        params_bounds = params_bounds if params_bounds is not None else self.params_bounds
        params_priors = params_priors if params_priors is not None else self.params_priors
        params_steps = params_steps if params_steps is not None else self.params_steps

        rv_err = None if cov is None else cov[-1, -1]
        rv, rv_err = super().randomize_init_params(state,
                                                   spectra,
                                                   rv_0=rv_0, rv_bounds=rv_bounds,
                                                   rv_prior=rv_prior, rv_step=rv_step, rv_fixed=rv_fixed,
                                                   rv_err=rv_err,
                                                   randomize=randomize, random_size=random_size)

        # Override bounds with grid bounds
        params_free = self.determine_free_params(params_fixed)
        params_bounds = self.determine_grid_bounds(params_bounds, params_free)

        # We need pack_params to construct the covariance matrix
        log_L_fun, pack_params, unpack_params, pack_bounds = self.get_objective_function(
            state,
            spectra, fluxes,
            rv_0, rv_fixed, rv_prior,
            params_0, params_priors, params_free, params_fixed=params_fixed,
            mode='params_rv',
            pp_spec=pp_spec)

        # Generate an initial state for MCMC by sampling the priors randomly

        # Make sure the dict of params is populated        
        if params_0 is None and params_priors is not None:
            params_0 = { p: None for p in params_priors }

        params = {}
        for p in params_0:
            if params_0[p] is None or np.isnan(params_0[p]):
                if params_priors is not None and p in params_priors and params_priors[p] is not None:
                    params[p] = self.sample_params_prior(p, params_priors, params_bounds)
                else:
                    if self.params_0 is not None and p in self.params_0 and self.params_0[p] is not None:
                        params[p] = self.params_0[p]
                    else:
                        raise NotImplementedError()
            else:
                params[p] = params_0[p]

            # Randomize values (0.5% error) as starting point
            if randomize:
                if params_steps is not None and p in params_steps and params_steps[p] is not None:
                    params[p] = params[p] + params_steps[p] * (np.random.rand(*random_size) - 0.5)
                else:
                    params[p] = params[p] * (1.0 + 0.05 * (np.random.rand(*random_size) - 0.5))

            if params_bounds is not None and p in params_bounds and params_bounds[p][0] is not None:
                params[p] = np.maximum(params[p], params_bounds[p][0])
            if params_bounds is not None and p in params_bounds and params_bounds[p][1] is not None:
                params[p] = np.minimum(params[p], params_bounds[p][1])

        if cov is None or np.any(np.isnan(cov)):
            params_err = {}
            for p in params:
                if params_steps is not None and p in params_steps:
                    params_err[p] = params_steps[p] ** 2
                else:
                    params_err[p] = (0.05 * np.mean(params[p])) ** 2 + 1.0

            cov = pack_params(params_err, rv_err)[0]
            cov = np.diag(cov)

        return rv, params, cov

    def run_mcmc(self, spectra, *,
                 rv_0=None, rv_bounds=None, rv_prior=None, rv_step=None, rv_fixed=None,
                 params_0=None, params_bounds=None, params_priors=None, params_steps=None,
                 params_fixed=None, cov=None,
                 walkers=None, burnin=None, samples=None, thin=None, gamma=None):
        
        """
        Given a set of spectra and templates, sample from the posterior distribution of RV.

        If no initial guess is provided, an initial state is generated automatically.
        """

        assert isinstance(spectra, dict)

        walkers = walkers if walkers is not None else self.mcmc_walkers
        burnin = burnin if burnin is not None else self.mcmc_burnin
        samples = samples if samples is not None else self.mcmc_samples
        thin = thin if thin is not None else self.mcmc_thin
        gamma = gamma if gamma is not None else self.mcmc_gamma

        # Initialize flux correction or continuum models for each arm and exposure
        self.init_correction_models(spectra, rv_bounds=rv_bounds)
        self.init_extinction_curves(spectra)

        state = self.init_state(
                spectra,
                rv_0=rv_0, rv_bounds=rv_bounds, rv_prior=rv_prior, rv_step=rv_step, rv_fixed=rv_fixed,
                params_0=params_0, params_bounds=params_bounds,
                params_priors=params_priors, params_steps=params_steps,
                params_fixed=params_fixed)

        if state.bounds is not None and \
            np.any((np.transpose(state.x_0) < state.bounds[..., 0]) |
                   (state.bounds[..., 1] < np.transpose(state.x_0))):
            
            raise Exception("Initial state is outside bounds.")

        # Group atmospheric parameters and RV into separate Gibbs steps
        gibbs_blocks = [[ i for i in range(len(state.params_free))], [len(state.params_free)]]
        
        mcmc = MCMC(state.log_L_fun, step_size=state.steps,
                    gibbs_blocks=gibbs_blocks,
                    walkers=walkers, gamma=0.99)

        res_x, res_lp, accept_rate = mcmc.sample(state.x_0,
                                                 burnin, samples, gamma=gamma)
                           
        # Extract results into separate parameters + RV
        # Unpack_params expects that the leading dimension is: # of params + 1 (RV)
        # Result shape: (variables, samples, walkers)
        # Rotate dimensions so that variables are last
        params, rv = state.unpack_params(res_x.transpose(tuple(range(res_x.ndim)[1:]) + (0,)))
        
        # Append fixed params to dictionary with the same shape as RV
        for k in state.params_fixed:
            params[k] = np.full_like(rv, state.params_fixed[k])

        # TODO: assign flags, calculate moments, etc.
        
        return ModelGridTempFitResults(rv_mcmc=rv, rv_flags=state.rv_flags,
                                       params_mcmc=params, params_flags=state.params_flags,
                                       log_L_mcmc=res_lp,
                                       accept_rate=accept_rate,
                                       flags=state.flags)
    
    def append_corrections_and_templates(
            self,
            state,
            spectra,
            templates,
            rv_fit,
            params_fit=None,
            a_fit=None,
            match=None,
            append_correction=True,
            apply_correction=True):

        if templates is None:
            templates, missing = self.get_templates(state, spectra, params_fit)

            if missing:
                raise ValueError(f"Missing templates for parameters: {params_fit}")

        if a_fit is None:
            pp_spec = self.preprocess_spectra(state, spectra)
            a_fit, _, _ = self.calculate_coeffs(state,
                                                spectra, templates,
                                                rv_fit,
                                                ebv=params_fit['ebv'] if 'ebv' in params_fit else None,
                                                pp_spec=pp_spec)

        return super().append_corrections_and_templates(
            state,
            spectra,
            templates,
            rv_fit,
            ebv_fit=params_fit['ebv'] if params_fit is not None and 'ebv' in params_fit else None,
            a_fit=a_fit,
            match=match,
            append_correction=append_correction,
            apply_correction=apply_correction)