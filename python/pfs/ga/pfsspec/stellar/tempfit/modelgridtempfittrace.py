import os
import numpy as np

from pfs.ga.pfsspec.core import Trace
from pfs.ga.pfsspec.core.plotting import styles
from pfs.ga.pfsspec.core.util.args import *
from pfs.ga.pfsspec.core.plotting import DiagramPage, DiagramAxis, CornerPlot
from pfs.ga.pfsspec.core.sampling import Distribution
from .tempfittrace import TempFitTrace
from .tempfitflag import TempFitFlag

class ModelGridTempFitTrace(TempFitTrace):
    def __init__(self,
                 id=None,
                 figdir='.', logdir='.',
                 plot_inline=False,
                 plot_level=Trace.PLOT_LEVEL_NONE,
                 log_level=Trace.LOG_LEVEL_NONE):

        self.plot_params_fit = None
        self.plot_params_priors = False
        self.plot_params_cov = False
        self.plot_params_convergence = False
        self.plot_log_L_map = False

        # Ranges of the parameters on the corner plot, either a fixed range as a tuple, the half width of
        # a window around the best fit value, or None for the entire range allowed in the fit. Parameters
        # not in the dictionary are plotted within 10 sigma of the best fit value.
        self.param_ranges = {}

        super().__init__(id=id, figdir=figdir, logdir=logdir, plot_inline=plot_inline, plot_level=plot_level, log_level=log_level)
    
    def reset(self):
        super().reset()

        self.params_iter = None

    def add_args(self, config, parser):
        super().add_args(config, parser)

    def init_from_args(self, script, config, args):
        super().init_from_args(script, config, args)

        self.plot_params_fit = get_arg('plot_params_fit', self.plot_params_fit, args)
        self.plot_params_priors = get_arg('plot_params_priors', self.plot_params_priors, args)
        self.plot_params_cov = get_arg('plot_params_cov', self.plot_params_cov, args)
        self.plot_params_convergence = get_arg('plot_params_convergence', self.plot_params_convergence, args)
        self.plot_log_L_map = get_arg('plot_log_L_map', self.plot_log_L_map, args)

    def on_fit_rv_start(self, spectra, templates, 
                        rv_0, rv_bounds, rv_prior, rv_step,
                        params_0, params_bounds, params_priors, params_steps,
                        log_L_0, log_L_fun,
                        wave_include=None, wave_exclude=None):
        
        super().on_fit_rv_start(spectra, templates,
                                rv_0, rv_bounds, rv_prior, rv_step,
                                log_L_0, log_L_fun,
                                wave_include=wave_include, wave_exclude=wave_exclude)
        
        self.params_iter = { p: [ params_0[p] ] for p in params_0 }

        # Plot priors etc.

    def on_fit_rv_iter(self, rv, params, log_L, log_L_fun):
        super().on_fit_rv_iter(rv, log_L, log_L_fun)

        for p in params:
            if p in self.params_iter:
                self.params_iter[p].append(params[p])

    def on_fit_rv_finish(self, spectra, templates,
                         rv_0, rv_fit, rv_err, rv_bounds, rv_prior, rv_step, rv_fixed,
                         params_0, params_fit, params_err, params_bounds, params_priors, params_steps, params_free,
                         cov, cov_params,
                         log_L_0, log_L_fit, log_L_fun,
                         flags=None, rv_flags=None, params_flags=None):
        
        for p in params_fit:
            if p in self.params_iter:
                self.params_iter[p].append(params_fit[p])

        super().on_fit_rv_finish(spectra, templates,
                            rv_0, rv_fit, rv_err, rv_bounds, rv_prior, rv_step, rv_fixed,
                            log_L_0, log_L_fit, log_L_fun)
        
        if self.plot_params_fit is None and self.plot_level >= Trace.PLOT_LEVEL_INFO \
            or self.plot_params_fit:
            
            # Corner plot of parameters
            self._plot_fit_results(rv_0, rv_fit, rv_err, rv_bounds, rv_prior, rv_step, rv_fixed,
                                      params_0, params_fit, params_err, params_bounds, params_priors, params_steps, params_free,
                                      cov, cov_params,
                                      flags=flags, rv_flags=rv_flags, params_flags=params_flags)

        # Plot the convergence of template params, if available
        if (self.plot_params_convergence is None and self.plot_level >= Trace.PLOT_LEVEL_TRACE \
            or self.plot_params_convergence) and self.params_iter is not None:
            
            params = { p: np.array(v) for p, v in self.params_iter.items() }
            log_L = np.array(self.log_L_iter)

            self._plot_params_convergence('pfsGA-tempfit-params-converge-{id}',
                                      params=params, log_L=log_L,
                                      title='Parameter convergence - {id}')

        self.flush_figures()
            
    def on_map_log_L(self, spectra, templates, params, log_L):

        if self.plot_log_L_map:
            # Cannot plot a map for less than 1 or more than 2 parameters
            if len(params) == 2:
                pnames = '_'.join(list(params.keys()))
                self._plot_log_L_map(f'pfsGA-tempfit-logL-map-{pnames}-{{id}}',
                                    params=params,
                                    log_L=log_L)
        
        self.flush_figures()
        
    def _get_param_limits(self, bounds, prior):
        """
        Return the range of a parameter allowed by the bounds and the prior, None where there is no limit.
        """

        limits = [ bounds ] if bounds is not None else []
        if isinstance(prior, Distribution):
            limits.append((prior.min, prior.max))

        lower = [ l[0] for l in limits if l[0] is not None ]
        upper = [ l[1] for l in limits if l[1] is not None ]

        return (max(lower) if len(lower) > 0 else None, min(upper) if len(upper) > 0 else None)

    def _get_param_range(self, name, fit, err, limits):
        """
        Return the range of a parameter on the corner plot, see `param_ranges`.
        """

        if name in self.param_ranges:
            r = self.param_ranges[name]
            if r is None and None not in limits:
                return list(limits)
            elif isinstance(r, tuple):
                return list(r)
            elif r is not None:
                return [fit - r, fit + r]

        if not (np.isnan(fit) or np.isnan(err)):
            return [fit - 10 * err, fit + 10 * err]
        else:
            return None

    def _plot_fit_results(self,
                          rv_0, rv_fit, rv_err, rv_bounds, rv_prior, rv_step, rv_fixed,
                          params_0, params_fit, params_err, params_bounds, params_priors, params_steps, params_free,
                          cov, cov_params,
                          flags=None, rv_flags=None, params_flags=None):

        # TODO: move it to a function and remove duplicate lines
        # Plot corner plot of parameters
        nparam = len(params_fit)
        if not rv_fixed:
            nparam += 1
        f = self.get_diagram_page('pfsGA-tempfit-params-{id}',
                                  title='TempFit parameters - {id}',
                                  subtitle=self._format_flags(TempFitFlag.get_names(flags)) if flags is not None else None,
                                  npages=1, nrows=nparam, ncols=nparam,
                                  page_options=dict(
                                      page_size=(8.0, 8.0),
                                      margins=(0.7, 0.5, 0.5, 0.5),
                                      gutters=(0.15, 0.15)   
                                  ))

        # Collect the axes from the free parameters and RV
        axes = []
        priors = []
        limits = []
        lines = []

        def add_param(p, fit, err, bounds, prior, flags):
            limits.append(self._get_param_limits(bounds, prior))
            r = self._get_param_range(p, fit, err, limits[-1])
            axes.append(DiagramAxis(r, label=self._get_param_axis_label(p)))
            priors.append((prior, r, None, None))
            lines.append([ (self._format_param(p, fit, err), self._get_param_color(flags)) ])

        for p in params_free:
            add_param(p, params_fit[p], params_err[p],
                      params_bounds.get(p) if params_bounds is not None else None,
                      params_priors.get(p) if params_priors is not None else None,
                      params_flags.get(p) if params_flags is not None else None)

        if not rv_fixed:
            add_param('v_los', rv_fit, rv_err, rv_bounds, rv_prior, rv_flags)

        cc = CornerPlot(f, axes)

        # Plot the covariance contours. Skip params missing from the covariance matrix
        mu = []
        idx = []
        for p in cov_params:
            if p == 'v_los':
                mu.append(rv_fit)
                idx.append(len(params_free))
            else:
                mu.append(params_fit[p])
                idx.append(params_free.index(p))
        mu = np.array(mu)
        if cov is not None and not np.any(np.isnan(cov)):
            cc.plot_covariance(mu, cov, idx, sigma=[1, 2, 3], linewidth=0.6, color='red')
        
        # Plot the best fit values with error bars
        all_params = [ (params_fit[p], params_err[p]) for p in params_free ]
        if not rv_fixed:
            all_params.append((rv_fit, rv_err))
        cc.errorbar(*all_params, sigma=[1, 2, 3])

        # Plot the priors            
        cc.plot_priors(*priors, normalize=True, auto_limits=True)

        # Shade the values which are not allowed in the fit
        cc.shade_limits(*limits)

        # Print the final best fit parameters and their errors
        cc.print_parameters(lines)

    def _plot_params_convergence(self, key, /, params=None, log_L=None, title=None):
        
        f = self.get_diagram_page(key, npages=1, nrows=len(params) + 1, ncols=1,
                                  title=title)

        ax = f.add_axes((0, 0, 0))
        ax.plot(log_L, '-k')
        ax.set_xlabel('iteration')
        ax.set_ylabel('log-posterior')
        
        for i, p in enumerate(params):
            ax = f.add_axes((0, i + 1, 0))
            ax.plot(params[p], '-k')
            ax.set_xlabel('iteration')
            ax.set_ylabel(self._get_param_axis_label(p))

    def _plot_log_L_map(self, key, /, params=None, log_L=None, title=None):

        f = self.get_diagram_page(key, npages=1, nrows=1, ncols=1,
                                  title=title,
                                  page_options=dict(
                                      page_size=(4, 4),
                                      diagram_size=(3, 3),
                                      margins=(0.7, 0.3, 0.5, 0.5)
                                  ))

        labels = list(params.keys())
        axes = list(params.values())

        ax = f.add_axes((0, 0, 0))

        ax.imshow(log_L, aspect='auto', origin='lower',
                  extent=[axes[0][0], axes[0][-1], axes[1][0], axes[1][-1]],)
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])