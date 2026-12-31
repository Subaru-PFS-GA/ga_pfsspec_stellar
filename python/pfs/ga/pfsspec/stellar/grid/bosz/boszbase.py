import numpy as np

from ..modelgridconfig import ModelGridConfig
from .boszspectrum import BoszSpectrum

class BoszBase(ModelGridConfig):
    """
    Common configuration of the different versions of the BOSZ grid. The versions differ in
    the T_eff and log_g axes only.
    """

    def __init__(self, orig=None, normalized=False, pca=False):
        super().__init__(orig=orig, normalized=normalized, pca=pca)

        if isinstance(orig, BoszBase):
            pass
        else:
            pass

    def add_args(self, parser, config):
        super().add_args(parser, config)

    def init_from_args(self, config, args):
        super().init_from_args(config, args)

    def get_T_eff_values(self):
        raise NotImplementedError()

    def get_log_g_values(self):
        raise NotImplementedError()

    def init_axes(self, grid):
        grid.init_axis('M_H', np.arange(-2.5, 1.0, 0.25))
        grid.init_axis('T_eff', self.get_T_eff_values())
        grid.init_axis('log_g', self.get_log_g_values())
        grid.init_axis('C_M', np.arange(-0.75, 0.75, 0.25))
        grid.init_axis('a_M', np.arange(-0.25, 0.75, 0.25))

        grid.build_axis_indexes()

    def init_values(self, grid):
        super().init_values(grid)
      
    def allocate_values(self, grid, wave, wave_edges=None):
        super().allocate_values(grid, wave, wave_edges=wave_edges)

    def create_spectrum(self):
        spec = BoszSpectrum()
        return spec
