import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..modelgridconfig import ModelGridConfig
from .gk2025spectrum import GK2025Spectrum

class GK2025(ModelGridConfig):

    # The axis C of the grid is not [C/M] but the offset from the typical [C/M] of stars with the
    # same metallicity and surface gravity, which decreases along the giant branch. This way the grid
    # has no models with non-physical carbon abundances.
    #
    # The typical [C/M], as a function of M_H (rows) and log_g (columns). This is a copy of `carbon_map`
    # from the header of the original grid files.
    C_MAP_LOG_G = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])
    C_MAP = {
        -5.0: [ -0.6, -0.6, -0.6, -0.2,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -4.8: [ -0.6, -0.6, -0.6, -0.2,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -4.6: [ -0.6, -0.6, -0.6, -0.2,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -4.4: [ -0.7, -0.7, -0.7, -0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -4.2: [ -0.7, -0.7, -0.7, -0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -4.0: [ -0.7, -0.7, -0.7, -0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -3.8: [ -0.7, -0.7, -0.7, -0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -3.6: [ -0.7, -0.7, -0.7, -0.3,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -3.4: [ -0.8, -0.8, -0.8, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -3.2: [ -0.7, -0.7, -0.7, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -3.0: [ -0.7, -0.7, -0.7, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.9: [ -0.7, -0.7, -0.7, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.8: [ -0.7, -0.7, -0.7, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.7: [ -0.7, -0.7, -0.7, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.6: [ -0.7, -0.7, -0.7, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.5: [ -0.7, -0.7, -0.7, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.4: [ -0.7, -0.7, -0.7, -0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.3: [ -0.6, -0.6, -0.6, -0.4,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.2: [ -0.6, -0.6, -0.6, -0.4, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.1: [ -0.6, -0.6, -0.6, -0.4, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -2.0: [ -0.6, -0.6, -0.6, -0.4, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.9: [ -0.5, -0.5, -0.5, -0.4, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.8: [ -0.5, -0.5, -0.5, -0.4, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.7: [ -0.5, -0.5, -0.5, -0.4, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.6: [ -0.4, -0.4, -0.4, -0.3, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.5: [ -0.4, -0.4, -0.4, -0.3, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.4: [ -0.4, -0.4, -0.4, -0.3, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.3: [ -0.3, -0.3, -0.3, -0.3, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.2: [ -0.3, -0.3, -0.3, -0.2, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.1: [ -0.3, -0.3, -0.3, -0.2, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -1.0: [ -0.2, -0.2, -0.2, -0.2, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.9: [ -0.2, -0.2, -0.2, -0.2, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.8: [ -0.1, -0.1, -0.1, -0.1, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.7: [ -0.1, -0.1, -0.1, -0.1,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.6: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.5: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.4: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.3: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.2: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
        -0.1: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
         0.0: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
         0.1: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
         0.2: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
         0.3: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
         0.4: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
         0.5: [  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0 ],
    }

    def __init__(self, orig=None, normalized=False, pca=False):
        super().__init__(orig=orig, normalized=normalized, pca=pca)

        if isinstance(orig, GK2025):
            pass
        else:
            pass

    def add_args(self, parser, config):
        super().add_args(parser, config)

    def init_from_args(self, config, args):
        super().init_from_args(config, args)

    def init_axes(self, grid):
        grid.init_axis('M_H', np.array([
            -5.0,
            -4.8, -4.6, -4.4, -4.2, -4.0,
            -3.8, -3.6, -3.4, -3.2, -3.0,
            -2.9, -2.8, -2.7, -2.6, -2.5, -2.4, -2.3, -2.2, -2.1, -2.0,
            -1.9, -1.8, -1.7, -1.6, -1.5, -1.4, -1.3, -1.2, -1.1, -1.0,
            -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1,  0.0,
             0.1,  0.2,  0.3,  0.4,  0.5]))
        grid.init_axis('T_eff', np.array([
            3500, 3600, 3700, 3800, 3900,
            4000, 4100, 4200, 4300, 4400, 4500, 4600, 4700, 4800, 4900,
            5000, 5100, 5200, 5300, 5400, 5500, 5600, 5800,
            6000, 6200, 6400, 6600, 6800,
            7000, 7200, 7400, 7600, 7800,
            8000]))
        grid.init_axis('log_g', np.array([
            0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]))
        grid.init_axis('a_M', np.array([
            -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1,  0.0,
             0.1,  0.2,  0.3,  0.4,  0.5,  0.6,  0.7,  0.8,  0.9,
             1.0,  1.1,  1.2]))
        grid.init_axis('C', np.array([
            -0.4, -0.2, 0.0, 0.2, 0.4]))

        grid.build_axis_indexes()

    def init_values(self, grid):
        super().init_values(grid)
      
    def allocate_values(self, grid, wave, wave_edges=None):
        super().allocate_values(grid, wave, wave_edges=wave_edges)

    def get_chunk_shape(self, grid, name, shape, s=None):
        return super().get_chunk_shape(grid, name, shape, s)

    def get_compression(self, grid, name, shape, s=None):
        return super().get_compression(grid, name, shape, s)

    def create_spectrum(self):
        spec = GK2025Spectrum()
        return spec

    def convert_params(self, params):
        """
        Replace C, the carbon parameter of the grid, with C_M. Linear interpolation is used between
        the grid points. An exception is raised if M_H or log_g is outside the grid.
        """

        params = super().convert_params(params)

        if 'C' in params:
            c_map = RegularGridInterpolator(
                (np.array(list(self.C_MAP.keys())), self.C_MAP_LOG_G),
                np.array(list(self.C_MAP.values())))
            params['C_M'] = params.pop('C') + c_map((params['M_H'], params['log_g']))

        return params

