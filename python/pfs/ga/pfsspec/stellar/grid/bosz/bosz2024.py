import numpy as np

from .boszbase import BoszBase

class Bosz2024(BoszBase):
    """
    Updated version of the BOSZ grid, Meszaros et al. (2024), extended to low temperatures.
    """

    def __init__(self, orig=None, normalized=False, pca=False):
        super().__init__(orig=orig, normalized=normalized, pca=pca)

        if isinstance(orig, Bosz2024):
            pass
        else:
            pass

    def get_T_eff_values(self):
        return np.hstack((np.arange(2800.0, 4000.0, 100.0),
                          np.arange(4000.0, 12250.0, 250.0),
                          np.arange(12500.0, 16500.0, 500.0)))

    def get_log_g_values(self):
        return np.arange(-0.5, 6.0, 0.5)
