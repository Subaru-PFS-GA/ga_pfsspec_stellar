import numpy as np

from .boszbase import BoszBase

class Bosz2017(BoszBase):
    """
    Original version of the BOSZ grid, Bohlin et al. (2017).
    """

    def __init__(self, orig=None, normalized=False, pca=False):
        super().__init__(orig=orig, normalized=normalized, pca=pca)

        if isinstance(orig, Bosz2017):
            pass
        else:
            pass

    def get_T_eff_values(self):
        return np.hstack((np.arange(3500.0, 12250.0, 250.0),
                          np.arange(12500.0, 20000.0, 500.0),
                          np.arange(20000.0, 36000.0, 1000.0)))

    def get_log_g_values(self):
        return np.arange(0, 5.5, 0.5)
