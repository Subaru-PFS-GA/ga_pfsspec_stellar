import numpy as np

from pfs.ga.pfsspec.core.io import SpectrumReader

class BoszSpectrumReaderBase(SpectrumReader):
    """
    Common functions to read the spectra of the different versions of the BOSZ grid.
    The file names, the URLs and the file formats are specific to the versions.
    """

    def __init__(self, path=None, wave_lim=None, resolution=None, orig=None):
        super(BoszSpectrumReaderBase, self).__init__(wave_lim=wave_lim, orig=orig)

        if not isinstance(orig, BoszSpectrumReaderBase):
            self.path = path
            self.resolution = resolution
        else:
            self.path = path or orig.path
            self.resolution = resolution or orig.resolution

    def add_args(self, parser):
        super(BoszSpectrumReaderBase, self).add_args(parser)

        parser.add_argument("--resolution", type=int, default=None, help="Resolution.\n")

    def init_from_args(self, args):
        super(BoszSpectrumReaderBase, self).init_from_args(args)

        self.resolution = self.get_arg('resolution', self.resolution, args)

    def read(self, file=None):
        spec = self.read_spectrum(file if file is not None else self.path)

        # The wavelength grid is logarithmic in all versions
        log_wave = np.log(spec.wave)
        wave_edges = np.empty((2, spec.wave.shape[0]), dtype=spec.wave.dtype)        
        wave_edges[0, 1:] = wave_edges[1, :-1] = np.exp((log_wave[1:] + log_wave[:-1]) / 2)
        wave_edges[0, 0] = np.exp(log_wave[0] - (log_wave[1] - log_wave[0]) / 2)
        wave_edges[1, -1] = np.exp(log_wave[-1] + (log_wave[-1] - log_wave[-2]) / 2)
        spec.wave_edges = wave_edges

        spec.resolution = self.resolution
        spec.is_wave_regular = True
        spec.is_wave_lin = False
        spec.is_wave_log = True

        return spec

    def read_spectrum(self, file):
        # Read the wavelength, flux and continuum from a file
        raise NotImplementedError()

    def get_wave_filter(self, wave):
        # Select the pixels within the wavelength limits
        if self.wave_lim is not None:
            return (self.wave_lim[0] <= wave) & (wave <= self.wave_lim[1])
        else:
            return slice(None)

    def get_filename(self, **kwargs):
        raise NotImplementedError()

    def get_url(self, **kwargs):
        raise NotImplementedError()

    @staticmethod
    def parse_filename(filename):
        raise NotImplementedError()
