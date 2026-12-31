from pfs.ga.pfsspec.core.grid import ArrayGrid
from pfs.ga.pfsspec.stellar.grid import ModelGrid
from pfs.ga.pfsspec.stellar.grid.io import ModelGridDownloader
from pfs.ga.pfsspec.stellar.grid.bosz import Bosz2024
from .bosz2024spectrumreader import Bosz2024SpectrumReader

class Bosz2024GridDownloader(ModelGridDownloader):

    # NOTE: the archive limits the number of requests, use `--threads 1` and `--delay`

    def __init__(self, grid=None, orig=None):
        super(Bosz2024GridDownloader, self).__init__(grid=grid, orig=orig)

        if isinstance(orig, Bosz2024GridDownloader):
            pass
        else:
            pass

    def create_grid(self):
        return ModelGrid(Bosz2024(), ArrayGrid)

    def create_reader(self, input_path, output_path):
        return Bosz2024SpectrumReader(input_path)

    def download_grid(self, resume=False):
        # The wavelengths are not included in the files of the spectra
        url = self.reader.get_wave_url()
        if self.download_file(url, self.reader.get_wave_filename()) == 'missing':
            raise Exception(f'The wavelength file `{url}` does not exist.')

        super().download_grid(resume=resume)
