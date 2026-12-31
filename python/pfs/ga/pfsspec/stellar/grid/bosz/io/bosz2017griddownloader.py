from pfs.ga.pfsspec.core.grid import ArrayGrid
from pfs.ga.pfsspec.stellar.grid import ModelGrid
from pfs.ga.pfsspec.stellar.grid.io import ModelGridDownloader
from pfs.ga.pfsspec.stellar.grid.bosz import Bosz2017
from .bosz2017spectrumreader import Bosz2017SpectrumReader

class Bosz2017GridDownloader(ModelGridDownloader):
    def __init__(self, grid=None, orig=None):
        super(Bosz2017GridDownloader, self).__init__(grid=grid, orig=orig)

        if isinstance(orig, Bosz2017GridDownloader):
            pass
        else:
            pass

    def create_grid(self):
        return ModelGrid(Bosz2017(), ArrayGrid)

    def create_reader(self, input_path, output_path):
        return Bosz2017SpectrumReader(input_path)
