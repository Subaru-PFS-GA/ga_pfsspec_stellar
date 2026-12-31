from pfs.ga.pfsspec.core.grid import ArrayGrid
from pfs.ga.pfsspec.stellar.grid import ModelGrid
from pfs.ga.pfsspec.stellar.grid.bosz import Bosz2017
from .boszgridreaderbase import BoszGridReaderBase
from .bosz2017spectrumreader import Bosz2017SpectrumReader

class Bosz2017GridReader(BoszGridReaderBase):
    def __init__(self, grid=None, orig=None):
        super(Bosz2017GridReader, self).__init__(grid=grid, orig=orig)

        if isinstance(orig, Bosz2017GridReader):
            pass
        else:
            pass

    def create_grid(self):
        return ModelGrid(Bosz2017(), ArrayGrid)

    def create_reader(self, input_path, output_path):
        return Bosz2017SpectrumReader(input_path)
