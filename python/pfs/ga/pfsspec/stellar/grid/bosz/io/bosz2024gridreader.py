from pfs.ga.pfsspec.core.grid import ArrayGrid, GridEnumerator
from pfs.ga.pfsspec.stellar.grid import ModelGrid
from pfs.ga.pfsspec.stellar.grid.bosz import Bosz2024
from .boszgridreaderbase import BoszGridReaderBase
from .bosz2024spectrumreader import Bosz2024SpectrumReader

class Bosz2024GridReader(BoszGridReaderBase):
    def __init__(self, grid=None, orig=None):
        super(Bosz2024GridReader, self).__init__(grid=grid, orig=orig)

        if isinstance(orig, Bosz2024GridReader):
            pass
        else:
            pass

    def create_grid(self):
        return ModelGrid(Bosz2024(), ArrayGrid)

    def create_reader(self, input_path, output_path):
        return Bosz2024SpectrumReader(input_path)

    def get_example_filename(self):
        # Usually only a part of the grid is downloaded, so use the first model that exists
        for index, params in GridEnumerator(self.grid, s=self.grid.get_slice()):
            fn = self.reader.get_filename(**params)
            if self.reader.is_file(self.reader.prefix_filename(fn)):
                return fn

        raise FileNotFoundError(f'None of the models of the grid can be found in `{self.reader.path}`.')
