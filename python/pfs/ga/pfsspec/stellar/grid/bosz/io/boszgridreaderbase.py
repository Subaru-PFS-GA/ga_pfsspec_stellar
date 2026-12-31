from pfs.ga.pfsspec.stellar.grid.io import ModelGridReader

class BoszGridReaderBase(ModelGridReader):
    """
    Common functions to import the different versions of the BOSZ grid.
    """

    def __init__(self, grid=None, orig=None):
        super(BoszGridReaderBase, self).__init__(grid=grid, orig=orig)

        if isinstance(orig, BoszGridReaderBase):
            pass
        else:
            pass

    def get_example_filename(self):
        # Here we use constants because this particular model must exist in every grid.
        return self.reader.get_filename(M_H=0.0, T_eff=5000.0, log_g=1.0, a_M=0.0, C_M=0.0)
