import os
import h5py
import numpy as np

from pfs.ga.pfsspec.core import Pipeline
from pfs.ga.pfsspec.stellar.grid.gk2025.io import GK2025GridReader
from pfs.ga.pfsspec.stellar.grid.gk2025.gk2025spectrum import GK2025Spectrum

from ..stellartestbase import StellarTestBase

class TestModelGridReader(StellarTestBase):
    INDEX = (0, 1, 2, 3, 4)

    def get_reader(self, **kwargs):
        reader = GK2025GridReader()
        config = { 'pipelines': { 'basic': Pipeline } }
        reader.init_from_args(None, config, { 'pipeline': 'basic', 'chunking': 'spectrum', **kwargs })
        return reader

    def get_spectrum(self):
        rng = np.random.default_rng(0)
        spec = GK2025Spectrum()
        spec.wave = np.linspace(3000, 9000, 1000)
        spec.cont = np.linspace(1e6, 2e6, 1000)
        spec.line = rng.uniform(0, 1, size=1000)
        spec.flux = spec.cont * spec.line
        return spec

    def import_spectrum(self, **kwargs):
        # Send a single spectrum through the same steps as the import
        filename = self.get_test_filename(filename='test_modelgridreader', ext='.h5')
        if os.path.isfile(filename):
            os.remove(filename)

        reader = self.get_reader(**kwargs)
        spec = self.get_spectrum()
        reader.grid.set_wave(spec.wave)
        reader.grid.save(filename, format='h5')
        reader.grid.allocate_values()

        reader.drop_values(spec)
        reader.convert_values(spec)
        reader.store_item((self.INDEX, {}, spec))

        return filename

    def test_defaults(self):
        spec = self.get_spectrum()
        with h5py.File(self.import_spectrum(), 'r') as f:
            self.assertEqual({'flux', 'cont'}, set(f['grid/arrays']))

            flux = f['grid/arrays/flux/value']
            self.assertEqual(np.float64, flux.dtype)
            self.assertIsNone(flux.compression)
            self.assertFalse(flux.shuffle)
            np.testing.assert_array_equal(spec.flux, flux[self.INDEX])

    def test_compression_none(self):
        with h5py.File(self.import_spectrum(compression='none'), 'r') as f:
            self.assertIsNone(f['grid/arrays/flux/value'].compression)

    def test_values(self):
        with h5py.File(self.import_spectrum(values=['flux', 'cont', 'line']), 'r') as f:
            self.assertEqual({'flux', 'cont', 'line'}, set(f['grid/arrays']))

    def test_float32_rounded(self):
        spec = self.get_spectrum()
        filename = self.import_spectrum(
            compression='gzip', values=['flux', 'cont'], dtype='float32', round_bits=16)

        with h5py.File(filename, 'r') as f:
            self.assertEqual({'flux', 'cont'}, set(f['grid/arrays']))

            for name in ['flux', 'cont']:
                ds = f[f'grid/arrays/{name}/value']
                self.assertEqual(np.float32, ds.dtype)
                self.assertEqual('gzip', ds.compression)
                self.assertTrue(ds.shuffle)
                self.assertEqual((1, 1, 1, 1, 1, 1000), ds.chunks)
                np.testing.assert_allclose(ds[self.INDEX], getattr(spec, name), rtol=2.0**-17 * 1.01)
                self.assertTrue(f[f'grid/arrays/{name}/index'][self.INDEX])

            # Wavelengths are always stored in full precision
            self.assertEqual(np.float64, f['modelgrid/wave'].dtype)
            np.testing.assert_array_equal(spec.wave, f['modelgrid/wave'][()])
