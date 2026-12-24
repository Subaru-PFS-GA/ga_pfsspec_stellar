import os
import numpy as np

from pfs.ga.pfsspec.stellar.grid.gk2025.io import GK2025SpectrumReader

from .....core.test_base import TestBase

class TestGK2025SpectrumReader(TestBase):
    PARAMS = dict(M_H=0.0, T_eff=5000.0, log_g=1.0, a_M=0.0, C=0.0)

    # Loading the index of the grid takes a few seconds, do it only once
    INDEX = {}

    def get_reader(self, grid='fullres', **kwargs):
        path = os.path.join(self.PFSSPEC_DATA_PATH, 'download/models/stellar/grid/gk2025/final', grid)
        reader = GK2025SpectrumReader(path, **kwargs)
        if grid not in self.INDEX:
            reader.load_index()
            self.INDEX[grid] = reader.index
        reader.index = self.INDEX[grid]
        return reader

    def read_spectrum(self, reader):
        return reader.read(reader.prefix_filename(reader.get_filename(**self.PARAMS)))

    def test_get_filename(self):
        reader = self.get_reader()

        fn = reader.get_filename(**self.PARAMS)
        self.assertEqual(('z0.0_a0.0_cm.zip', 'z0.0_a0.0_cm/z0.0_a0.0_c0.0_5000_1.0.pkl'), fn)

        # No such model
        with self.assertRaises(KeyError):
            reader.get_filename(**{ **self.PARAMS, 'T_eff': 5050.0 })

    def test_is_file(self):
        reader = self.get_reader()
        zip_name, file_name = reader.prefix_filename(reader.get_filename(**self.PARAMS))

        self.assertTrue(reader.is_file((zip_name, file_name)))
        self.assertFalse(reader.is_file((zip_name, 'missing.pkl')))
        self.assertFalse(reader.is_file(('missing.zip', file_name)))

    def test_read(self):
        spec = self.read_spectrum(self.get_reader())

        self.assertEqual(5000.0, spec.T_eff)
        self.assertEqual(1.0, spec.log_g)

        for v in [spec.wave, spec.flux, spec.cont, spec.line]:
            self.assertEqual((393657,), v.shape)
            self.assertEqual(np.float64, v.dtype)
            self.assertTrue(np.all(np.isfinite(v)))
        np.testing.assert_array_equal(spec.cont * spec.line, spec.flux)

    def test_read_wave(self):
        spec = self.read_spectrum(self.get_reader())

        self.assertTrue(spec.is_wave_regular)
        self.assertTrue(spec.is_wave_log)
        self.assertFalse(spec.is_wave_lin)
        self.assertFalse(spec.is_wave_vacuum)

        # The flags must be true: the convolution relies on the logarithmic binning
        np.testing.assert_allclose(np.diff(np.log(spec.wave)), np.log(1 + 1 / 300000), rtol=1e-8)
        self.assertTrue(3500 <= spec.wave[0] < spec.wave[-1] <= 13000)

        # Each wavelength is inside its bin
        self.assertEqual((393658,), spec.wave_edges.shape)
        self.assertTrue(np.all(spec.wave_edges[:-1] < spec.wave))
        self.assertTrue(np.all(spec.wave < spec.wave_edges[1:]))

    def check_wave_lim(self, grid, size):
        full = self.read_spectrum(self.get_reader(grid))

        reader = self.get_reader(grid)
        reader.init_from_args({ 'lambda': [5000.0, 5100.0] })
        spec = self.read_spectrum(reader)

        self.assertEqual((size,), spec.wave.shape)
        self.assertTrue(5000 <= spec.wave[0] < spec.wave[-1] <= 5100)

        # Same pixels as in the full spectrum
        i = np.searchsorted(full.wave, 5000.0)
        s = np.s_[i:i + size]
        for name in ['wave', 'flux', 'cont', 'line']:
            np.testing.assert_array_equal(getattr(full, name)[s], getattr(spec, name))

        # One more edge than pixels
        np.testing.assert_array_equal(full.wave_edges[i:i + size + 1], spec.wave_edges)

        # The limits must be applied the same way when reading the next spectrum
        again = self.read_spectrum(reader)
        np.testing.assert_array_equal(spec.wave_edges, again.wave_edges)
        np.testing.assert_array_equal(spec.flux, again.flux)

    def test_read_wave_lim(self):
        self.check_wave_lim('fullres', 5941)

    def test_read_wave_lim_binned(self):
        self.check_wave_lim('binned', 594)
