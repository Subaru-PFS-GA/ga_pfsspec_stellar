import gzip
import os
from tempfile import TemporaryDirectory
import numpy as np

from pfs.ga.pfsspec.core import Pipeline
from pfs.ga.pfsspec.stellar.grid import ModelGrid
from pfs.ga.pfsspec.stellar.grid.bosz.io import Bosz2024GridReader, Bosz2024SpectrumReader

from .....core.test_base import TestBase

class TestBosz2024GridReader(TestBase):

    LINE_AIR = 8542.09
    LINE_VACUUM = 8544.44

    def write_files(self, path):
        # Write a few models in the format of the archive, one of them is missing
        wave = np.exp(np.arange(np.log(1000), np.log(10000), 1 / 46000))
        np.savetxt(os.path.join(path, 'bosz2024_wave_r20000.txt'), wave, fmt='%.4f')

        reader = Bosz2024SpectrumReader(resolution=20000)
        for T_eff in [ 3500.0, 3600.0 ]:
            for log_g in [ 4.5, 5.0 ]:
                if (T_eff, log_g) != (3500.0, 4.5):
                    cont = np.full(wave.shape, T_eff)
                    flux = cont * (1 - 0.5 * np.exp(-0.5 * (wave - self.LINE_AIR)**2 / 0.2**2))
                    fn = reader.get_filename(M_H=0.0, T_eff=T_eff, log_g=log_g, a_M=0.0, C_M=0.0)
                    with gzip.open(os.path.join(path, fn), 'wt') as f:
                        np.savetxt(f, np.stack([flux, cont], axis=-1), fmt='%.4e')

        return wave

    def import_grid(self, path, outdir, wave_lim=[3000, 9000], T_eff=[3500, 3600]):
        args = {
            'pipeline': 'basic',
            'resolution': 20000,
            'lambda': wave_lim,
            'M_H': [0.0, 0.0], 'T_eff': T_eff, 'log_g': [4.5, 5.0], 'a_M': [0.0, 0.0], 'C_M': [0.0, 0.0],
            'chunking': 'spectrum',
            'compression': 'gzip',
            'dtype': 'float32',
            'round_bits': 16,
            'threads': 1
        }

        r = Bosz2024GridReader()
        r.init_from_args(None, {'pipelines': {'basic': Pipeline}}, args)
        r.parallel = False
        r.open_data(args, path, outdir)
        r.run()
        r.save_data(args, outdir)

        return os.path.join(outdir, 'spectra.h5')

    def test_read(self):
        with TemporaryDirectory() as path:
            wave = self.write_files(path)
            reader = Bosz2024SpectrumReader(path, wave_lim=[3000, 9000], resolution=20000)
            fn = reader.get_filename(M_H=0.0, T_eff=3600.0, log_g=5.0, a_M=0.0, C_M=0.0)
            spec = reader.read(reader.prefix_filename(fn))

            self.assertIs(False, spec.is_wave_vacuum)
            self.assertEqual(np.sum((3000 <= wave) & (wave <= 9000)), spec.wave.shape[0])
            self.assertEqual(spec.wave.shape, spec.flux.shape)
            np.testing.assert_allclose(spec.cont, 4 * 3600.0)
            self.assertLess(np.abs(spec.wave[np.argmin(spec.flux)] - self.LINE_AIR), 0.2)

    def test_read_wave_lim(self):
        # The full range cannot be converted to vacuum
        with TemporaryDirectory() as path:
            self.write_files(path)
            for wave_lim in [ None, [1500, 9000] ]:
                reader = Bosz2024SpectrumReader(path, wave_lim=wave_lim, resolution=20000)
                fn = reader.get_filename(M_H=0.0, T_eff=3600.0, log_g=5.0, a_M=0.0, C_M=0.0)
                with self.assertRaises(ValueError):
                    reader.read(reader.prefix_filename(fn))

    def test_import_grid(self):
        with TemporaryDirectory() as path, TemporaryDirectory() as outdir:
            self.write_files(path)
            fn = self.import_grid(path, outdir)

            grid = ModelGrid.from_file(fn)
            self.assertIs(False, bool(grid.is_wave_vacuum))
            self.assertEqual(np.float64, grid.wave.dtype)

            # Only the requested part of the axes is stored
            np.testing.assert_array_equal([3500, 3600], grid.get_axis('T_eff').values)
            np.testing.assert_array_equal([4.5, 5.0], grid.get_axis('log_g').values)
            self.assertEqual(3, np.sum(grid.grid.value_indexes['flux']))

            # Templates are in vacuum
            spec = grid.get_model(M_H=0.0, T_eff=3600.0, log_g=5.0, a_M=0.0, C_M=0.0)
            self.assertTrue(spec.is_wave_vacuum)
            self.assertLess(np.abs(spec.wave[np.argmin(spec.flux)] - self.LINE_VACUUM), 0.2)
            np.testing.assert_allclose(spec.cont, 4 * 3600.0, rtol=2e-5)

    def test_import_grid_no_models(self):
        with TemporaryDirectory() as path, TemporaryDirectory() as outdir:
            self.write_files(path)
            with self.assertRaises(FileNotFoundError):
                self.import_grid(path, outdir, T_eff=[4000, 4500])
