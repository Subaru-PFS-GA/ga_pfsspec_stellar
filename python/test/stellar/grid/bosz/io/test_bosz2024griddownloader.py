import os
from tempfile import TemporaryDirectory

from pfs.ga.pfsspec.stellar.grid.bosz.io import Bosz2024GridDownloader, Bosz2024SpectrumReader

from .....core.test_base import TestBase

class DummyDownloader(Bosz2024GridDownloader):
    # Write files without accessing the network

    def __init__(self, outdir, missing=(), failing=(), resume=False):
        super().__init__()

        self.missing = missing
        self.failing = failing
        self.urls = []

        self.outdir = outdir
        self.resume = resume
        self.parallel = False
        self.reader = Bosz2024SpectrumReader(resolution=20000)
        self.grid = self.create_grid()
        self.grid.init_from_args(dict(M_H=[0.0, 0.0], T_eff=[3500, 3700], log_g=[5.0, 5.0], a_M=[0.0, 0.0], C_M=[0.0, 0.0]))

    def wget_download_strict(self, url, outfile, **kwargs):
        self.urls.append(url)
        if any(s in url for s in self.failing):
            raise Exception('Download failed.')
        elif any(s in url for s in self.missing):
            return False
        else:
            open(outfile, 'w').close()
            return True

class TestBosz2024GridDownloader(TestBase):
    def test_download_grid(self):
        with TemporaryDirectory() as outdir:
            d = DummyDownloader(outdir, missing=['t3600'])
            with self.assertLogs('pfsspec', level='INFO') as log:
                d.download_grid()

            self.assertEqual(4, len(d.urls))
            self.assertEqual([
                'bosz2024_mp_t3500_g+5.0_m+0.00_a+0.00_c+0.00_v1_r20000_resam.txt.gz',
                'bosz2024_mp_t3700_g+5.0_m+0.00_a+0.00_c+0.00_v1_r20000_resam.txt.gz',
                'bosz2024_wave_r20000.txt'
            ], sorted(os.listdir(outdir)))
            self.assertTrue(any('2 files downloaded, 0 already existed, 1 models are missing' in s for s in log.output))

            # Only the missing file is requested again
            d = DummyDownloader(outdir, resume=True)
            d.download_grid()
            self.assertEqual(1, len(d.urls))
            self.assertIn('t3600', d.urls[0])

    def test_download_grid_errors(self):
        # Stop at the first error
        with TemporaryDirectory() as outdir:
            d = DummyDownloader(outdir, failing=['t3600'])
            with self.assertRaises(Exception):
                d.download_grid()
            self.assertEqual(3, len(d.urls))

        # No wavelength file or no models at all
        for missing in [ 'wave', '_t3' ]:
            with TemporaryDirectory() as outdir:
                d = DummyDownloader(outdir, missing=[missing])
                with self.assertRaises(Exception):
                    d.download_grid()
