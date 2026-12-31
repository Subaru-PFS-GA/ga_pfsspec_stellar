import numpy as np

from pfs.ga.pfsspec.stellar.grid.bosz import Bosz2024
from pfs.ga.pfsspec.stellar.grid.bosz.io import Bosz2024SpectrumReader

from .....core.test_base import TestBase

class TestBosz2024SpectrumReader(TestBase):
    def test_get_filename(self):
        reader = Bosz2024SpectrumReader(resolution=20000)

        # MARCS spherical, MARCS plane-parallel and ATLAS9
        fn = reader.get_filename(M_H=-0.5, T_eff=4000.0, log_g=3.0, a_M=0.25, C_M=0.0)
        self.assertEqual('bosz2024_ms_t4000_g+3.0_m-0.50_a+0.25_c+0.00_v1_r20000_resam.txt.gz', fn)

        fn = reader.get_filename(M_H=0.0, T_eff=8000.0, log_g=3.5, a_M=0.0, C_M=-0.75)
        self.assertEqual('bosz2024_mp_t8000_g+3.5_m+0.00_a+0.00_c-0.75_v1_r20000_resam.txt.gz', fn)

        fn = reader.get_filename(M_H=0.0, T_eff=10000.0, log_g=2.0, a_M=0.0, C_M=0.0)
        self.assertEqual('bosz2024_ap_t10000_g+2.0_m+0.00_a+0.00_c+0.00_v1_r20000_resam.txt.gz', fn)

        reader = Bosz2024SpectrumReader(resolution=500, v_turb=0)
        fn = reader.get_filename(M_H=0.0, T_eff=2800.0, log_g=-0.5, a_M=0.0, C_M=0.0)
        self.assertEqual('bosz2024_ms_t2800_g-0.5_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz', fn)

    def test_get_url(self):
        reader = Bosz2024SpectrumReader(resolution=500, v_turb=0)
        
        url = reader.get_url(M_H=0.0, T_eff=5000.0, log_g=5.0, a_M=0.0, C_M=0.0)
        self.assertEqual('https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz', url)
        
        url = reader.get_wave_url()
        self.assertEqual('https://archive.stsci.edu/hlsps/bosz/bosz2024/wavelength_grids/bosz2024_wave_r500.txt', url)

    def test_invalid_resolution(self):
        for resolution in [ None, 3000 ]:
            reader = Bosz2024SpectrumReader(resolution=resolution)
            with self.assertRaises(ValueError):
                reader.get_filename(M_H=0.0, T_eff=5000.0, log_g=5.0, a_M=0.0, C_M=0.0)

    def test_orig(self):
        reader = Bosz2024SpectrumReader(path='path', resolution=500, v_turb=0)
        reader = Bosz2024SpectrumReader(orig=reader)
        self.assertEqual(('path', 500, 0), (reader.path, reader.resolution, reader.v_turb))

    def test_parse_filename(self):
        # The parameters of all file names must be recovered
        reader = Bosz2024SpectrumReader(resolution=20000)
        config = Bosz2024()
        for T_eff in config.get_T_eff_values():
            for log_g in config.get_log_g_values():
                for M_H, a_M, C_M in [ (-2.5, -0.25, -0.75), (0.0, 0.0, 0.0), (0.75, 0.5, 0.5) ]:
                    params = dict(M_H=M_H, T_eff=T_eff, log_g=log_g, a_M=a_M, C_M=C_M)
                    self.assertEqual(params, Bosz2024SpectrumReader.parse_filename(reader.get_filename(**params)))
