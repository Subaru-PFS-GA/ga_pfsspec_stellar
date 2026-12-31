import re

from .boszspectrumreaderbase import BoszSpectrumReaderBase

class Bosz2024SpectrumReader(BoszSpectrumReaderBase):

    # NOTE: the resampled spectra contain the flux and the continuum only, the wavelengths are
    #       in a separate file for each resolution.

    BASE_URL = 'https://archive.stsci.edu/hlsps/bosz/bosz2024'

    RESOLUTIONS = [ 500, 1000, 2000, 5000, 10000, 20000, 50000 ]
    V_TURBS = [ 0, 1, 2, 4 ]

    def __init__(self, path=None, wave_lim=None, resolution=None, v_turb=None, orig=None):
        super(Bosz2024SpectrumReader, self).__init__(path=path, wave_lim=wave_lim, resolution=resolution, orig=orig)

        if not isinstance(orig, Bosz2024SpectrumReader):
            self.v_turb = v_turb if v_turb is not None else 1
        else:
            self.v_turb = v_turb if v_turb is not None else orig.v_turb

    def add_args(self, parser):
        super(Bosz2024SpectrumReader, self).add_args(parser)

        parser.add_argument("--v-turb", type=int, default=None, choices=self.V_TURBS, help="Microturbulence velocity, km/s.\n")

    def init_from_args(self, args):
        super(Bosz2024SpectrumReader, self).init_from_args(args)

        self.v_turb = self.get_arg('v_turb', self.v_turb, args)

    def get_resolution_name(self):
        if self.resolution not in self.RESOLUTIONS:
            raise ValueError(f'Resolution must be one of {self.RESOLUTIONS} but it is {self.resolution}.')

        return f'r{self.resolution}'

    def get_atmosphere_name(self, T_eff, log_g):
        # Both MARCS and ATLAS9 models are available between 7500 and 8000 K, use MARCS

        if T_eff > 8000:
            return 'ap'         # ATLAS9, plane-parallel
        elif log_g > 3:
            return 'mp'         # MARCS, plane-parallel
        else:
            return 'ms'         # MARCS, spherical

    def get_filename(self, **kwargs):
        # bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz

        M_H = kwargs.pop('M_H')
        C_M = kwargs.pop('C_M')
        a_M = kwargs.pop('a_M')
        T_eff = kwargs.pop('T_eff')
        log_g = kwargs.pop('log_g')

        fn = 'bosz2024'
        fn += '_' + self.get_atmosphere_name(T_eff, log_g)
        fn += '_t{:d}'.format(int(T_eff))
        fn += '_g{:+.1f}'.format(log_g)
        fn += '_m{:+.2f}'.format(M_H)
        fn += '_a{:+.2f}'.format(a_M)
        fn += '_c{:+.2f}'.format(C_M)
        fn += '_v{:d}'.format(self.v_turb)
        fn += '_' + self.get_resolution_name()
        fn += '_resam.txt.gz'

        return fn

    def get_url(self, **kwargs):
        # https://archive.stsci.edu/hlsps/bosz/bosz2024/r500/m+0.00/bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz

        url = self.BASE_URL
        url += '/' + self.get_resolution_name()
        url += '/m{:+.2f}'.format(kwargs['M_H'])
        url += '/' + self.get_filename(**kwargs)

        return url

    def get_wave_filename(self):
        # bosz2024_wave_r500.txt

        return f'bosz2024_wave_{self.get_resolution_name()}.txt'

    def get_wave_url(self):
        # https://archive.stsci.edu/hlsps/bosz/bosz2024/wavelength_grids/bosz2024_wave_r500.txt

        return self.BASE_URL + '/wavelength_grids/' + self.get_wave_filename()

    @staticmethod
    def parse_filename(filename):

        # bosz2024_mp_t5000_g+5.0_m+0.00_a+0.00_c+0.00_v0_r500_resam.txt.gz

        p = r'bosz2024_(?:ms|mp|ap)_t(\d{4,5})_g([+-]\d\.\d)_m([+-]\d\.\d{2})_a([+-]\d\.\d{2})_c([+-]\d\.\d{2})_'
        m = re.search(p, filename)

        return {
            'M_H': float(m.group(3)),
            'C_M': float(m.group(5)),
            'a_M': float(m.group(4)),
            'T_eff': float(m.group(1)),
            'log_g': float(m.group(2))
        }
