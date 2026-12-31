import os
import time
from collections import Counter
from tqdm import tqdm

from pfs.ga.pfsspec.core.setup_logger import logger
from pfs.ga.pfsspec.core.util import SmartParallel
from pfs.ga.pfsspec.core.io import Downloader
from pfs.ga.pfsspec.core.grid import GridEnumerator
from pfs.ga.pfsspec.stellar.grid.io.modelgridreader import ModelGridReader

class ModelGridDownloader(Downloader):

    def __init__(self, grid=None, orig=None):
        super(ModelGridDownloader, self).__init__(orig=orig)
        
        if not isinstance(orig, ModelGridDownloader):
            self.grid = grid
            self.reader = None
            self.delay = 0          # Time to wait after each file, in seconds
        else:
            self.grid = grid if grid is not None else orig.grid
            self.reader = orig.reader
            self.delay = orig.delay

    def add_subparsers(self, configurations, parser):
        return None
            
    def add_args(self, parser, config):
        super().add_args(parser, config)

        parser.add_argument('--delay', type=float, help='Time to wait after each file, in seconds.\n')

        # Add spectrum reader parameters
        reader = self.create_reader(None, None)
        reader.add_args(parser)

        # Add grid parameters to allow defining ranges
        grid = self.create_grid()
        grid.add_args(parser)

    def init_from_args(self, script, config, args):
        super().init_from_args(script, config, args)

        self.delay = self.get_arg('delay', self.delay, args)
        
        self.grid = self.create_grid()
        self.grid.init_from_args(args)

        self.reader = self.create_reader(None, None)
        self.reader.init_from_args(args)

    def process_item_error(self, ex, i):
        raise ex

    def process_item(self, i):
        # Called when processing the grid point by point
        index, params = i
        fn = self.reader.get_filename(**params)
        url = self.reader.get_url(**params)

        return self.download_file(url, fn)

    def download_file(self, url, fn):
        # Download a single file with wget, unless it already exists when resuming. Incomplete
        # files are never kept under their final name.
        outfile = os.path.join(self.outdir, fn)
        if self.resume and os.path.isfile(outfile):
            return 'existing'

        found = self.wget_download_strict(url, outfile)
        time.sleep(self.delay)

        return 'downloaded' if found else 'missing'

    def create_grid(self):
        raise NotImplementedError()

    def create_reader(self, input_path, output_path, wave=None, resolution=None):
        raise NotImplementedError()

    def download_grid(self, resume=False):
        # Iterate over the grid points and call a function for each
        logger.info("Downloading grid {}.".format(type(self.grid).__name__))
        if self.top is not None:
            logger.info("Downloading grid will stop after {} items.".format(self.top))

        g = GridEnumerator(self.grid, s=self.grid.get_slice(), top=self.top)
        t = tqdm(total=len(g))
        count = Counter()
        with SmartParallel(verbose=False, parallel=self.parallel, threads=self.threads) as p:
            for res in p.map(self.process_item, self.process_item_error, g):
                # File is saved in process_item
                count[res] += 1
                t.update(1)

        logger.info(f"{count['downloaded']} files downloaded, {count['existing']} already existed, "
                    f"{count['missing']} models are missing from the archive.")

        # It is normal that some of the models are missing, but not all of them
        if count['downloaded'] + count['existing'] == 0:
            raise Exception(f"None of the {count['missing']} models exist in the archive.")

        logger.info("Grid downloaded.")

    def run(self):
        self.download_grid(resume=self.resume)