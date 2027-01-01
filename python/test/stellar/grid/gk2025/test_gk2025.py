import numpy as np
from unittest import TestCase

from pfs.ga.pfsspec.core.grid import ArrayGrid
from pfs.ga.pfsspec.stellar.grid import ModelGrid
from pfs.ga.pfsspec.stellar.grid.bosz import Bosz2024
from pfs.ga.pfsspec.stellar.grid.gk2025 import GK2025

class TestGK2025(TestCase):
    def test_c_map(self):
        # The table must have the same nodes as the grid
        grid = ModelGrid(GK2025(), ArrayGrid)
        grid.config.init_axes(grid.grid)

        np.testing.assert_array_equal(list(GK2025.C_MAP.keys()), grid.get_axis('M_H').values)
        np.testing.assert_array_equal(GK2025.C_MAP_LOG_G, grid.get_axis('log_g').values)
        for row in GK2025.C_MAP.values():
            self.assertEqual(GK2025.C_MAP_LOG_G.size, len(row))

    def test_convert_params(self):
        grid = ModelGrid(GK2025(), ArrayGrid)

        # Dwarf, C is the same as C_M, other parameters do not change
        params = { 'M_H': -2.0, 'T_eff': 5000.0, 'log_g': 4.5, 'a_M': 0.4, 'C': -0.1, 'ebv': 0.01 }
        res = grid.convert_params(params)
        self.assertEqual({ 'M_H': -2.0, 'T_eff': 5000.0, 'log_g': 4.5, 'a_M': 0.4, 'C_M': -0.1, 'ebv': 0.01 }, res)
        self.assertEqual(-0.1, params['C'])

        # Giant, at the node and between nodes
        self.assertAlmostEqual(-0.7, grid.convert_params({ 'M_H': -2.0, 'log_g': 1.0, 'C': -0.1 })['C_M'])
        self.assertAlmostEqual(-0.6, grid.convert_params({ 'M_H': -2.0, 'log_g': 1.25, 'C': -0.1 })['C_M'])

        # Arrays
        res = grid.convert_params({ 'M_H': np.array([-2.0, 0.0]), 'log_g': np.array([1.0, 1.0]), 'C': np.array([0.1, 0.1]) })
        np.testing.assert_allclose(res['C_M'], [-0.5, 0.1])

        # Outside the grid
        with self.assertRaises(ValueError):
            grid.convert_params({ 'M_H': -2.0, 'log_g': 5.5, 'C': 0.0 })

    def test_convert_params_standard(self):
        # Grids with standard axes only
        params = { 'M_H': -2.0, 'log_g': 1.0, 'C_M': -0.1 }
        self.assertEqual(params, ModelGrid(Bosz2024(), ArrayGrid).convert_params(params))
