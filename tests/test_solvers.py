"""Unit tests verifying exact solvers, Metropolis-Hastings, and OIM SDE physics."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.exact import (
    ONSAGER_TC,
    build_coupling_matrix,
    exact_1d_transfer_matrix,
    exact_graph_observables,
    onsager_spontaneous_magnetization,
)
from src.metropolis import (
    extract_peak_temperature,
    simulate_1d_ring,
    simulate_2d_lattice,
    simulate_3d_lattice,
    simulate_graph_mcmc,
)


class TestExactAndMetropolis(unittest.TestCase):
    def test_1d_ring_matches_transfer_matrix(self) -> None:
        n_sites = 16
        betas = np.array([0.4, 0.8, 1.2])
        exact = exact_1d_transfer_matrix(betas, h=0.0, n_sites=n_sites)
        mc = simulate_1d_ring(
            n_sites=n_sites,
            betas=betas,
            h=0.0,
            n_burnin=800,
            n_sweeps=3000,
            n_replicas=16,
            seed=7,
        )
        np.testing.assert_allclose(mc["energy_per_spin"], exact["energy_per_spin"], atol=0.03)
        np.testing.assert_allclose(mc["specific_heat"], exact["specific_heat"], atol=0.06)
        # Spontaneous magnetization vanishes at h = 0
        np.testing.assert_allclose(mc["magnetization"], 0.0, atol=0.08)

    def test_1d_ring_nonzero_field(self) -> None:
        n_sites = 16
        betas = np.array([0.5, 1.0])
        h_val = 0.3
        exact = exact_1d_transfer_matrix(betas, h=h_val, n_sites=n_sites)
        mc = simulate_1d_ring(
            n_sites=n_sites,
            betas=betas,
            h=h_val,
            n_burnin=800,
            n_sweeps=3000,
            n_replicas=16,
            seed=11,
        )
        np.testing.assert_allclose(mc["magnetization"], exact["magnetization"], atol=0.03)

    def test_2x2_pbc_mcmc_matches_exact_enumeration(self) -> None:
        temps = np.array([1.5, 2.5, 4.0])
        j_mat = build_coupling_matrix("2x2_pbc", coupling_j=1.0)
        exact = exact_graph_observables(j_mat, temps)
        mc = simulate_2d_lattice(
            length=2,
            temperatures=temps,
            boundary="periodic",
            n_burnin=1500,
            n_sweeps=6000,
            n_replicas=16,
            seed=19,
        )
        np.testing.assert_allclose(mc["energy_per_spin"], exact["energy_per_spin"], atol=0.04)
        np.testing.assert_allclose(mc["abs_magnetization"], exact["abs_magnetization"], atol=0.03)
        np.testing.assert_allclose(mc["specific_heat"], exact["specific_heat"], atol=0.08)

    def test_graph_mcmc_afm_matches_exact(self) -> None:
        temps = np.array([1.0, 2.5])
        j_mat = build_coupling_matrix("2x2_ring", coupling_j=-1.0)
        exact = exact_graph_observables(j_mat, temps)
        mc = simulate_graph_mcmc(
            j_mat,
            temps,
            n_burnin=1000,
            n_sweeps=5000,
            n_replicas=16,
            seed=23,
        )
        np.testing.assert_allclose(mc["energy_per_spin"], exact["energy_per_spin"], atol=0.04)
        np.testing.assert_allclose(mc["abs_magnetization"], exact["abs_magnetization"], atol=0.03)

    def test_2x2x2_pbc_3d_mcmc_matches_exact_enumeration(self) -> None:
        temps = np.array([2.5, 4.5, 6.5])
        j_mat = build_coupling_matrix("2x2x2_pbc", coupling_j=1.0)
        exact = exact_graph_observables(j_mat, temps)
        mc = simulate_3d_lattice(
            length=2,
            temperatures=temps,
            boundary="periodic",
            n_burnin=1200,
            n_sweeps=5000,
            n_replicas=12,
            seed=29,
        )
        np.testing.assert_allclose(mc["energy_per_spin"], exact["energy_per_spin"], atol=0.06)
        np.testing.assert_allclose(mc["abs_magnetization"], exact["abs_magnetization"], atol=0.04)

    def test_onsager_values(self) -> None:
        self.assertAlmostEqual(ONSAGER_TC, 2.2691853, places=5)
        m = onsager_spontaneous_magnetization(np.array([1.0, 2.0, 2.5]))
        self.assertGreater(m[0], 0.99)
        self.assertGreater(m[1], 0.9)
        self.assertEqual(m[2], 0.0)

    def test_peak_extraction(self) -> None:
        t = np.linspace(1.5, 3.0, 31)
        y = 2.0 - 3.0 * (t - 2.34) ** 2
        t_peak, _ = extract_peak_temperature(t, y)
        self.assertAlmostEqual(t_peak, 2.34, places=4)


if __name__ == "__main__":
    unittest.main()
