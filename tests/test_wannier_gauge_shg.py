"""Check the Wannier-basis solver against the analytic current kernel."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_synthetic_mixed_model import build_model  # noqa: E402
from metallic_shg import band_hessian, kinetic_chi_k  # noqa: E402
from wann_tb import at_k  # noqa: E402
from wannier_gauge_shg import wannier_gauge_chi_k  # noqa: E402


class WannierGaugeShgTest(unittest.TestCase):
    def test_finite_difference_converges_to_current_kernel(self):
        lattice, vectors, hamiltonian, position = build_model()
        tb = dict(lat=lattice, nw=hamiltonian.shape[1], R=vectors,
                  deg=np.ones(len(vectors)), H=hamiltonian, r=position,
                  Rcart=vectors @ lattice)
        kf = np.array([0.213, 0.173, 0.0])
        components = ((0, 0, 0), (1, 1, 1))
        ef, omega, eta, kbt = 0.67, 0.45, 0.025, 0.02

        bands = at_k(tb, kf, with_generalized_derivative=True)
        hessian = band_hessian(tb, kf, bands)
        reference = kinetic_chi_k(
            bands, hessian, ef, omega, eta, eta, kbt,
            components=components, broadening_scheme="adiabatic",
        )[0]
        coarse = wannier_gauge_chi_k(
            tb, kf, ef, omega, eta, kbt,
            components=components, dk_cart=1e-3,
        )
        fine = wannier_gauge_chi_k(
            tb, kf, ef, omega, eta, kbt,
            components=components, dk_cart=1e-4,
        )
        for component in components:
            error_coarse = abs(coarse[component] - reference[component])
            error_fine = abs(fine[component] - reference[component])
            self.assertLess(error_fine, error_coarse / 50)
            self.assertLess(error_fine / abs(reference[component]), 1e-5)


if __name__ == "__main__":
    unittest.main()
