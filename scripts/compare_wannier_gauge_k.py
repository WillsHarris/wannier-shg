#!/usr/bin/env python3
"""Compare both full-current SHG solvers at one k point and several steps."""

import argparse

import numpy as np

from metallic_shg import band_hessian, kinetic_chi_k
from metallic_shg_spectrum import parse_components
from wann_tb import at_k, read_tb
from wannier_gauge_shg import wannier_gauge_chi_k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tb")
    parser.add_argument("--kf", type=float, nargs=3, required=True,
                        metavar=("KX", "KY", "KZ"), help="fractional k")
    parser.add_argument("--ef", type=float, required=True)
    parser.add_argument("--omega", type=float, required=True)
    parser.add_argument("--eta", type=float, required=True)
    parser.add_argument("--kbt", type=float, required=True)
    parser.add_argument("--components", default="xxx,yyy")
    parser.add_argument("--steps", type=float, nargs="+",
                        default=[3e-3, 1e-3, 3e-4, 1e-4],
                        help="Cartesian finite-difference steps in inverse Angstrom")
    args = parser.parse_args()
    if args.omega <= 0 or args.eta <= 0 or args.kbt <= 0 or any(s <= 0 for s in args.steps):
        parser.error("omega, eta, kbt, and steps must be positive")
    tb = read_tb(args.tb)
    kf = np.array(args.kf)
    components = parse_components(args.components)
    q = at_k(tb, kf, with_generalized_derivative=True)
    hessian = band_hessian(tb, kf, q)
    current = kinetic_chi_k(q, hessian, args.ef, args.omega,
                            args.eta, args.eta, args.kbt,
                            components=components,
                            broadening_scheme="adiabatic")[0]
    print("component  dk_cart_A^-1  Wannier_basis  current_kernel  relative_difference")
    for step in args.steps:
        alternate = wannier_gauge_chi_k(tb, kf, args.ef, args.omega,
                                        args.eta, args.kbt,
                                        components=components, dk_cart=step)
        for component in components:
            label = "".join("xyz"[axis] for axis in component)
            a, b = alternate[component], current[component]
            difference = abs(a - b) / max(abs(b), 1e-12)
            print(f"{label:>3}  {step:.1e}  {a:.8g}  {b:.8g}  {difference:.3g}")


if __name__ == "__main__":
    main()
