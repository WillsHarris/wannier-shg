"""Local length-gauge SHG prototype in the smooth Wannier basis.

This is an alternative to ``metallic_shg.kinetic_chi_k``.  It differentiates
the density matrix in the Wannier basis, so the source never constructs
individual-band dipoles proportional to 1/(E_m-E_n).  A single adiabatic
rate is used: eta at the input frequency and 2*eta at the output frequency.
The output has the same raw, per-k convention as ``kinetic_chi_k``.

The finite-difference derivative makes this a small-model validation solver,
not yet a production trilayer integrator.  Positive electronic temperature is
required so that the equilibrium density matrix is smooth at the Fermi level.
"""

import numpy as np

from metallic_shg import fermi_data


def wannier_gauge_chi_k(
    tb, kf, ef, photon_energy, eta, kbt,
    components=((0, 0, 0), (1, 1, 1)), dk_cart=1e-3,
):
    """Return a 3x3x3 raw SHG tensor at a fractional k point.

    ``dk_cart`` is the central-difference step in inverse Angstrom.  Both
    incident-field orders are averaged, as in the existing current kernel.
    """
    if photon_energy <= 0 or eta <= 0 or kbt <= 0 or dk_cart <= 0:
        raise ValueError("photon energy, eta, kbt and dk_cart must be positive")
    components = tuple(tuple(index for index in comp) for comp in components)
    if any(len(comp) != 3 or any(a not in (0, 1, 2) for a in comp)
           for comp in components):
        raise ValueError("components must be Cartesian index triples")
    kf = np.asarray(kf, dtype=float)
    if kf.shape != (3,):
        raise ValueError("kf must have three fractional coordinates")
    nr = len(tb["R"])
    if len(tb["deg"]) != nr or np.any(tb["deg"] <= 0):
        raise ValueError("invalid Wannier R-vector degeneracies")
    steps = dk_cart * tb["lat"].T / (2 * np.pi)
    cache = {}

    def state(point):
        key = tuple(point)
        if key not in cache:
            phase = np.exp(2j * np.pi * (tb["R"] @ point)) / tb["deg"]
            H = np.einsum("r,rmn->mn", phase, tb["H"], optimize=True)
            H = (H + H.conj().T) / 2
            A = np.einsum("r,rmna->amn", phase, tb["r"], optimize=True)
            A = (A + A.swapaxes(1, 2).conj()) / 2
            dH = np.einsum("r,ra,rmn->amn", phase, 1j * tb["Rcart"],
                           tb["H"], optimize=True)
            dH = (dH + dH.swapaxes(1, 2).conj()) / 2
            energies, U = np.linalg.eigh(H)
            occupations = fermi_data(energies, ef, kbt)[0]
            rho0 = (U * occupations[None, :]) @ U.conj().T
            cache[key] = (H, A, dH, energies, U, rho0)
        return cache[key]

    def resolve(source, point, energy, damping):
        _, _, _, energies, U, _ = state(point)
        source_h = U.conj().T @ source @ U
        gap = energies[:, None] - energies[None, :]
        response_h = source_h / (damping - 1j * (energy - gap))
        return U @ response_h @ U.conj().T

    def covariant_derivative(matrix_at_point, point, axis):
        """Derivative of a smooth Wannier-basis matrix, including connection."""
        delta = steps[axis]
        derivative = (matrix_at_point(point + delta) -
                      matrix_at_point(point - delta)) / (2 * dk_cart)
        A = state(point)[1][axis]
        matrix = matrix_at_point(point)
        return derivative - 1j * (A @ matrix - matrix @ A)

    def equilibrium(point):
        return state(point)[5]

    first_order = {}

    def rho1(point, axis):
        key = (tuple(point), axis)
        if key not in first_order:
            source = covariant_derivative(equilibrium, point, axis)
            first_order[key] = resolve(source, point, photon_energy, eta)
        return first_order[key]

    H, A, dH, _, _, _ = state(kf)
    velocity = dH + 1j * (H @ A - A @ H)
    output = np.zeros((3, 3, 3), dtype=complex)
    normalization = -2j * (photon_energy + 1j * eta)
    for a, b, c in components:
        value = 0j
        for derivative_axis, input_axis in ((b, c), (c, b)):
            source = covariant_derivative(
                lambda point: rho1(point, input_axis), kf, derivative_axis)
            rho2 = resolve(source, kf, 2 * photon_energy, 2 * eta)
            value += np.trace(velocity[a] @ rho2) / normalization
        output[a, b, c] = 0.5 * value
    return output
