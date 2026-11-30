#!/usr/bin/env python3
"""Checkpointed SHG spectrum with the experimental Wannier-basis solver.

The existing metallic_shg_spectrum.py remains the baseline. This runner
computes only the full response, with one adiabatic width (eta, 2 eta).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from metallic_shg_spectrum import parse_components, save_checkpoint
from shg import bulk_chi_to_sheet_si, bz_mean_to_bulk_chi_si
from wann_tb import read_tb
from wannier_gauge_shg import wannier_gauge_chi_k


def run_mesh(tb_path, ef, nk, omega, eta, kbt, components, dk_cart,
             checkpoint, checkpoint_every=32, kgrid="midpoint"):
    """Return raw BZ averages [frequency, a, b, c]."""
    source = Path(tb_path).resolve()
    stat = source.stat()
    settings = dict(source=str(source), size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns, ef=ef, nk=nk,
                    omega=list(map(float, omega)), eta=eta, kbt=kbt,
                    components=[list(c) for c in components], dk_cart=dk_cart,
                    kgrid=kgrid, backend="wannier_gauge_v1")
    accumulated = np.zeros((len(omega), 3, 3, 3), complex)
    completed = 0
    checkpoint = Path(checkpoint)
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["settings"]) != json.dumps(settings, sort_keys=True):
                raise ValueError(f"checkpoint settings/source changed: {checkpoint}")
            completed = int(saved["completed"])
            accumulated = np.array(saved["accumulated"], copy=True)
        if not 0 <= completed <= nk * nk or accumulated.shape != (len(omega), 3, 3, 3):
            raise ValueError(f"corrupt checkpoint: {checkpoint}")
    tb = read_tb(source)
    shift = 0.5 if kgrid == "midpoint" else 0.0
    for index in range(completed, nk * nk):
        kf = np.array([(index // nk + shift) / nk,
                       (index % nk + shift) / nk, 0.0])
        for iw, w in enumerate(omega):
            accumulated[iw] += wannier_gauge_chi_k(
                tb, kf, ef, float(w), eta, kbt,
                components=components, dk_cart=dk_cart)
        if (index + 1) % checkpoint_every == 0 or index + 1 == nk * nk:
            save_checkpoint(checkpoint, settings, index + 1, accumulated)
            print(f"{source.name}: {index + 1}/{nk * nk} k points", flush=True)
    return accumulated / (nk * nk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plus_tb")
    parser.add_argument("minus_tb")
    parser.add_argument("--ef-plus", type=float, required=True)
    parser.add_argument("--ef-minus", type=float, required=True)
    parser.add_argument("--nk", type=int, default=4)
    parser.add_argument("--omega-min", type=float, required=True)
    parser.add_argument("--omega-max", type=float, required=True)
    parser.add_argument("--n-omega", type=int, default=1)
    parser.add_argument("--eta", type=float, required=True)
    parser.add_argument("--kbt", type=float, required=True)
    parser.add_argument("--dk-cart", type=float, default=1e-3,
                        help="Cartesian central-difference step in inverse Angstrom")
    parser.add_argument("--components", default="xxx,yyy")
    parser.add_argument("--kgrid", choices=("midpoint", "gamma"), default="midpoint")
    parser.add_argument("--cell-volume-a3", type=float, required=True)
    parser.add_argument("--cell-height-a", type=float, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=32)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if (args.nk < 1 or args.n_omega < 1 or args.omega_min <= 0 or
            args.omega_max < args.omega_min or args.eta <= 0 or
            args.kbt <= 0 or args.dk_cart <= 0 or
            args.cell_volume_a3 <= 0 or args.cell_height_a <= 0 or
            args.checkpoint_every < 1):
        parser.error("invalid mesh, energy range, width, temperature, cell, or step")
    components = parse_components(args.components)
    omega = np.linspace(args.omega_min, args.omega_max, args.n_omega)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    plus = run_mesh(args.plus_tb, args.ef_plus, args.nk, omega, args.eta,
                    args.kbt, components, args.dk_cart,
                    out.with_name(out.name + "_plus.npz"), args.checkpoint_every,
                    args.kgrid)
    minus = run_mesh(args.minus_tb, args.ef_minus, args.nk, omega, args.eta,
                     args.kbt, components, args.dk_cart,
                     out.with_name(out.name + "_minus.npz"), args.checkpoint_every,
                     args.kgrid)

    def sheet(raw):
        return 1e18 * bulk_chi_to_sheet_si(
            bz_mean_to_bulk_chi_si(raw, args.cell_volume_a3), args.cell_height_a)

    responses = dict(plus=sheet(plus), minus=sheet(minus),
                     even=sheet((plus + minus) / 2),
                     odd=sheet((plus - minus) / 2))
    output = Path(str(out) + ".csv")
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        columns = ["omega_eV"]
        for tag in responses:
            for component in components:
                label = "".join("xyz"[axis] for axis in component)
                columns.extend((f"Re_{tag}_full_{label}_nm2V",
                                f"Im_{tag}_full_{label}_nm2V"))
        writer.writerow(columns)
        for iw, w in enumerate(omega):
            row = [float(w)]
            for response in responses.values():
                for component in components:
                    value = response[(iw,) + component]
                    row.extend((value.real, value.imag))
            writer.writerow(row)
    metadata = dict(backend="wannier_gauge_v1", plus_tb=str(Path(args.plus_tb).resolve()),
                    minus_tb=str(Path(args.minus_tb).resolve()),
                    ef_plus=args.ef_plus, ef_minus=args.ef_minus, nk=args.nk,
                    eta=args.eta, kbt=args.kbt, dk_cart=args.dk_cart,
                    kgrid=args.kgrid, components=args.components,
                    cell_volume_a3=args.cell_volume_a3,
                    cell_height_a=args.cell_height_a, seconds=time.time()-started)
    Path(str(out) + ".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"DONE {output}", flush=True)


if __name__ == "__main__":
    main()
