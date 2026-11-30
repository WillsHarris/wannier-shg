#!/usr/bin/env python3
"""Full-current (kinetic_chi_k, adiabatic) integrated SHG for ONE tb model.

Single-magnetization +M response only (even/odd needs both +-M). Uses the same
full-current kernel validated against the Wannier-gauge solver. Midpoint grid by
default. Process-parallel (spawn, 1-thread BLAS). Prints/writes the BZ-average
sheet chi(2) (nm^2/V) for xxx,yyy at each requested omega.

Usage:
  single_model_fullcurrent_mesh.py TB --ef EF --nk 48 --omegas 1.5897 \
     --eta 0.05 --kbt 0.025 --kgrid midpoint \
     --cell-volume-a3 V --cell-height-a H --out PREFIX
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, csv, sys, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metallic_shg import band_hessian, kinetic_chi_k
from shg import bulk_chi_to_sheet_si, bz_mean_to_bulk_chi_si
from wann_tb import at_k, read_tb

XXX = (0, 0, 0); YYY = (1, 1, 1); COMPS = (XXX, YYY)
_G = {}


def _init(tb_path, ef, omega, eta, kbt, nk, shift):
    _G.update(tb=read_tb(tb_path), ef=ef, omega=np.asarray(omega, float),
              eta=eta, kbt=kbt, nk=nk, shift=shift)


def _batch(ij):
    tb, ef, omega, eta, kbt, nk, shift = (_G[k] for k in
        ("tb", "ef", "omega", "eta", "kbt", "nk", "shift"))
    acc = np.zeros((len(omega), len(COMPS)), complex)
    for (i, j) in ij:
        kf = np.array([(i + shift) / nk, (j + shift) / nk, 0.0])
        q = at_k(tb, kf, with_generalized_derivative=True)
        hess = band_hessian(tb, kf, q)
        for wi, w in enumerate(omega):
            chi = kinetic_chi_k(q, hess, ef, float(w), eta, eta, kbt,
                                components=COMPS, broadening_scheme="adiabatic",
                                return_current=True)[0]   # full chi
            for ci, c in enumerate(COMPS):
                acc[wi, ci] += chi[c]
    return acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tb")
    p.add_argument("--ef", type=float, required=True)
    p.add_argument("--nk", type=int, default=48)
    p.add_argument("--eta", type=float, default=0.05)
    p.add_argument("--kbt", type=float, default=0.025)
    p.add_argument("--omegas", default="1.5897")
    p.add_argument("--kgrid", choices=("midpoint", "gamma"), default="midpoint")
    p.add_argument("--cell-volume-a3", type=float, required=True)
    p.add_argument("--cell-height-a", type=float, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    omega = np.array([float(x) for x in a.omegas.split(",")])
    shift = 0.5 if a.kgrid == "midpoint" else 0.0
    cells = [(i, j) for i in range(a.nk) for j in range(a.nk)]
    batches = [cells[s:s + a.batch] for s in range(0, len(cells), a.batch)]
    t0 = time.time()
    acc = np.zeros((len(omega), len(COMPS)), complex)
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx,
                             initializer=_init,
                             initargs=(a.tb, a.ef, omega, a.eta, a.kbt, a.nk, shift)) as ex:
        done = 0
        for part in ex.map(_batch, batches):
            acc += part; done += 1
            if done % 50 == 0:
                print(f"{done}/{len(batches)} batches ({time.time()-t0:.0f}s)", flush=True)
    raw = acc / (a.nk * a.nk)

    def sheet(v):
        return 1e18 * bulk_chi_to_sheet_si(bz_mean_to_bulk_chi_si(np.array(v), a.cell_volume_a3),
                                           a.cell_height_a)
    out = Path(str(a.out) + ".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["omega_eV", "nk", "kgrid",
                    "Re_xxx_nm2V", "Im_xxx_nm2V", "Re_yyy_nm2V", "Im_yyy_nm2V"])
        for wi, wv in enumerate(omega):
            sx = sheet(raw[wi, 0]); sy = sheet(raw[wi, 1])
            w.writerow([f"{wv:.4f}", a.nk, a.kgrid,
                        f"{sx.real:.6e}", f"{sx.imag:.6e}", f"{sy.real:.6e}", f"{sy.imag:.6e}"])
            print(f"omega={wv:.4f} nk={a.nk}: xxx={sx:+.5e}  yyy={sy:+.5e}", flush=True)
    print(f"DONE {out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
