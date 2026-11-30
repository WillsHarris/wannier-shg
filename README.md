# Wannier SHG

Calculate the complex second harmonic susceptibility from a Wannier90 tight binding model. The input is a `seedname_tb.dat` file containing both the Hamiltonian and position matrix. The code evaluates the full Brillouin zone and can combine separate (+M) and (-M) models into magnetization even and odd responses.

The established calculation follows the three band and mixed two band length gauge terms in Appendix C of [Xiao *et al.*](https://arxiv.org/abs/2211.04354v1), with a [documented sign correction](docs/magnetic_term_sign.md) to the final magnetic mixed term. A separate full-current response includes Fermi occupation derivatives following [Bhalla *et al.*](https://doi.org/10.1103/PhysRevB.107.165131). Its analytic band-basis implementation can now be checked against an independent Wannier-basis implementation. Cross-code validation of the full metallic response remains open.

## Run it

Tested with Python 3.9.6 and the versions in `requirements.txt`. The scripts are run from this directory; no installation step is required.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py'
python examples/make_magnetic_pair.py
python scripts/metallic_shg_spectrum.py \
  examples/data/plus_tb.dat examples/data/minus_tb.dat \
  --ef-plus 0.67 --ef-minus 0.67 --nk 16 \
  --omega-min 0.4 --omega-max 0.5 --n-omega 11 \
  --eta-intra 0.05 --eta-inter 0.05 --kbt 0.02 \
  --cell-volume-a3 236.16 --cell-height-a 18 \
  --out examples/data/demo
```

The example writes a small synthetic magnetic pair, then a CSV of complex sheet susceptibilities in nm²/V. It is a code check, not a material prediction. The `full` columns are the metallic runner's complete result. Its `frozen` and `fermi_difference` columns are diagnostics; the difference should not be added to an existing spectrum from the Appendix C runner.

## Wannier-basis check

`scripts/wannier_gauge_shg.py` evaluates the same full-current response directly in the smooth Wannier basis. It takes central differences of the density matrix and avoids constructing individual-band dipoles with explicit inverse band gaps. `scripts/compare_wannier_gauge_k.py` compares it with the analytic band-basis current kernel at selected k points and finite-difference steps. For example, after generating the synthetic models above:

```bash
python scripts/compare_wannier_gauge_k.py examples/data/plus_tb.dat \
  --kf 0.213 0.173 0 --ef 0.67 --omega 0.45 --eta 0.025 --kbt 0.02
```

`scripts/wannier_gauge_shg_spectrum.py` integrates both magnetizations and writes the complex even and odd responses. It uses an adiabatic width and requires positive electronic temperature. Its finite differences make it substantially slower than the analytic current kernel, so start with a small mesh and check the step size before a larger run. `scripts/single_model_fullcurrent_mesh.py` provides a parallel, analytic full-current sweep for one magnetization; run it separately for +M and -M before forming even and odd parts. Neither full-current result should be added to the Appendix C result, since their interband terms overlap.

For a Wannier90 model, pass its `_tb.dat` path and the Fermi energy in eV. Use `scripts/spectrum_incremental.py --help` for the established Appendix C response, or `scripts/metallic_shg_spectrum.py --help` for the metallic validation runner. Both accept paired magnetization models; `--components xxx,yyy` limits the tensor components evaluated. The cell volume and height determine the conversion to sheet units.

The core is in `scripts/wann_tb.py` (Wannier interpolation), `scripts/shg.py` (Appendix C response), `scripts/metallic_shg.py` (analytic full-current response), and `scripts/wannier_gauge_shg.py` (Wannier-basis full-current check). The spectrum scripts handle mesh integration and output; `scripts/plot_threeband_spectrum.py` also plots an Appendix C spectrum.

The Wannier basis rotations use optimized NumPy contractions. On a synthetic 56-band model, this reduced the interpolation time per k point from about 0.56 s to 0.005 s on one Mac with one BLAS thread; the calculated response agreed to floating point precision. Timings for a real model will depend on its size and hardware. Set `OPENBLAS_NUM_THREADS=1` for a reproducible single-thread benchmark.

## Scope and checks

- The Appendix C calculation includes the three band and mixed two band terms, with a full zone sum and no time reversal reduction. The final mixed term uses the sign explained in [the audit](docs/magnetic_term_sign.md). Its occupations are step functions and its broadening is constant. Spectra generated before this correction need to be recomputed.
- The metallic runner uses finite temperature occupations. Its `adiabatic` width choice matches the Appendix C complex frequency prescription in the insulating limit; `relaxation` allows separate intraband and interband widths. The scattering width is an input parameter.
- The Wannier-basis and analytic current kernels agree on a synthetic magnetic model as the finite-difference step is reduced. This checks the implementation, not k-mesh or material convergence.
- The tests check direct band sums, generalized derivatives, gauge changes, unit conversion, the insulating limit, and the metallic response on a synthetic magnetic model. The tests do not establish convergence for a particular DFT calculation.

Before using the metallic output quantitatively, compare a short run with the same inputs before and after the interpolation change, then check k-mesh, temperature, and intraband-width sensitivity for both magnetizations. An independent comparison of the complete multiband metallic response with the formulas of Hipolito *et al.* is still needed. Keep the `adiabatic` and `relaxation` width prescriptions distinct.

For a trilayer versus monolayer comparison, use matched DFT and optical settings wherever possible. Document any necessary changes to the vacuum, band count, or Wannier basis. If the trilayer needs a different exchange-correlation or vdW treatment, recalculate the monolayer comparator with that treatment too.

Wannier90 documents the [`_tb.dat` format](https://wannier90.readthedocs.io/en/stable/user_guide/wannier90/files/). For the metallic length gauge formulation and the physical nonlinear Drude terms, see [Hipolito *et al.*](https://doi.org/10.1103/PhysRevB.98.205420) and [Bhalla *et al.*](https://doi.org/10.1103/PhysRevB.107.165131).

The code is available under the [MIT License](LICENSE).
