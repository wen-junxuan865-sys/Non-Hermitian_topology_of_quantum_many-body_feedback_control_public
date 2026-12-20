# Non-Hermitian topology of quantum many-body feedback control: numerical code

The code in this directory produces the numerical data and the figures of

> J. Wen, Z. Gong, and T. Sagawa,
> "Non-Hermitian topology of quantum many-body feedback control".

## Requirements

Python 3 with NumPy, SciPy, Matplotlib and mpmath:

    pip install -r requirements.txt

PyTorch is needed only by `half_filling_spectra.py` and
`half_filling_wall_sectors.py`. These two scripts run on a CUDA GPU by
default; `--device cpu` runs them on the CPU.

The code was run with Python 3.13 and 3.14, NumPy 2.4 and 2.5, SciPy 1.17
and 1.18, Matplotlib 3.10 and 3.11, mpmath 1.4, and PyTorch 2.11 with
CUDA 12.6.

## Usage

Run the scripts from this directory, for example

    python n2_finite_barrier.py

Data are written to `data/` and figures to `figures/`. A script that
draws figures first computes and checks their data; with `--plot-only` it
redraws the figures from the data saved by an earlier run.
`python <script> --help` describes the calculation and lists the options.
The default parameters are those of the paper.

On a single GPU, `half_filling_spectra.py` takes a few minutes and
`half_filling_wall_sectors.py` about ten minutes. Each of the other
scripts runs on a laptop CPU within ten minutes, most of them within a
few seconds to three minutes.

## Figures

| Figure | Content | Script | Output in `figures/` |
|---|---|---|---|
| 2 | Two particles: periodic spectra under flux insertion and open-boundary spectra, finite barriers | `n2_finite_barrier.py` | `n2_finite_spectra_flux.pdf` |
| 3 | Two particles: pair loops of the s = 2 protocol | `n2_pair_mode.py` | `n2_pair_loops_manuscript.pdf` |
| 4 | Two particles: skin effect | `n2_skin.py` | `n2_skin_effect_manuscript.pdf` |
| 7 | Near half filling: full spectra for hard walls and V/J = 20, and hard-wall flux sweep | `half_filling_spectra.py` | `half_filled_comparison.pdf` |
| 8 | Near half filling: flux scans of the two-excess-hole sector | `half_filling_two_hole_flux.py` | `two_hole_flux.pdf` |
| 9 | Near half filling: three highest wall-count sectors over one flux cycle | `half_filling_wall_sectors.py` | `hardwall_top3_L20_L24.pdf`, page 2 |
| 10 | Near half filling: skin effect | `half_filling_skin.py` | `half_filled_skin.pdf` |
| 11 | Two particles: close-pair weights of right and left eigenvectors | `n2_finite_barrier.py` | `n2_finite_chi_right_left.pdf` |
| 12 | Two particles: hard-wall spectra | `n2_hardwall_spectra.py` | `n2_hardwall_spectra.pdf` |
| 13 | Two particles: localization of the pair mode | `n2_pair_mode.py` | `n2_pair_localization_manuscript.pdf` |
| 14 | Two particles: pair modes on finite rings and determinant winding | `n2_finite_ring.py` | `n2_finite_flux_manuscript.pdf` |
| 15 | Two particles: point-gap transitions of the close-pair blocks | `n2_transitions.py` | `n2_transition_manuscript.pdf` |
| 16 | Near half filling: point-gap transitions of the hard-wall sectors | `half_filling_transitions.py` | `half_filled_phase_transitions.pdf` |

Figures 1, 5 and 6 are schematic drawings.

## Further numerical results

| Result | Script | Output in `data/` |
|---|---|---|
| Eigenvalue condition numbers of the periodic two-particle matrices (caption of Fig. 2) | `n2_finite_barrier.py` | `n2_finite_diagnostics.json` |
| Open-boundary two-particle spectra and profiles recomputed with 50, 100 and 200 digits, and the eigenvalue condition numbers of the open-boundary matrices (captions of Figs. 2 and 4) | `n2_obc_precision.py` | `n2_obc_precision.json`, `n2_obc_condition.json`, `n2_obc_profiles.json` |
| Full-channel determinant windings about ξ = −0.2 on 128 and 256 flux intervals (caption of Fig. 7) | `half_filling_winding.py` | `half_filling_winding.json` |
| Eigenvalue condition numbers of the open-boundary spectrum (caption of Fig. 10) | `half_filling_skin.py` | `half_filled_skin_summary.json` |
| Critical values of Jτ of the point-gap transitions (Figs. 15 and 16) | `n2_transitions.py`, `half_filling_transitions.py` | `n2_transition_diagnostics.json`, `half_filled_phase_validation.json` |
| Phase winding of det[T_2(φ) + 0.3] for the full two-particle matrix at L = 15 and V/J = 1000 | `n2_finite_ring.py` | `n2_finite_flux_diagnostics.json` |

`n2_obc_precision.py` compares its results with the data saved by
`n2_finite_barrier.py` (task `precision`) and by `n2_skin.py` (task
`profiles`); run those two scripts first.

## Modules

| File | Content |
|---|---|
| `n2_channel.py` | Configuration matrix T_2(φ) of the two-particle feedback channel for the protocols s = 0, 1, 2, with periodic or open boundaries |
| `n2_hardwall.py` | Hard-wall limit of the two-particle channel: Bloch matrices X_s(k) and close-pair blocks A_s(k) |
| `half_filling_core.py` | Configuration matrix T_N(φ) of N fermions from Slater determinants (NumPy or PyTorch), hard-wall invariant sector, spectral diagnostics |
| `half_filling_checks.py` | Independent small-system checks of `half_filling_core.py`; run by `half_filling_spectra.py` and also directly, `python half_filling_checks.py --backend numpy` |
| `half_filling_flux.py` | Flux dependence of the full hard-wall spectrum |
| `half_filling_two_hole.py` | Exact reduction of the two-excess-hole sector |
| `figure_style.py` | Fonts and plot style of the figures |
