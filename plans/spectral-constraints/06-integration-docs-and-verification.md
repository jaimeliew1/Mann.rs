# 6. Verify, document and benchmark the finished PR

## Goal

Demonstrate the intended spectral method end to end and explain its behavior
and limitations without presenting trilinear sampling as Fourier validation.

## Prerequisites

Tasks 1-5, including their focused regression tests.

## Implementation

- Update the LiDAR example and documentation to explain the beam direction,
  `value` `d_i` as the signed LOS projection, mean-wind subtraction
  (`d_i = V_LOS,i - n_i^T U_mean`), the lidar-to-box coordinates, Fourier
  observation semantics, bounds, and the difference between the requested and
  achieved compression.
- Rewrite the example to use `Constraint.los(azimuth_deg, elevation_deg, value)`
  (task 5) instead of its hand-written `beam_vectors` and per-gate
  coefficients. Drop the `LOS_SIGN` flip of the beam vector. State that
  the sign convention for positive radial velocity is applied to the measured
  value, since the direction always points outward from the lidar.
- Report LOS fit using the same Fourier observation operator, including the
  full extended field for aperiodic cases. A grid-node example may sample its
  grid directly, but an off-grid example must not use trilinear interpolation
  as proof of the Fourier constraint.
- Document that a LOS constraint fixes only the beam projection `n_i^T u`, not `U`, `V`,
  `W` individually, so off-axis beams add more information than streamwise ones
  (Hannesdóttir 2026). Link `07-los-constraint-mathematics.md`.
- Add an optional plan item (not implemented in this PR) for probe-volume
  averaging as a per-constraint spectral weighting (`07`, section 8).
- Explain the accuracy implications of compression and correlation
  thresholding. Remove unsupported claims of universally negligible error.
- Run Rust tests and Python tests against a freshly built extension; verify
  which extension was imported. Run the LiDAR example and capture its fit.
- Record representative build/per-realization timings, peak memory, achieved
  compression and maximum observation error. Include enough parameters and
  thread settings for another contributor to reproduce the measurements.

## Acceptance

- Rust and Python tests pass against the actual PR build, including the
  Fourier-reference, compression, error-handling and compatibility cases from
  prior tasks.
- The sample LiDAR example runs and reports its numerical fit. Include at
  least one tested off-grid LOS case evaluated with the intended operator.
- Document any remaining limitations, statistical-validation gaps and
  performance regressions; do not equate passing tests with full scientific
  validation.
- Keep independent `dev` concerns, such as Rust packaging or broader FFT
  changes, as explicit follow-ups unless required for the PR's promised API.

## References

- `plans/spectral-constraints/07-los-constraint-mathematics.md`.
- `examples/example_06_lidar_los_constraints.py`, `examples/lidar_los_sample.csv`.
- `docs/usage/stencil.md`, `tests/test_mannrs.py`, `src/tests.rs`.

## Status

Implemented.

- Example 06 ([`example_06_lidar_los_constraints.py`](../../examples/example_06_lidar_los_constraints.py))
  uses `Constraint.los` (with the new `Constraint.los_direction` for gate
  positions and the mean-wind projection), has no `LOS_SIGN` and no argparse,
  states that the velocity is positive away from the lidar, and reports the fit
  both by sampling the grid (its gates are on grid nodes, RMSE 1.6e-7 m/s) and with
  `StencilInstance.constraint_errors`, which uses the Fourier observation
  (largest error 4e-7 m/s). Examples 00-05 and 07 were tidied (docstrings,
  `Run:` lines, no stale sparsity output, default compression target, constraint
  errors printed, `examples/output.npz` ignored by git).
- An off-grid LOS scan is tested with the intended operator in
  `tests/test_mannrs.py::test_off_grid_los_scan_is_met_by_the_fourier_observation`
  (6 gates between grid nodes, default settings, `fourier_evaluate` reference;
  the error is 0.13 m/s without refinement and 3e-6 m/s with the default 5 passes).
- `docs/usage/stencil.md` covers the beam direction, the signed LOS value, mean
  wind subtraction, that a LOS constraint fixes only the beam projection, the
  observation domain, exactness and cost, and requested versus achieved
  compression. No claim of universally negligible error remains.
- Verification: `cargo test --release` (38 tests), `pytest tests` (61 tests) and
  examples 00-07 and the constrained TOML through the `mannrs` CLI all ran
  against a fresh `maturin develop --release`; `mannrs.mannrs` was imported from
  `mannrs/mannrs.cpython-312-x86_64-linux-gnu.so` in the repository.
- Timings (96-core machine, release build, default thread count; wall time and peak RSS
  of the whole script): example 04 3.0 s / 250 MB, 05 1.8 s / 300 MB, 06 0.6 s /
  90 MB, 07 (20 000 constraints) 6.5 s / 1.97 GB, of which the stencil build is
  5.1 s and each new box 0.26 s. The benchmark table in
  `04-compression-and-performance.md` lists the other workloads and the
  parameters needed to reproduce them.

Remaining limitations and follow-ups:

- Probe-volume averaging as a per-constraint spectral weighting (`07`, section 8)
  is not implemented.
- Constraints between grid nodes that are dense relative to `L` converge slowly
  or not at all with the interpolated matrix; a non-uniform FFT would evaluate
  the off-grid lag function exactly.
- Ill-posed constraint sets (spacing far below `L`, such as 1 500 random values
  in a 100 m cube) still give very large fields; this is separate from the
  constraint solve.
- The dense matrix needs about 8 bytes per entry (40 000 constraints take about
  7 GB), and a positive `corr_thres` is rarely cheaper.
- The statistical properties of the constrained fields (spectra and
  conditional variance against the theoretical conditional field) were not
  validated, only the constraint fit, finiteness and plausible standard
  deviations.
- The Rust API is not usable from other crates (`crate-type = ["cdylib"]` only).
