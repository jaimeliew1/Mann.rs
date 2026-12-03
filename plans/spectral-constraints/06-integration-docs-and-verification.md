# 6. Verify, document and benchmark the finished PR

## Goal

Demonstrate the intended spectral method end to end and explain its behavior
and limitations without presenting trilinear sampling as Fourier validation.

## Prerequisites

Tasks 1-5, including their focused regression tests.

## Implementation

- Update the LiDAR example and documentation to explain coefficients, target
  sign, mean-wind subtraction, Fourier observation semantics, bounds, and the
  difference between the requested and achieved compression.
- Report LOS fit using the same Fourier observation operator, including the
  full extended field for aperiodic cases. A grid-node example may sample its
  grid directly, but an off-grid example must not use trilinear interpolation
  as proof of the Fourier constraint.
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

- `examples/example_06_lidar_los_constraints.py`, `examples/lidar_los_sample.csv`.
- `docs/usage/stencil.md`, `tests/test_mannrs.py`, `src/tests.rs`.
