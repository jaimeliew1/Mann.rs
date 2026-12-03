# 5. Validate public APIs and grid semantics

## Goal

Keep old U-only inputs usable, expose the multicomponent observation model
clearly, and return actionable errors for unsupported or invalid inputs.

## Prerequisites

Tasks 1-3 define the Fourier behavior and solve.

## Implementation

- Preserve the existing Rust `Constraint { x, y, z, u }` and Python
  `Constraint(x, y, z, u)` and keyword forms. Keep the existing Python U/V/W
  and `(coefficients, value)` forms and the low-level four- and seven-column
  input formats.
- Require finite coordinates, coefficients and targets, and a nonzero
  coefficient vector. General linear coefficients are not required to be
  normalized.
- Validate compression and correlation thresholds and grid parameters before
  numerical routines. Invalid inputs and singular systems must not surface as
  Rust panics or success-shaped results.
- Specify the physical observation domain independently of trilinear
  interpolation. Decide and document the endpoint policy, especially the
  region between the final grid node and the period boundary; do not silently
  accept periodic wrapping or change bounds.
- Verify the changed half-open FFT grid convention and aperiodic extension
  against the intended physical meaning of lengths. Document the compatibility
  impact of changing from the `dev` inclusive coordinate convention.
- For odd periodic `Nz`, either support the actual inverse-transform length or
  reject it explicitly with a useful error; never allow the existing slice
  panic. Avoid expanding the PR into unrelated FFT rewrites.

## Acceptance

- Test all supported input forms, mixed component/linear observations, finite
  and zero-coefficient validation, duplicates, invalid thresholds, and
  boundary/just-outside coordinates.
- Test output shapes and grid spacing for periodic and aperiodic axes,
  including odd sizes or their explicit rejection.
- The Rust-facing API must have a documented, usable integration path. The
  existing `cdylib`-only packaging limitation should be resolved if Rust
  dependency support is part of this PR, or explicitly tracked as a follow-up.

## References

- `mannrs/Stencil.py`, `src/python_interface.rs`, `src/constrained.rs`.
- `src/unconstrained.rs`, `src/utilities.rs`, `Cargo.toml`.
