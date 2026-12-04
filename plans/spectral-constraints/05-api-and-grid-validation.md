# 5. Validate public APIs and grid semantics

## Goal

Keep old U-only inputs usable, expose the direction-based observation model
clearly, and return actionable errors for unsupported or invalid inputs.

Rust-side model: the core constraint is a location `x_c,i`, a `direction` vector `n_i` and a
signed `value` `d_i` (the projection `n_i^T u(x_c,i)` of the velocity on `direction`; `07`, section 2).
`WindConstraint { coefficients, value }` becomes `{ direction, value }`. Angles,
beam sign and unit conventions are not part of the core.

Constructors (the only way to build a constraint, so `direction` is always a
finite unit vector):

- `Constraint::new(x, y, z, direction, value) -> Result<_, _>` validates and
  normalizes `direction`, and rescales `value` by the same factor.
- `Constraint::u/v/w(x, y, z, value)` use `e_x`, `e_y`, `e_z`.
- `Constraint::los_az_el(x, y, z, azimuth_rad, elevation_rad, value)` builds the
  unit vector (azimuth from `+x` toward `+y`, elevation above horizontal) and
  calls `new`.

There is no beam-sign argument. The direction stays outward from the lidar, and
the sign convention is applied to the measurement: if the lidar reports
positive radial velocity toward the instrument, pass `value = -V_los - n_i^T U_mean`.

## Prerequisites

Tasks 1-3 define the Fourier behavior and solve.

## Implementation

- Preserve the existing Rust `Constraint { x, y, z, u }` and Python
  `Constraint(x, y, z, u)` and keyword forms. (Superseded: `u`, `v`, `w` and the other
  observation fields are keyword-only, so the legacy `Constraint(x, y, z, u)` with a
  positional `u` raises a `TypeError`.) Keep the existing Python U/V/W
  and `(coefficients, value)` forms and the low-level four- and seven-column
  input formats.
- Python mirrors the Rust constructors: `Constraint.los(x, y, z, azimuth_deg,
  elevation_deg, value)` for beams (degrees, named in the argument) and
  `Constraint(x, y, z, direction=(nx, ny, nz), value=...)` for an arbitrary
  vector. Both normalize and validate; neither takes a sign argument.
- Require finite coordinates, direction and value, and a nonzero direction.
  Normalize the direction at construction. A legacy `(coefficients, value)`
  input maps to `(coefficients / |coefficients|, value / |coefficients|)`, which
  is the same constraint. Python `u/v/w` keywords given together at one point
  expand to up to three constraints with `e_x`, `e_y`, `e_z`.
- Validate compression and correlation thresholds and grid parameters before
  numerical routines. The default `corr_thres` becomes exact (`0.0`) per task 3;
  a non-zero value is opt-in and documented as an inexact constraint. Invalid inputs and singular systems must not surface as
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

- Test all supported input forms, mixed component/LOS observations, finite
  and zero-direction validation, non-unit legacy coefficients mapping to the
  expected unit direction and value, duplicates, invalid thresholds, and
  boundary/just-outside coordinates.
- Test output shapes and grid spacing for periodic and aperiodic axes,
  including odd sizes or their explicit rejection.
- The Rust-facing API must have a documented, usable integration path. The
  existing `cdylib`-only packaging limitation should be resolved if Rust
  dependency support is part of this PR, or explicitly tracked as a follow-up.

## References

- `mannrs/Stencil.py`, `src/python_interface.rs`, `src/constrained.rs`.
- `src/unconstrained.rs`, `src/utilities.rs`, `Cargo.toml`.

## Status

Implemented, with these choices:

- `WindConstraint { direction, value }` is the core type (`src/constrained.rs`),
  with `new`, `u`, `v`, `w` and `los_az_el` constructors taking
  `position: [f32; 3]`. The legacy `Constraint { x, y, z, u }` is unchanged.
- Python: `Constraint.los(...)`, `direction=` (with `coefficients=` kept as a
  synonym), finite-value validation, and `corr_thres >= 0` and
  `0 <= spectral_compression_target < 1` validated by pydantic (and again in
  Rust).
- `StencilParams::validate` and `Stencil::try_from_params` return errors instead
  of panicking; odd periodic `Nz` is rejected explicitly (odd `Nx`, `Ny`, and
  aperiodic `Nz` work). The Python classes raise `ValueError`.
- Endpoint policy: observation positions lie on `[0, (N-1) dx]` on every axis
  (periodic or not); the gap between the last node and the period is rejected.
  The half-open grid `x_i = i L / N` replaces `dev`'s inclusive `L / (N-1)`
  spacing; this is documented in `docs/usage/stencil.md`.
- Rust packaging (`crate-type = ["cdylib"]` only) is tracked as a follow-up and
  is not changed here; the Rust API is usable inside the crate only.
