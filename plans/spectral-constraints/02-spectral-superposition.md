# 2. Restore direct compressed spectral superposition

## Goal

Apply U/V/W and LOS constraints by phase-shifting and combining the spectral
correlation kernels `C^f(k)` at the actual constraint locations `x_c,i`. Do not
build trilinear observation footprints or per-observation spatial correction
fields.

Each constraint carries one scalar weight `s_i`. The constrained spectrum is
`u^f(k) = u_cont^f(k) + sum_i exp(2 pi i k.x_c,i) C^f(k) n_i s_i` (`07`, Eq. 5),
i.e. the Liew (2026) vector-weight superposition (Eq. 2 of `07`) restricted to
`q_i = n_i s_i`.

## Prerequisite

Task 1 defines the observation operator, transform conventions and tests.

## Implementation

- Represent each scalar observation by its location `x_c,i`, unit direction
  `n_i` and value `d_i`. Retain the existing U-only Rust and Python entry points
  as compatibility adapters.
- For constraint `i`, form the response for component `a` from the six stored
  unique kernels (`UU, UV, UW, VV, VW, WW`) as `sum_b C^f_ab(k) n_i,b`,
  phase-shift it by `exp(2 pi i k.x_c,i)`, and scale it by the solved scalar
  weight `s_i`.
- Accumulate on compressed support; zero-pad and unroll the combined response
  before inverse-transforming it to the expanded field and cropping the output.
  Preserve the FFT normalization and signed phase convention from task 1.
- Compute the right-hand side `d_i - n_i^T u_cont(x_c,i)` using task 1's Fourier
  observation, not a spatial interpolator. Remove `ObservationFootprint`, `GridObservationNode`, and
  their constraint-specific trilinear code when no longer used.
- Correct all physically affected U/V/W components, including cross-component
  responses for a U-only observation.

## Acceptance

- Compare the spectral superposition with an independent small-grid reference
  that combines individually phase-shifted kernels, before and after the inverse
  transform. Include several observations, signed weights and mixed LOS
  directions.
- Verify that three orthogonal LOS observations at one point produce the same
  field as U, V and W observations at that point, and that `n_i = e_x` matches
  the legacy U-only path. Check that scaling `(n_i, d_i)` by `lambda` leaves the
  field unchanged.
- Demonstrate equivalence of compressed superposition plus zero-padding to
  superposition of the corresponding zero-padded truncated kernels.
- Verify on-grid and off-grid cases, periodic and aperiodic axes, and serial
  versus parallel results. Off-grid tests must use the Fourier observation
  contract rather than trilinear sampling.
- Preserve the API's unconstrained and legacy U-only workflows. Do not require
  U-only outputs to match `dev`'s V/W fields, because `dev` leaves them
  uncorrected.

## References

- `src/spectral_impulse.rs`: current compression and superposition.
- `src/constrained.rs`: residuals and corrections.
- `mannrs/Stencil.py`: observation-row conversion.

## Status

Implemented. The correction is `C^f(k) * sum_i exp(-2 pi i k.x_c,i) n_i s_i`
on the retained support: the inner sum `g(k)` is one forward FFT of the
weights placed on the grid for constraints on grid nodes, and a direct separable
phase sum for the others (the cheaper is chosen). Kernels are applied once per
mode, not per constraint. The footprint and trilinear code is removed.
Remaining for this task: nothing; the serial/parallel and FFT/direct paths are
covered in `src/constrained.rs` tests.
