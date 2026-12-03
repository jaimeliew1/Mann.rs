# 2. Restore direct compressed spectral superposition

## Goal

Apply U/V/W and LOS constraints by phase-shifting and combining spectral
covariance kernels at the actual observation coordinates. Do not build
trilinear observation footprints or per-observation spatial correction fields.

## Prerequisite

Task 1 defines the observation operator, transform conventions and tests.

## Implementation

- Represent each scalar observation by its position, coefficients and target.
  Retain the existing U-only Rust and Python entry points as compatibility
  adapters.
- For observation `i`, form the response for component `a` from the spectral
  covariance components weighted by `coefficients[i][b]`, phase-shift it to
  the observation's actual position, and scale it by the solved weight.
- Accumulate on compressed support; zero-pad and unroll the combined response
  before inverse-transforming it to the expanded field and cropping the output.
  Preserve the FFT normalization and signed phase convention from task 1.
- Compute residuals using task 1's Fourier observation, not a spatial
  interpolator. Remove `ObservationFootprint`, `GridObservationNode`, and
  their constraint-specific trilinear code when no longer used.
- Correct all physically affected U/V/W components, including cross-component
  responses for a U-only observation.

## Acceptance

- Compare the spectral superposition with an independent small-grid reference
  that combines individually phase-shifted kernels, before and after the inverse
  transform. Include several observations, signed weights and mixed LOS
  coefficients.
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
