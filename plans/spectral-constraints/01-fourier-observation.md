# 1. Define and verify Fourier observations

## Goal

Define an observation as the continuous Fourier reconstruction of the
generated periodic or extended field, not as trilinear interpolation of the
returned grid. This is the numerical contract for the remaining tasks.

## Scope

- Document the FFT normalization, frequency units and phase sign used by
  `src/utilities.rs` and `src/unconstrained.rs`.
- Define the scalar observation at position `r` as
  `H(u) = cu * U(r) + cv * V(r) + cw * W(r)`. Coefficients need not be unit
  length; LOS beam direction and sign are supplied by the caller.
- Implement or reuse a Fourier evaluator for the actual synthesized field.
  Avoid generating the random field a second time. Account for the fact that
  the code synthesizes real fields from a half spectrum.
- For aperiodic axes, evaluate against the full extended field before cropping;
  the cropped output alone does not generally contain enough information to
  reconstruct the extended Fourier series.
- Derive and document treatment of zero-frequency, Nyquist and Hermitian
  boundary modes. Verify that sampling the synthesized spectrum agrees with
  the real field actually produced by the inverse transform; do not assume
  arbitrary half-spectrum inputs already satisfy the necessary symmetry.
- Preserve the existing unconstrained field for the same parameters and seed.

## Acceptance

- On a small deterministic grid, compare the evaluator with an independent
  direct-DFT reference at grid points and several genuinely off-grid points,
  including a case that differs measurably from trilinear interpolation.
- Cover signed modes, even and odd transform lengths where supported, Nyquist
  modes, and periodic and aperiodic axes. At grid points, agree with the
  generated real array to `1e-5` absolute error for controlled test inputs.
- Include U, V, W and a non-axis-aligned LOS observation. Do not validate
  off-grid Fourier observations with `RegularGridInterpolator`.

## References

- `src/unconstrained.rs`: `partial_turbulate`, `turbulate`, grid dimensions.
- `src/utilities.rs`: FFT helpers and frequency grids.
- `src/constrained.rs`: current field sampling.
