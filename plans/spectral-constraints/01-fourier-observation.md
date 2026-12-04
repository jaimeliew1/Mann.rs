# 1. Define and verify Fourier observations

## Goal

Define an observation as the continuous Fourier reconstruction of the
generated periodic or extended field, not as trilinear interpolation of the
returned grid. This is the numerical contract for the remaining tasks.

The observation is Hannesdóttir (2026)'s LOS constraint expressed in the
spectral method of Liew (2023, 2026): a projection of the velocity vector onto
a unit direction, evaluated in the frequency domain. Notation in all plans
follows `07-los-constraint-mathematics.md`: constraint `i` of `N_c` has
location `x_c,i`, unit direction `n_i` and value `d_i`; `u_cont` is the
unconstrained field, `C^f(k)` the six correlation-tensor kernels, `s_i` the
scalar weight and `A_LOS = N^T A N` the influence matrix.

## Scope

- Document the FFT normalization, frequency units and phase sign used by
  `src/utilities.rs` and `src/unconstrained.rs`.
- Define the scalar observation at `x_c,i` with unit direction `n_i` as
  `n_i^T u(x_c,i) = n_i,x U(x_c,i) + n_i,y V(x_c,i) + n_i,z W(x_c,i)` and the
  constraint as `n_i^T u(x_c,i) = d_i` (`07`, section 2). A LOS gate has `n_i` =
  the outward beam vector, with the radial-velocity sign convention applied to
  the value: `d_i = V_LOS,i - n_i^T U_mean`. U, V and W point constraints are
  the special cases `n_i` = `e_x`, `e_y`, `e_z`. The direction is normalized (and
  a zero vector rejected) when the constraint is constructed, so `d_i` is always
  the signed projection on a unit direction.
- Define the Fourier observation of the synthesized spectrum as
  `n_i^T u_cont(x_c,i) = sum_k exp(-2 pi i k.x_c,i) n_i^T u_cont^f(k) dk`
  (`07`, section 4). Treat it as an operator with a per-constraint spectral
  factor (the phase for a point measurement). Keep that factor separate so that
  probe-volume weighting `w_hat(k.n_i)` (`07`, section 8) can be added later without
  changing the solve or superposition. Task 1 fixes the sign of the exponent
  against the code's inverse transform; Liew (2026) Eq. 6 uses `+2 pi i k.x_c,i`
  for the correction.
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
- Include U, V, W and a non-axis-aligned LOS observation (unit `n_i` with all
  three components non-zero, including an elevated beam). Do not validate
  off-grid Fourier observations with `RegularGridInterpolator`.

## References

- `src/unconstrained.rs`: `partial_turbulate`, `turbulate`, grid dimensions.
- `src/utilities.rs`: FFT helpers and frequency grids.
- `src/constrained.rs`: current field sampling.
