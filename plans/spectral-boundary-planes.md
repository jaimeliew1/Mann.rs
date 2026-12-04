# Correct Hermitian boundary planes and spectral normalization

## Goal

Resolve [issue #22](https://github.com/jaimeliew1/Mann.rs/issues/22): generated
half-spectra should represent real fields without discarding unintended energy
on the `kz = 0` and `kz = Nz/2` planes. Establish and verify the discrete
spectral covariance and normalization, including the corresponding constrained
field, before changing the implementation.

This is a numerical-correctness task, separate from the generation refactor in
[rust-generation-refactor.md](rust-generation-refactor.md). If both are
implemented, refresh the refactor's numerical baselines after this fix; preserving
pre-fix seeded output is not an invariant of the corrected implementation.

## Evidence and limits

- Both serial and parallel `partial_turbulate` generate independent complex
  Gaussian values across the half-spectrum and only explicitly zero the origin.
  Their returned boundary planes are not constructed as 2D Hermitian planes.
- The inverse transform performs inverse X and Y transforms followed by a Z
  complex-to-real transform. The latter discards the imaginary parts at the
  self-conjugate Z frequencies after the X/Y transforms.
- A run of [example 3](../examples/example_03_box_spectra.py) using its 20
  default seeds gave observed/theoretical UU, VV, WW ratios of approximately
  `0.906, 0.922, 0.878` at `kx = 0.19635 rad/m`. In a diagnostic only, scaling
  the projected boundary-plane contribution by `sqrt(2)` changed these to
  `1.053, 1.010, 1.106`. The Nyquist contribution was negligible in that
  particular workload. Its default Y and Z axes are extended and cropped.
- This supports a connection, but does not establish the entire deficit's
  cause, the correct normalization, or `sqrt(2)` as a complete fix. Finite box,
  sinc treatment, cropping and ensemble variation also affect that comparison.

## Scope and invariants

- Support both generation paths, all three velocity components, regular and
  sinc-corrected tensors, periodic and supported aperiodic grids, and the
  existing constrained generation paths.
- Retain the current public interfaces, shapes, zero-mean mode policy, error
  handling and grid conventions unless a separately justified change is needed.
- A correctness fix can change realizations for a given seed. Document the
  compatibility impact rather than silently claiming seeded fields are
  unchanged. Do not promise bitwise equality between FFT backends.
- No workaround that only doubles boundary amplitudes: it neither ensures
  Hermitian output nor establishes the correct cross-component covariance.
- No unrelated refactoring, dependency changes, or unmeasured performance
  claims. Coordinate with the current working tree when implementation starts.

## 1. Establish failing regression evidence

Before changing generation:

- Add a deterministic test through `Stencil::partial_turbulate` for each of U,
  V and W. On both boundary planes assert
  `F[ix, iy, iz] == conj(F[(-ix)%nx, (-iy)%ny, iz])` within a specified
  floating-point tolerance. Assert real-valued self-conjugate points and the
  existing zero-origin behavior.
- Exercise serial and parallel paths, odd/even X and Y, periodic and extended
  axes, and both regular and sinc-selected tensor generation. Keep the fixture
  nontrivial: at least one affected boundary mode must have nonzero energy.
- Independently inverse-transform and forward-transform the full extended field
  and check that its recovered boundary coefficients match the returned
  half-spectrum. Test before cropping; a cropped aperiodic field is not the full
  FFT period.
- Run the new tests against the unmodified implementation and record the
  failing command and observed mismatch. Separate unrelated baseline failures.

## 2. Derive the discrete model before implementing

Write the derivation in this plan or directly related technical documentation:

- State the Fourier transform convention, inverse normalization, angular
  wavenumber spacing and frequency-cell volume, random complex variance, and
  component covariance implied by the Mann tensor decomposition. Derive the
  scale factor for a full real grid rather than assuming that replacing
  `2 * Nx * Ny * (Nz / 2 + 1)` with `Nx * Ny * Nz` is correct.
- For each interior Z mode, define the desired covariance and its conjugate
  partner in the unstored half. For each boundary plane, define a positive
  semidefinite covariance that is consistent across the stored X/Y conjugate
  pair; define the real covariance for self-conjugate X/Y points.
- Analyze the aliasing convention at X, Y and Z Nyquist modes: `+Nyquist` and
  `-Nyquist` coincide on the grid, but their continuously sampled tensor values
  need not coincide. Specify how the covariance is constructed there and test
  odd and even axis lengths. Do not simply copy one side without justifying its
  statistical and divergence properties.
- Establish whether and where the tensor decomposition at conjugate modes
  transforms compatibly. A covariance can agree while individual decomposition
  matrices differ, so mirroring random input vectors alone may not produce
  Hermitian output.
- Specify preservation of auto- and cross-component covariance and the
  incompressibility condition for representable modes, including what can and
  cannot be guaranteed at aliased Nyquist modes. Include sinc-corrected
  decompositions in the analysis.
- Account for the deliberately zeroed origin separately. Derive expectations
  for the discrete finite grid rather than using a continuous theoretical
  spectrum as the only oracle.

If these requirements cannot be satisfied with the existing six real,
component-symmetric covariance arrays, document the limitation and decide the
smallest compatible representation before implementation; do not silently
drop imaginary cross-covariances or force an invalid tensor.

## 3. Implement boundary-plane generation

- Keep independent random inputs for interior Z modes. On the two boundary
  planes generate one joint three-component value per conjugate X/Y pair and
  assign its conjugate to the partner. Generate self-conjugate points as real
  vectors with the derived covariance.
- Preserve the origin policy and ensure the chosen covariance factor is valid
  for singular positive-semidefinite tensors as well as positive-definite ones.
  Avoid blindly applying a Cholesky routine that assumes strictly positive
  pivots.
- Apply the derived global normalization and boundary-plane treatment in both
  serial and parallel paths, without changing unrelated mode handling.
- Do not add independent random perturbations after enforcing symmetry. Avoid
  data races by assigning each pair exactly once. Make the seed and parallel
  execution behavior reproducible according to the existing interface.

## 4. Keep constrained statistics and responses consistent

- Build the constraint covariance kernels from the same **effective discrete
  covariance** used for the corrected unconstrained generation, including
  boundary-plane and Nyquist conventions. Reuse shared computation where
  practical, rather than duplicate the covariance formula.
- Verify that the retained compression window and its embedded kernels respect
  conjugate pairing where needed. A rectangular window may have asymmetric
  endpoints; define how support selection and reported compression interact
  with preserving the covariance of a real field.
- Check that the constraint matrix and field correction still use the same
  retained kernels for grid and off-grid directions. Review phase, Nyquist,
  zero-padding and Fourier observation conventions, not just the input kernels.
- Ensure scaling used for constraint solves and corrections is consistent with
  the normalized covariance. Preserve error handling for singular systems and
  the existing meaning of refinement and correlation thresholds.

## 5. Verify the fix

- The symmetry and FFT round-trip tests from step 1 must pass for both execution
  paths; serial and parallel results with the same seed must agree within
  justified numerical tolerances.
- With deterministic seeds and statistically justified tolerances, compare
  ensemble auto- and cross-covariances with the derived discrete target for:
  interior modes, paired boundary modes, self-conjugate modes, and Nyquist
  aliases. Test U, V, W and the relevant cross terms. Check divergence on the
  modes where the chosen discrete convention supports it.
- Test periodic and extended/cropped domains, non-cubic grids, odd/even X/Y,
  sinc enabled/disabled, and the supported even real-transform Z length. Compare
  normalization across at least two Z resolutions.
- Check empirical spatial variance and selected correlations against an
  independently calculated discrete covariance, accounting for finite sampling.
  Include compressed and uncompressed constrained cases, U-only and directional
  constraints, on-grid and off-grid, and existing residual/refinement tests.
  Constraint satisfaction alone does not establish correct conditional
  statistics; compare conditional mean and covariance with a small independent
  reference as well.
- Rerun example 3 with the same 20 seeds and original settings, reporting
  component ratios at low and higher frequencies before/after. Treat its
  continuous-theory curve as an integration sanity check, not the sole
  acceptance oracle; assess uncertainty with additional seeds if needed.
- Run focused Rust tests first, then the relevant existing suite. Rebuild the
  Python extension from the current source before Python/example validation;
  do not rely on an older installed binary. Record commands, seed count,
  tolerances and failures.
- Measure representative generation time and peak memory before and after;
  investigate material regressions. Document numerical changes, seeded-output
  compatibility and any remaining Nyquist limitations.

## References

- [unconstrained.rs](../src/unconstrained.rs): stencil construction, covariance,
  partial and full generation.
- [utilities.rs](../src/utilities.rs): RNG, FFTs and Fourier observations.
- [tensors.rs](../src/tensors.rs): regular and sinc-corrected decompositions.
- [constrained.rs](../src/constrained.rs),
  [constraint_system.rs](../src/constraint_system.rs), and
  [spectral_impulse.rs](../src/spectral_impulse.rs): retained covariance,
  observations and correction.
- [tests.rs](../src/tests.rs) and [test_mannrs.py](../tests/test_mannrs.py):
  existing Rust and Python test locations.

## Status

Planned only. Example 3 and the boundary-plane sensitivity experiment were run;
the model derivation, regression tests and fix remain to be done.
