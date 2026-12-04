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

Implemented.

### Discrete model

- Convention: `irfft3d` is the unnormalized-forward, `1 / N` inverse transform
  (`N = nx ny nz` of the extended grid), `u(x) = 1/N sum_k H(k) exp(i k.x)` over
  the full spectrum, with `H(-k) = conj H(k)` for a real field. Angular wavenumber
  spacing `2 pi / L_i`, cell volume `dK = (2 pi)^3 / V`. Target: `E[H(k) H(k)^H] =
  s^2 Phi(k)` with `sum_k Phi(k) dK` the variance, so `s = N sqrt(ae dK)`.
  `D D^T = Phi` for the stencil decomposition `D` (real), and `n` is circular
  complex Gaussian with `E[n n^H] = I`, `E[n n^T] = 0`.
- Interior `kz` modes: `F = s D n` and the implicit conjugate partner give
  `E[F F^H] = s^2 Phi` and pair variance `2 Phi dK`. The previous scale
  `2 nx ny (nz/2 + 1)` exceeded `N` by `(nz + 2) / nz`.
- Boundary planes (`kz = 0`, `kz = nz/2`): the c2r transform keeps only
  `(F(k) + conj F(-k)) / 2` of independent values, covariance `s^2 (Phi(k) +
  Phi(-k)) / 4`, half the target. Generation now stores `F'(k) = (F(k) + conj
  F(-k)) / sqrt(2)`: Hermitian, covariance `(Phi(k) + Phi(-k)) / 2`, zero
  pseudo-covariance. The Mann and sinc-corrected tensors are even in `k`, so this
  is `Phi(k)` except at aliases. Self-conjugate points become `sqrt(2) Re F`, real
  with covariance `Phi`. No factorization, so singular `Phi` is fine; the random
  draws and their order are unchanged.
- Nyquist aliases: `+-k_Nyquist` are one grid mode, but the stencil stores the
  tensor at `-k_Nyquist` only. On the boundary planes an x or y Nyquist point and
  its partner hold different tensors; their covariance is the average, which is
  PSD, conjugate-consistent and equal to what `irfft3d` makes of a real covariance
  spectrum. Interior Nyquist modes keep the existing convention (the stored half
  defines the pair). Divergence vanishes for `k.D(k) = 0` pairs; at aliases (x, y
  or z Nyquist) it is not representable and not guaranteed.
- Origin: zero (zero-mean policy). The sinc-corrected tensor is nonzero at `k =
  0`, so the constraint kernels now zero it too (`retained_spectrum`); otherwise
  corrections used a mean-mode variance that generated fields lack (0.8-2 % of
  the UU kernel variance in the examples).
- Constrained kernels: `irfft3d` of the real covariance planes already applies the
  boundary-plane average above, so with the origin removed the kernels are the
  covariance of the generated field (scale cancels in the solve). An asymmetric
  compression window keeps only the Hermitian part of unpaired boundary modes in
  both `A` and the correction, which stays consistent and PSD; that is part of the
  compression approximation.

### Evidence

- Before the fix (`cargo test --release discrete_spectrum`): boundary planes not
  Hermitian (`(6, 4, 5) plane 0 at (0, 1): -20.10-60.96i vs -19.36-33.91i`), FFT
  round trip lost the Nyquist plane imaginary part, interior UU ratio
  `1.48 +- 0.04` (expected `(10/8)^2`), spatial covariance at lag `(1, 0, 0)`
  `0.161` vs `0.208`; the divergence check passed.
- After: `tests.rs::discrete_spectrum` checks Hermitian planes, serial/parallel
  agreement, the FFT round trip, divergence, and per-class ensemble covariance
  (interior, boundary pair, Nyquist alias, self-conjugate; all six component
  pairs; 800 seeds; `|ratio - 1| < 5 se + 0.01`) on periodic and extended grids
  with odd/even x and y, sinc on and off, `nz = 6, 8`; and the spatial covariance
  at three lags against `irfft3d` of the kernel (100 seeds). Auto ratios are
  within ~2 se of 1. A constrained test (U, V, W and LOS constraints on nodes,
  sinc, no compression) matches dense Gaussian conditioning: the response to the
  constraint values exactly (`1e-3`) and the conditional covariance over 400
  seeds. It fails if either the generator fix or the kernel origin change is
  reverted. Off-grid and compressed constraints rely on the existing residual and
  refinement tests, as their conditional statistics are approximate by design.
- The generation reference checksums were refreshed (seeded output changed). 47
  Rust tests (debug and release) and 63 Python tests pass after
  `maturin develop --release`.
- Example 3 (20 seeds, original settings), observed / theory UU, VV, WW, UW:
  `k = 0.196`: before `0.906, 0.922, 0.878, 0.915`, after `1.021, 0.980, 1.072,
  1.074` (se 0.06-0.11); with 80 seeds `1.033, 1.048, 1.040, 1.056` (se
  0.03-0.05). `k = 0.785`: `1.007, 1.012, 0.931, 0.970` -> `1.023, 1.004, 0.980,
  1.012`. The roll-off at high `k` (`k = 12.6`: about `0.6, 0.82, 0.82, 0.52`) is
  unchanged apart from the `nz / (nz + 2)` scale and comes from the grid.
- Release timings (median of three fields, peak RSS, HEAD build vs fix):
  `noncubic` 2048x64x32 serial 2.22 -> 2.23 s, parallel 1.14 -> 1.17 s, 1.06 /
  1.04 GB unchanged; `smallouter` 8x512x256 serial 0.41 -> 0.43 s, parallel
  0.23 -> 0.24 s, 0.35 / 0.29 GB unchanged. Seeded output changes; the U
  variance of the flat `noncubic` box rose from 12.96 to 17.37 because much of
  its energy is on the `kz = 0` plane.
