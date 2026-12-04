# 3. Make covariance and correction consistent

## Goal

Ensure the linear system describes the same Fourier observations and kernel
responses that are used to correct the generated field.

For LOS observations the system is the scalar `N_c x N_c` system
`A_LOS s = d - N^T u_cont(x_c)` with `A_LOS = N^T A N`, i.e.
`A_LOS,ij = n_i^T C(x_c,i - x_c,j) n_j` (`07`, Eq. 4), where `A` is the Liew
(2026) influence matrix (the Hannesdóttir `xi_{alpha beta, rot}` matrix) and
`N = blkdiag(n_1, ..., n_Nc)`. The right-hand side is `d_i - n_i^T u_cont(x_c,i)`,
with `u_cont` the field actually synthesized.

## Prerequisites

Tasks 1 and 2.

## Implementation

- Construct the influence matrix from the response actually applied:
  `A_LOS,ij = n_i^T [sum_k C^f(k) n_j exp(2 pi i k.(x_c,i - x_c,j)) dk]` (`07`,
  section 4), with the same phase convention, direction contractions,
  normalization and spectral support as the correction of task 2. Use the same
  compressed kernels `C^f_R` in `A_LOS` and in the correction; this keeps the
  constraints exact for every retention ratio (`07`, section 4.1).
- Evaluate signed coordinate differences correctly. Derive and test the
  real-FFT boundary and Nyquist behavior rather than assuming a continuous
  phase shift automatically preserves every half-spectrum symmetry.
- Do not silently use a full-spectrum matrix with compressed responses.
  Default to an exact (unthresholded) solve of `A_LOS`; the Liew (2026)
  sparse-thresholded matrix `A_tau` is opt-in via `corr_thres`, and the residual
  `(A_LOS - A_tau) s` (`07`, section 4.2) must be measured and reported. A
  thresholded solve is not an exact hard solve. This changes the current
  `corr_thres` default of `0.0001` (see task 5).
- Reuse the factorization of `A_LOS` across realizations (dense LU or Cholesky by
  default, sparse LU when thresholded). Keep field-intensity scaling consistent
  with the right-hand side and kernel normalization: scaling `u_cont` by `sigma`
  scales `C` and `A_LOS` by `sigma^2` and the right-hand side by `sigma`.
- Detect invalid or singular systems and return an informative error through
  the Rust fallible path and Python `ValueError`; do not expose a Rust panic for
  duplicate or linearly dependent observations. Also detect a retained spectral
  support with too few modes for `N_c` constraints (`A_LOS` is a Gram matrix of
  the retained modes, and `C^f(k)` has rank 2 per `k`; `07`, section 4.1).

## Acceptance

- Independently evaluate each applied response at each constraint location and
  compare against the assembled `A_LOS`. Cover signed lags `x_c,i - x_c,j`,
  cross-components, off-grid coordinates and periodic/aperiodic grids.
- With `corr_thres=0`, exercise both uncompressed and compressed responses.
  For small, well-conditioned U/V/W and LOS cases, verify
  `max_i |n_i^T u(x_c,i) - d_i| <= 1e-4` for fixed finite targets, with the
  Fourier observation of task 1.
- Validate against Hannesdóttir's spatial formulation: on a small periodic grid
  with on-grid LOS constraints and compression off, compute `C(x)` by inverse FFT
  of `C^f`, evaluate Eq. (1) and (4) of `07` spatially (Hannesdóttir Eq. 9) and
  compare with the spectral result to float tolerance.
- Verify several seeds and turbulence intensities, including a zero-residual
  case. Reject duplicate or linearly dependent observations without panicking.
- Test default thresholding separately and report its observed residual; do not
  claim exact constraints where sparsification changes the solved matrix.

## References

- `src/constrained.rs`: matrix assembly, factorization and residual solve.
- `src/python_interface.rs`: conversion of Rust errors to Python exceptions.
