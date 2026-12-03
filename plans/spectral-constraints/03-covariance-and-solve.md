# 3. Make covariance and correction consistent

## Goal

Ensure the linear system describes the same Fourier observations and kernel
responses that are used to correct the generated field.

## Prerequisites

Tasks 1 and 2.

## Implementation

- Construct the observation matrix from the response actually applied:
  `A[i,j] = H_i(response_j)`, with the same phase convention, coefficient
  combinations, normalization and spectral support as the correction.
- Evaluate signed coordinate differences correctly. Derive and test the
  real-FFT boundary and Nyquist behavior rather than assuming a continuous
  phase shift automatically preserves every half-spectrum symmetry.
- Do not silently use a full-spectrum matrix with compressed responses. If an
  approximate or thresholded matrix is retained, make the resulting constraint
  error explicit and measured; a thresholded solve is not an exact hard solve.
- Reuse the factorization across realizations. Keep field-intensity scaling
  consistent with the residual and covariance normalization.
- Detect invalid or singular systems and return an informative error through
  the Rust fallible path and Python `ValueError`; do not expose a Rust panic for
  duplicate or linearly dependent observations.

## Acceptance

- Independently evaluate each applied response at each observation and compare
  against the assembled matrix. Cover signed lags, cross-components, off-grid
  coordinates and periodic/aperiodic grids.
- With `corr_thres=0`, exercise both uncompressed and compressed responses.
  For small, well-conditioned U/V/W and LOS cases, verify the maximum absolute
  Fourier-observation residual is at most `1e-4` for fixed finite targets.
- Verify several seeds and turbulence intensities, including a zero-residual
  case. Reject duplicate or linearly dependent observations without panicking.
- Test default thresholding separately and report its observed residual; do not
  claim exact constraints where sparsification changes the solved matrix.

## References

- `src/constrained.rs`: matrix assembly, factorization and residual solve.
- `src/python_interface.rs`: conversion of Rust errors to Python exceptions.
