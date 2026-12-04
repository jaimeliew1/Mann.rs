# 4. Recover compression and performance

## Goal

Keep the spectral-superposition approach efficient for both legacy U-only and
LOS observations without sacrificing task 3's numerical contract. LOS reduces
the system to `A_LOS` of size `N_c x N_c` (against `3N_c x 3N_c` for full-vector
constraints, about 9x fewer entries); the kernel work per constraint,
`C^f n_i s_i` over the retained support `S_R`, is unchanged (`07`, sections 3
and 5).

## Prerequisites

Tasks 1-3 establish the correct reference behavior.

## Implementation

- Fix compression slice bounds: a last qualifying index must be included in an
  exclusive-end slice. Verify rolled coordinates, zero-padding and unrolling.
- Define and document how the requested compression target relates to the
  achieved ratio. Account for discrete support sizes and multicomponent
  envelopes; expose the actual retained fraction rather than implying the
  target is guaranteed.
- Keep the Liew (2026) retention ratio `R = R_ret / R_full` as the compression
  parameter and apply it identically to the kernels `C^f_R` used by `A_LOS` and
  by the correction (`07`, section 4.1).
- Avoid calculating or storing all nine full covariance spectra when only the
  six unique components (`UU, UV, UW, VV, VW, WW`) are needed. Reuse symmetric
  components where mathematically valid,
  including the required signed-lag and real-FFT conventions.
- Avoid allocating full 3D frequency meshes and per-observation full-size
  temporary responses where practical. Reuse each observation's direct
  spectral phase across output components. Consider separable one-dimensional
  phases and frequency-wise accumulation.
- Per realization the cost should be `O(N_c |S_R|)` for the correction plus one
  inverse FFT. For off-grid LOS constraints, the right-hand side
  `n_i^T u_cont(x_c,i)` costs `O(N_c N_g)`; use separable 1-D phases and avoid a
  second field synthesis. The solve is `O(N_c^2)` per realization with the stored
  factorization of `A_LOS`.
- Stream or otherwise limit temporary spectra; do not materialize one spatial
  correction volume per observation. Do not trade away the V/W responses that
  are physically required for U-only observations.

## Acceptance

- Test that compression retains all selected boundary modes, that target zero
  is lossless, and that reported compression matches actual stored support.
- Compare compressed and uncompressed responses and constraint residuals with
  explicit numerical tolerances; retain task 3's well-conditioned `1e-4`
  residual checks when sparsification is disabled.
- Benchmark build time, per-field time, peak RSS and achieved compression for
  U-only and LOS (including a many-gate scan such as the sample lidar CSV), one and many observations, on-grid and off-grid, serial and
  parallel. Record workloads and environment; compare both local `dev` and the
  PR baseline, noting that `dev` does not correct V/W.
- Investigate material regressions before merge. Do not claim a target speedup
  or memory budget without measuring representative workloads.

## References

- `src/spectral_impulse.rs`: compression bounds and superposition.
- `src/constrained.rs`: covariance-spectrum construction.
- `docs/usage/stencil.md`: representative batch workload.
