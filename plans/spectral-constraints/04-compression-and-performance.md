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

## Status

Implemented, apart from the optional follow-up below. Tests cover the exclusive
compression end indices (`spectral_impulse::tests`), the lossless zero target,
that the reported compression equals the stored support, and that grid
constraints still hold at 80-90% compression
(`constrained::tests::reported_compression_matches_the_stored_support`,
`compressed_system_still_meets_grid_constraints`). The target applies to the
combined window of the six kernels (the union of their supports, each kernel
kept down to the same fraction of its own peak). The threshold is found by
bisection on slice maxima (`spectral_impulse::SliceMaxima`), so it costs one pass
per kernel and no complex copies. The achieved ratio is the smallest one at or
above the target that the discrete support sizes allow (0.508 for 0.5 and 0.801
for 0.8 on the benchmark box). An earlier version applied the target to UU only
and reached 0.336 for 0.8. Because the target is now honored, dense constraint
sets need a lower one: the Mona Lisa example (4 096 constraints on a plane) is
singular at 0.7 and uses 0.5. The default target is therefore 0.5.

Compression of each kernel on its own (fraction of the extended spectrum
discarded at the same relative threshold, box `128x64x64`, `Lx = Ly = Lz = 1000 m`,
`L = 30 m`, `gamma = 3.9`, aperiodic y and z), most to least compressible:

| relative threshold | UU | UV | VV | UW | VW | WW | union |
|---|---|---|---|---|---|---|---|
| 1e-4 | 0.750 | 0.672 | 0.618 | 0.500 | 0.492 | 0.234 | 0.234 |
| 1e-3 | 0.956 | 0.933 | 0.910 | 0.847 | 0.867 | 0.785 | 0.720 |
| 1e-2 | 0.993 | 0.990 | 0.989 | 0.982 | 0.983 | 0.983 | 0.964 |

UU is the most compressible and WW the least (VW and UW swap places with the
threshold), so WW sets the union window and therefore the achieved compression.
With `L = 60 m` the same ordering holds and every kernel compresses more (UU 0.962,
WW 0.470 and union 0.406 at 1e-4).

Details: only the six unique kernels are stored, the compression
end indices are exclusive (a qualifying last mode is no longer dropped), and no
per-constraint spatial or full-size temporary fields are built. Per
realization the correction is one FFT for constraints on grid nodes.

Measured on a 96-core machine, release build, box `128x64x64`
(`Lx = Ly = Lz = 1000 m`, `L = 30 m`, `gamma = 3.9`), U-only constraints, parallel. The table
was measured with the UU-only window (`spectral_compression_target = 0.8`, achieved 0.336); rerunning 1 000
and 5 000 grid-node constraints and 400 off-grid ones with the combined window
(achieved 0.801) gave the same build and field times and constraint errors
(1 000 grid nodes: 1.2 s build, 0.18 s per field, 2e-6 m/s). "Baseline" is the previous
commit with its default `corr_thres = 1e-4`.

| constraints | position | build [s] | field [s] | peak RSS [MB] | max constraint error [m/s] |
|---|---|---|---|---|---|
| 1 000 | grid nodes | 1.2 (baseline 1.8) | 0.2 (1.6) | 190 (3375) | 2e-5 (0.35) |
| 5 000 | grid nodes | 1.5 (9.7) | 0.2 (6.7) | 310 (3476) | 3e-5 (0.74) |
| 20 000 | grid nodes | 4.7 | 0.3 | 1 880 | 6e-5 |
| 40 000 | grid nodes | 25 (example 07) | 0.5 | 7 140 | 1e-5 |
| 400 | off grid | 1.1 (1.7) | 0.25 + 0.06 per pass (1.4) | 175 (3359) | 0.14 at 0 passes, 9e-7 at 5 |
| 900 | off grid | 1.3 | 0.3 + 0.1 per pass | 190 | 0.21 at 0 passes, 5e-6 at 5 |
| 3 600 | off grid | 1.4 (17) | 0.6 + 0.1 per pass (10.3) | 263 (3425) | 1.6, does not converge |
| 2 000 | random | 1.2 | 0.4 + 0.2 per pass | 213 | 1.9 at 0 passes, 0.2 at 5 |

Constraints between grid nodes use an interpolated lag table plus
`refinement_iterations` passes against the exact correction (see task 3). An
exact direct sum per pair (`O(N_c^2 |S_R|)`, about `6e10` mode-pairs per second)
gave 1e-5 errors but took 73 s for the 3 600 case (24 s for 2 000 random). The
baseline fields were also less reliable: its 3 600 off-grid case reached
`max|U| = 23.6 m/s` for a field with a 0.9 m/s standard deviation. Follow-up for
dense off-grid sets: evaluate the off-grid lag function exactly with a
non-uniform FFT.

Ill-posed constraint sets still give large weights: 1 500 random values within a
100 m cube (spacing well below `L`) produce `max|U| ~ 1e5 m/s` without an
error, because the matrix is numerically positive definite.
