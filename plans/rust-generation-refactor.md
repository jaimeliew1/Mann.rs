# Share generation logic across serial and parallel execution

## Goal

Remove duplicated numerical algorithms from stencil construction and turbulence
generation while preserving numerical behavior, public interfaces, and memory
lifetime. Keep the mathematics in one implementation and execution dispatch at
small internal seams.

This is a separate refactoring task, not another change to spectral compression
or constraint mathematics.

## Scope and invariants

- Preserve public Rust and Python arguments, defaults, tuple returns, errors,
  and existing serial/parallel entry points.
- Preserve random-number generation order for a given seed, normalization,
  zero-mode handling, FFT axis order, crop order, and extended-grid geometry.
- Preserve the existing sinc selection condition exactly:
  `sum(k_i * k_i) < sinc_thres / L`. Do not reinterpret its units here.
- Preserve full-spectrum versus retained-spectrum observation behavior,
  constraint matrix construction, refinement, and compression selection.
- Do not add dependencies, a general execution framework, or numerical-loop
  macros. Avoid unrelated naming and formatting changes.
- Integrate with the working tree at implementation time; do not overwrite
  concurrent changes to the constraint or compression code.

## Current duplication

- [unconstrained.rs](../src/unconstrained.rs): `stencilate`/`stencilate_par`,
  `stencilate_sinc`/`stencilate_sinc_par`,
  `partial_turbulate`/`partial_turbulate_par`, and `turbulate`/`turbulate_par`
  duplicate setup and numerical work.
- [utilities.rs](../src/utilities.rs): forward and inverse FFT helpers duplicate
  buffer allocation, handler setup, and transform order.
- [constrained.rs](../src/constrained.rs): `correction`, `observe`, and
  `generate` repeat FFT dispatch; fixed three-element results sometimes use
  temporary vectors and `next().unwrap()`.
- Extended shapes and lengths are recalculated in several generation paths.

## Execution policy

For this refactor, preserve where parallelism currently occurs.
`parallel=false` does not currently disable every Rayon operation: constraint
residuals, correction slabs, direct observations, and some supporting routines
run in parallel unconditionally. Do not silently turn this flag into a
strictly single-threaded guarantee.

Likewise, retain the current nested parallel traversal in partial generation
initially. Simplifying it to outer-slab parallelism is a separate, measured
optimization, not a prerequisite for removing duplicated mathematics.

## Implementation

### 1. Establish regression evidence

- Run the existing relevant tests before editing and record any baseline
  failures separately.
- Capture deterministic small-grid results from the pre-refactor implementation
  for serial and parallel generation, both regular and sinc-corrected.
  Serial/parallel agreement alone is insufficient: both could acquire the same
  regression after sharing an implementation.
- Use representative periodic and mixed-aperiodic grids, including odd X/Y
  sizes and supported aperiodic Z sizes. Retain the odd periodic Z rejection.

### 2. Centralize extended-grid geometry

Add private or crate-visible `StencilParams::extended_shape()` and
`extended_lengths()` helpers, used by geometry-dependent generation paths.
Keep the current rules: aperiodic X/Y use `2*N - 1`, aperiodic Z uses `2*N`,
and effective lengths preserve the original spacing.

For routines receiving an already constructed stencil, derive allocation
dimensions from its shape where appropriate; use the parameter helpers for
physical lengths. Do not introduce a second cached geometry representation.

### 3. Share stencil traversal and tensor evaluation

- Implement one private stencil-filling traversal accepting a tensor-evaluation
  closure, with a bound such as
  `F: Fn(&[f32; 3]) -> Array2<f32> + Sync`.
- Regular and sinc-corrected entry points supply the corresponding closure.
  Construct generators once outside the traversal.
- Define the slab-processing closure once and dispatch only its iteration:

```rust
let slabs = stencil.outer_iter_mut();
if parallel {
    slabs.into_par_iter().enumerate().for_each(fill_slab);
} else {
    slabs.enumerate().for_each(fill_slab);
}
```

- Keep serial and parallel public functions as compatibility wrappers. Account
  for their different existing inputs: the regular serial function accepts
  explicit dimensions and lengths, whereas its parallel counterpart accepts
  `StencilParams`. Do not apply aperiodic extension twice.

### 4. Share partial turbulence generation

- Move geometry, scale, random generation, output allocation, zero-mode clearing,
  and result extraction into one private implementation.
- Define the tensor-times-random-vector operation once. Reuse shared closures or
  small private functions at each traversal level where serial and parallel
  scheduling differ.
- Keep dispatch outside per-mode arithmetic. Ordinary iterators and Rayon
  parallel iterators implement different traits; branch at `for_each` rather
  than attempting to assign both to one iterator variable.
- Preserve the existing multiplication and scaling order. Avoid combining this
  refactor with hand-written matrix multiplication or allocation optimizations.

### 5. Centralize FFT execution and share FFT pipelines

Introduce a small crate-visible `Execution::{Serial, Parallel}` enum alongside
the FFT helpers, converting public booleans at entry points.

```rust
impl Execution {
    fn inverse(self, spectrum: &mut Array3<Complex32>) -> Array3<f32> {
        match self {
            Self::Serial => irfft3d(spectrum),
            Self::Parallel => irfft3d_par(spectrum),
        }
    }
}
```

The example shows the initial seam; add the forward equivalent and update the
generation call sites. Preserve unconditional parallel work described above.

Then consolidate each serial/parallel FFT pair into one pipeline with shared
allocations and handlers, branching only around the corresponding `ndrustfft`
calls. Retain old helper names as wrappers if needed; avoid a wrapper cycle
between `Execution` methods and those helpers.

Do not introduce a backend trait, dynamic dispatch, transform-plan cache, or
one-thread Rayon pool to emulate serial execution.

### 6. Share final synthesis and use fixed-size component arrays

- Use `[Array3<Complex32>; 3]` and `[Array3<f32>; 3]` internally where the
  number of outputs is always three.
- Build one unconstrained synthesis pipeline from shared partial generation
  and inverse transforms; keep cropping at the existing layer.
- In constrained generation, replace three-element `Vec` construction and
  iterator unwrapping with `std::array::from_fn` and array destructuring.
  Keep the existing distinction between adding an inverse correction to an
  already generated field and adding spectra before inversion.

```rust
let fields = spectra.map(|mut spectrum| execution.inverse(&mut spectrum));
let [u, v, w] = fields;
(u, v, w)
```

Consuming spectra this way releases each one after its transform. Preserve this
memory lifetime rather than retaining all input spectra until every transform
finishes. Keep public tuple returns at the external interface.

## Verification and acceptance

- Build/type-check with `cargo check` and run the existing Rust tests, starting
  with generation/FFT selectors discovered via `cargo test -- --list`.
  Run `cargo test constrained::tests` for the constrained integration path.
  Record any environment-specific Python linking requirements instead of
  changing packaging to make the refactor pass.
- Add a few focused cases in existing test locations for shared generation:
  same-seed pre-refactor reference results, serial/parallel agreement, and
  regular versus sinc-selected behavior over periodic and extended grids.
- Compare all three output shapes and values. Use existing tolerances for
  unchanged calculations; define justified absolute/relative tolerances before
  accepting FFT differences. Do not loosen constraint residual tolerances.
- Exercise forward/inverse FFT equivalence on non-cubic grids so axis-order
  regressions cannot hide behind equal dimensions.
- Retain constrained coverage for grid-aligned and off-grid observations,
  U-only and mixed directions, compressed and full support, refinement, and
  direct versus FFT superposition.
- Rebuild the Python extension with the existing Maturin workflow before running
  relevant tests in `tests/test_mannrs.py` and `tests/test_windfield.py`; an old
  installed extension does not validate the Rust changes.
- Compare release-mode build time, per-field time, and peak memory against the
  pre-refactor implementation on a non-cubic and a small-outer-axis workload,
  with identical seeds, settings, and thread counts. Investigate repeatable
  regressions before accepting scheduling or allocation changes.
- Each numerical algorithm should have one implementation; compatibility
  wrappers and short execution branches are acceptable duplication.
- Update directly affected technical documentation to explain shared execution
  and the preserved limitation of `parallel=false`, without promising strict
  serial execution or unmeasured speedups.

## Dependencies and order

Establish regression evidence first. Geometry extraction precedes shared stencil
and partial-generation implementations. FFT consolidation can proceed
independently of stencil traversal after the baseline is recorded. Final
synthesis cleanup depends on shared partial generation and FFT dispatch.
Finish with end-to-end equivalence and performance checks.

## Status

Planned only; no numerical implementation changes are part of this document.
