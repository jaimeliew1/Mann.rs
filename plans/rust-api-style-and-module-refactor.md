# Rust API naming and module organization

## Goal

Improve the Rust code's naming, public API clarity, module cohesion, and
documentation while preserving the turbulence algorithms and numerical
behavior. Remove dead code and use idiomatic Rust naming consistently.

This is a source-organization and API refactor, not a change to the Mann model,
the constraint mathematics, spectral compression, or Python user experience.

## Scope and invariants

- Preserve generated fields, spectra, constraint residuals, normalization,
  random-number generation and seed behavior, FFT ordering, extended-grid
  geometry, compression selection, and serial/parallel results.
- Keep the Python API, including its established constructor arguments,
  keyword names, return values, and error behavior, unchanged. Adapt the
  binding layer to the Rust names.
- Use `snake_case` for Rust modules, functions, methods, variables, and fields.
  Keep Rust types in `UpperCamelCase` and constants in `SCREAMING_SNAKE_CASE`.
  Remove crate-wide naming allowances once conversion is complete.
- Do not add dependencies, a general framework, or abstractions that have no
  current use. In particular, do not introduce a turbulence-generation trait
  solely to resolve the overloaded `turbulate` name.
- Treat the Rust API changes in this plan as potentially breaking. Use a
  deprecated compatibility wrapper only if required by the release policy;
  document any retained wrapper and keep new code on the canonical API.
- Preserve the existing working tree and integrate concurrent changes rather
  than overwriting them.

## Target public Rust API

### Stencil configuration

Keep configuration and computed stencil state as separate concepts: the
configuration describes inputs, while `Stencil` owns expensive precomputed
data. The two types are not redundant, but their current relationship is
unclear because the configuration is assembled inside a long positional
constructor and exposed through the public, mutable field `Stencil.p`.

- Rename `StencilParams` to `StencilConfig`.
- Use descriptive grouped fields:
  - `length_scale: f32`
  - `gamma: f32`
  - `box_lengths: [f32; 3]`
  - `grid_shape: [usize; 3]`
  - `aperiodic_axes: [bool; 3]`
- Make `StencilConfig` the input to the canonical fallible constructor:
  `Stencil::try_new(config, sinc_threshold, execution)`.
- Make the stored configuration private and expose read-only accessors only
  where callers need it. Do not permit callers to mutate parameters after the
  stencil has been built.
- Use `Execution::{Serial, Parallel}` in the Rust API. Convert the Python
  `parallel` boolean at the binding boundary.
- Keep one canonical fallible constructor. Retain a deprecated
  panic-on-invalid-input wrapper only if required for Rust API compatibility.

Implementation starts in [unconstrained.rs](../src/unconstrained.rs), with
callers in [constrained.rs](../src/constrained.rs),
[constraint_system.rs](../src/constraint_system.rs),
[python_interface.rs](../src/python_interface.rs), and
[tests.rs](../src/tests.rs).

### Constraint model

Use one Rust constraint type for scalar projections in any direction:

- Rename `WindConstraint` to `Constraint`.
- Store `position: [f32; 3]`, `direction: [f32; 3]`, and `value: f32`.
- Preserve normalization and validation behavior.
- Keep convenient constructors for the three velocity components and
  line-of-sight observations. Name and document angle units explicitly.
- Remove the old U-only `Constraint` struct and adapt its tests and call sites
  to the general type.

The Python `Constraint` remains its existing Python-facing class and retains
its accepted forms, including component shorthand and line-of-sight helpers.
Its conversion code should create the single Rust `Constraint` type.

## Naming conventions and proposed names

Use full names for public concepts and names that reveal a helper's operation.
Keep conventional mathematical symbols in equations and comments; avoid using
them as unexplained Rust identifiers.

| Current name | Proposed name |
|---|---|
| `stencilate` | `build_spectral_stencil` |
| `partial_turbulate` | `generate_velocity_spectra` |
| private `turbulate` helper | `generate_velocity_fields` |
| `decompose_stencil` | `compute_spectral_covariances` |
| `retained_spectrum` | `build_retained_spectrum` |
| `Phases` | `ObservationPhases` |
| `CompressionIndices` | `SpectralWindow` |
| `SliceMaxima` | `KernelSliceMaxima` |
| `sinc_thres` | `sinc_threshold` |
| `corr_thres` | `correlation_threshold` |

Use a descriptive Rust generation method such as `generate_turbulence`.
Python-facing methods such as `.turbulence()` remain unchanged. Review other
short local names (`Nx`, `U_f`, `K`, and similar) and convert them to clear
snake_case names (`grid_x`, `u_spectrum`, `wave_vector`) where that improves
readability. Preserve standard scientific component names where they are
already clear, such as `uu`, `uw`, `gamma`, and `ae` in mathematical contexts.

Rename the nested uppercase `Tensors` module to lowercase `tensors`. Prefer
model-identifying type names such as `IsotropicTensor`, `MannTensor`, and
`SincCorrectedMannTensor`. Rename `TensorGenerator` to `SpectralTensor` if the
resulting trait name accurately describes the shared tensor/decomposition
interface. Keep the trait: the isotropic, sheared, and sinc-corrected models
already implement the same behavior.

## Module organization

Organize by responsibility, not by line count. Keep modules private unless
they intentionally form part of the crate's public API. The target layout is:

- `stencil.rs` — `StencilConfig`, `Stencil`, grid metadata, and stencil setup.
- `generation.rs` — random generation, spectral field generation, Hermitian
  boundary handling, and inverse transforms.
- `tensors.rs` — isotropic and Mann spectral tensor models and their trait.
- `constraints.rs` — `Constraint` and `ConstrainedStencil`.
- `constraint_system.rs` — resolved observations, phases, covariance-entry
  evaluation, and dense/sparse factorization.
- `spectral_support.rs` — support windows, compression, retained modes, and
  retained covariance kernels.
- `spectral_impulse.rs` — `SpectralImpulseResponse` and impulse-axis data.
- `fft.rs` — `Execution` and forward/inverse FFT pipelines.
- `numerics.rs` — quadrature, bisection, integration, and other numerical
  helpers with shared mathematical purpose.
- `python_interface.rs` — Python parsing, conversions, and bindings.

Distribute the current [utilities.rs](../src/utilities.rs) contents into their
owning modules and remove `utilities.rs` when it no longer has a cohesive
responsibility. Keep constraint-specific Fourier observation code with the
constraint system, and keep rolling/axis transformations with the spectral
representation that owns them. Avoid creating a module for a single trivial
helper unless it clarifies ownership.

## Dead code and cleanup

Before removing code, search the full repository for callers and references.
Remove code confirmed unused, including `complex_random_unit` and
`analyze_array` if they remain unreferenced. Remove the unused imports,
assignments, and unnecessary `mut` reported by `cargo check --lib`.

Reduce visibility of internal helpers to private or `pub(crate)` as
appropriate. Correct stale or inaccurate comments while moving code; do not
preserve documentation that describes an obsolete name or signature.

## Documentation and call sites

Update the Rust API documentation and relevant examples for `StencilConfig`,
the single Rust `Constraint`, `Execution`, and renamed generation methods.
Review:

- [Rust API](../docs/api/rust.md)
- [Python API](../docs/api/python.md)
- [API schema](../docs/api/schema.md)
- [Stencil usage](../docs/usage/stencil.md)
- [Basic usage](../docs/usage/basic_usage.md)
- Rust and Python examples, tests, and the checked-in Python stub where
  signatures or exported names require it.

Keep Python examples and input formats stable. Explain any Rust-only naming or
constructor differences in the Rust API page. Ensure code examples compile or
run against the updated interfaces.

## Implementation sequence

1. **Record baseline behavior.** Run the existing Rust and Python tests and
   capture deterministic field/spectrum checks for representative periodic,
   aperiodic, constrained, and compressed cases.
2. **Define canonical types and signatures.** Add `StencilConfig`, the
   single Rust `Constraint`, and the fallible Rust construction/generation
   interfaces. Decide whether deprecated compatibility wrappers are needed.
3. **Convert names and call sites.** Rename Rust fields, functions, methods,
   and modules; update internal tests and the Python binding conversion layer.
   Keep Python names and behavior intact.
4. **Reorganize modules.** Move code in cohesive batches according to the
   module responsibilities above. Update imports and public re-exports in
   `lib.rs`; avoid simultaneous numerical rewrites.
5. **Remove dead code and update docs.** Confirm dead-code candidates with
   repository-wide searches, remove compiler warnings, then update API pages,
   examples, and stubs.
6. **Verify equivalence and interfaces.** Run formatting, Rust checks/tests,
   rebuild the Python extension, run Python tests, and build the documentation.

## Verification and acceptance

- `cargo fmt --all -- --check` passes without crate-wide lint suppression.
- `cargo check --lib` passes without unused imports, assignments, unnecessary
  mutability, or dead-code warnings introduced by this work.
- Rust tests pass, including constructor validation, serial/parallel field
  generation, constrained observations, and compressed-support cases.
- Python tests pass against a freshly rebuilt extension; Python API signatures,
  accepted constraint inputs, errors, and outputs remain unchanged.
- Deterministic outputs and constraint errors match the recorded baseline
  within existing tolerances.
- Documentation builds successfully, and all examples use current names and
  signatures.
- Each numerical algorithm still has one implementation. Any compatibility
  wrapper delegates to the canonical implementation without changing behavior.

## Risks

- Renaming public Rust types, fields, methods, or constructor signatures is
  source-breaking. Confirm the crate's semver policy and document migration
  guidance if the change is released.
- Moving helpers can create import cycles between stencil generation, tensor
  models, and constraints. Keep ownership narrow and avoid using broad
  re-exports to conceal unclear module boundaries.
- Module moves and naming changes must remain separate from algorithm changes
  so that numerical regressions can be isolated.
