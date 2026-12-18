# Understanding the Stencil: Efficient Batch Generation of Mann Turbulence

## What is a Stencil?

In the context of Mann turbulence generation, a **stencil** represents the pre-computed spectral structure that defines the statistical properties of the turbulence field. Think of it as a reusable template or blueprint: it is built once from the Mann parameters (and constraints, if any), and then turned into turbulence boxes with `turbulence(ae, seed)`.

The stencil contains all the computationally expensive setup work needed to generate turbulence with specific geometric and physical parameters. Once built, it can be reused to generate multiple turbulent realizations with different turbulence intensities and random seeds efficiently.


## Basic Batch Generation

Here's how to efficiently generate multiple unconstrained turbulent boxes with the same statistical properties:

```python
from mannrs import Stencil

# Define your turbulence parameters once
mann_params = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 6000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 8192,
    "Ny": 32,
    "Nz": 32,
}

# Build the stencil once
stencil = Stencil(**mann_params).build()

# Generate multiple realizations efficiently
ae = 0.2

for seed in range(10):  # Generate 10 different turbulent boxes using different seeds
    filename = f"turbulence_box_{seed:03d}.npz"
    
    # Fast generation using the pre-built stencil
    stencil.turbulence(ae, seed).write(filename)
    print(f"Generated {filename}")
```

## Constrained Batch Generation

For constrained turbulence, a single stencil built with specific constraints can be reused to produce various turbulent realizations. Constraint values are velocity *fluctuations*: Mann.rs fields have zero mean, so subtract the mean wind from measurements first (a reading of 9.5 m/s in an 8 m/s mean wind is `u=1.5`). Constraints can be placed at any position inside the box. Runnable versions are in the [examples](examples.md).

```python
from mannrs import Stencil, Constraint

mann_params = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 6000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 8192,
    "Ny": 32,
    "Nz": 32,
}

# Define constraints
constraints = [
    Constraint.velocity(x=1000.0, y=100.0, z=100.0, u=2.0),
    Constraint.velocity(x=2000.0, y=100.0, z=100.0, u=-1.5),
    Constraint.velocity(x=3000.0, y=100.0, z=100.0, u=1.0),
]

# Build constrained stencil once (expensive operation)
stencil = Stencil(**mann_params).constrain(constraints).build()

# Generate multiple constrained realizations efficiently
ae = 0.2

for seed in range(5):
    filename = f"constrained_turbulence_{seed:03d}.npz"
    stencil.turbulence(ae, seed).write(filename)
    print(f"Generated constrained box: {filename}")
```

### Vector and LiDAR line-of-sight constraints

At any point, you can constrain any combination of the three velocity
components:

```python
Constraint.velocity(x=1000.0, y=100.0, z=100.0, u=2.0, v=0.2, w=-0.1)
```

Omitted components are unconstrained. `Constraint(x=..., y=..., z=..., u=...)`
also remains available for velocity constraints. See
[`example_06_vector_constraints.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_06_vector_constraints.py)
for a runnable example.

An LOS observation fixes the projection `n . (u, v, w)` of the velocity on a
unit direction `n`:

```python
Constraint.los(
    x=1000.0, y=200.0, z=100.0,
    direction=(0.8, 0.6, 0.0), value=-1.2,
)
```

The beam direction points outward from the instrument and there is no sign
argument. If the instrument reports a radial velocity that is positive toward
it, pass the negated measurement. `direction` must be a unit vector (within
1e-6); `value` is the velocity along that direction.

The same constraints can be specified in a TOML input file:

```toml
[constraint_spec]
constraints = [
    { x = 1000, y = 100, z = 100, u = 2.0 },
    { type = "velocity", x = 2000, y = 100, z = 100, u = -1.5, v = 0.2 },
    { type = "los", x = 1500, y = 0, z = 100, direction = [0.8, 0.6, 0.0], value = -1.2 },
]
```

The type defaults to `"velocity"` when omitted; LOS entries require `type = "los"`.
Existing LOS calls that passed `azimuth_deg` and `elevation_deg` directly to
`Constraint.los` should first convert them with `Constraint.los_direction`.
Direct `Constraint(..., direction=..., value=...)` and `coefficients=...`
should be replaced by `Constraint.los(..., direction=..., value=...)`.

Constraints are deterministic point observations. If constraining turbulence
fluctuations, subtract the mean-wind contribution from measured LOS velocities
first (`value = V_los - n . U_mean`). A LOS constraint fixes only the beam
projection, not `u`, `v` and `w` individually, so beams that are not aligned
with the mean wind add more information. Noisy LiDAR measurements should be
quality-filtered and averaged before using them as hard constraints. Non-finite
values, a zero direction, a `corr_thres` below zero and a compression target
outside `[0, 1)` raise a `ValueError`.

`Constraint.los_direction(azimuth_deg, elevation_deg)` returns the unit beam
vector, with azimuth measured from +x toward +y and elevation above the
horizontal. It can be passed to `Constraint.los`, used to place a gate at
`lidar + range * direction`, and used to subtract `direction . U_mean`.

An executable CSV-based example with sample data is available in
[`examples/example_07_lidar_los.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_07_lidar_los.py)
and [`examples/lidar_los_sample.csv`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/lidar_los_sample.csv). It
builds the constraints with `Constraint.los`, generates a box and reports the fit
of the range gates using `StencilInstance.turbulence_with_diagnostics`. Check fits
with `diagnostics.constraints.errors` rather than by sampling the returned box with trilinear
interpolation, which is not a valid check for constraints between grid nodes.

### Accuracy and cost of constraints

Constraints can be placed at any position inside the box, and the default
settings are meant to work for typical measurement sets such as masts and
lidar scans. You do not need to align constraints with the grid. Build the
stencil, generate a box and check the fit:

```python
stencil = Stencil(**mann_params).constrain(constraints).build()
wind, diagnostics = stencil.turbulence_with_diagnostics(ae, seed)
print(diagnostics.constraints.max_abs_error)   # max |value - field| across observations
```

The rest of this section explains how the constraints are enforced, for very
large or dense constraint sets or when tuning the cost.

A constraint fixes the value of the continuous Fourier series of the generated
field at its position, not a trilinear interpolation of the returned grid. For
a periodic axis the returned box is the full period. For an aperiodic axis the
constraint holds on the extended field before it is cropped, so only
constraints on grid nodes are guaranteed to hold in the cropped output.

The grid has `N` nodes at `x = i L/N` for `i = 0 ... N-1` (the box is the half-open
interval `[0, L)`, which differs from the inclusive `L/(N-1)` spacing of earlier
versions). Constraints may lie anywhere from the first to the last grid node,
`[0, (N-1) L/N]`, on periodic and aperiodic axes alike. Positions in the gap
between the last node and the period are rejected rather than wrapped around.
A periodic z axis needs an even `Nz` (odd values are rejected; aperiodic axes
have no such restriction).

Constraints on grid nodes are
treated exactly and cheaply: they are applied with one FFT per realization, so
tens of thousands of them are practical (example 08 embeds an image as 4 096
constraints on one plane).
For constraints between grid nodes the constraint matrix is built by
interpolating a table of the response versus separation, which is cheap but
approximate. Each realization therefore refines the weights
`refinement_iterations` times (default 5): a pass measures the remaining
constraint error exactly and solves for it. Zero passes is plain interpolation.

How well this converges depends on how densely the constraints are packed
relative to the length scale `L` (box 128x64x64, `L = 30 m`, scattered between grid nodes, max error in m/s):

| spacing between constraints | 0 passes | 3 passes | 5 passes | 8 passes |
|---|---|---|---|---|
| ~33 m (900 constraints) | 0.21 | 2.5e-4 | 5e-6 | 2e-6 |
| ~25 m (1 600) | 1.7 | 0.23 | 0.077 | 0.020 |
| ~16 m (3 600) | 1.6 | does not converge | | |

Use `StencilInstance.turbulence_with_diagnostics(ae, seed)` to check the remaining
error of a set of constraints. Constraints that are dense relative to `L` and not on grid
nodes do not converge; moving them onto grid nodes makes them exact and fast.

The matrix is stored densely (about 8 bytes per entry: 40 000 constraints take
about 7 GB) and factorized once, and singular systems (duplicate or linearly
dependent constraints, or too few retained spectral modes) raise a
`ValueError`. A positive `corr_thres` drops small matrix entries and solves
the sparse system instead. This is usually *not* cheaper, because turbulence is
correlated over long distances and the factorization fills in, and it leaves a
residual.

# Technical Description of the Stencil
## Unconstrained Stencil
The unconstrained stencil contains a 5-dimensional array that stores the spectral tensor decompositions for all wavenumbers in 3D space. This array encodes the complete statistical structure of the Mann turbulence model, including the energy distribution across different scales and the correlations between velocity components. Once computed, this spectral information can be combined with random phases to generate multiple independent turbulent realizations.

## Constrained Stencil
The constrained stencil includes additional precomputed data structures to efficiently handle velocity constraints:

1. **Factorized Constraint Matrix**

The matrix `A` describes how the correction of one constraint changes what every other constraint observes. It is built from the same compressed spectral kernels that are used to correct the field, so the constraints hold for any compression level (exactly for constraints on grid nodes, and up to the interpolation and refinement described above for the others). Its Cholesky factorization (LU when sparsified) is computed once and gives the constraint weights of every realization with a cheap solve.

2. **Compressed Spectral Covariance Responses**

The stencil stores the six unique velocity-component covariance responses (UU, UV, UW, VV, VW, WW) on the retained part of the spectrum. During generation, each constraint contributes its direction times its weight, phase-shifted to its position. The sum is multiplied by the responses, which corrects U, V and W together, and transformed back with an inverse FFT. The responses are the covariance of the generated fields, which have no mean (k = 0) mode, so the correction does not change the mean over the extended box either. Without compression and with constraints on grid nodes, the result has the statistics of an unconstrained field conditioned on the constraints.

Spectral compression reduces storage and the cost of the correction, at the price of removing the smallest scales from the correction (the constraints still hold). The target applies to the window shared by the six kernels (the union of their supports). Support sizes are discrete, so the fraction discarded is at least the target and slightly above it. `StencilInstance.spectral_compression` reports it. A target that is too high for the number of constraints leaves too few retained modes and raises a singular-system `ValueError` (4 096 constraints on one 64x64 plane need a target of 0.6 or less); lower it in that case.
