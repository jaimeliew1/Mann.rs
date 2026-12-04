# Exponentially decaying constraints

## Goal

Let a constraint lose influence with the time it takes the measured turbulence
to reach the reference plane, so that distant lidar samples are weaker
information instead of exact values. The decay is one exponential with a
global decorrelation time $T$. A scale-dependent decay based on the Mann eddy
lifetime $\tau(k)$ is out of scope.

Without a decorrelation time, or with all travel times zero, the results must
be identical to the existing frozen constraints, so the two methods can be
compared on the same constraints.

## Model

### Frozen coordinates and travel time

Turbulence is advected with speed $U$ towards the reference plane
$x = x_{\mathrm{ref}}$ (for example the rotor). A sample measured at the physical
position $x_{\mathrm{phys},i}$ and time $t_i$ has the travel time (age)

$$
a_i = \frac{x_{\mathrm{ref}} - x_{\mathrm{phys},i}}{U} \ge 0,
$$

and reaches the reference plane at $t_i + a_i$. Its position in the box is

$$
X_i = U\left(t_i + a_i - t_0\right),
$$

with $y$ and $z$ unchanged, so the box describes the wind arriving at the
reference plane: box position $X$ arrives at time $t_0 + X/U$. Computing $X_i$
and $a_i$ is the caller's preprocessing. The box position cannot recover the
age, so both are inputs.

Every point of the generated box has age $0$.

### Covariance

Let $R(\Delta\mathbf q)$ be the Mann covariance in box coordinates and
$\mathbf n_i$ the unit observation direction. The space-time covariance is

$$
R(\Delta\mathbf q, \Delta a) = R(\Delta\mathbf q)\, e^{-|\Delta a|/T}.
$$

With $\rho_i = e^{-a_i/T}$, the quantities of the constrained update are

$$
K_i(\mathbf x) = R(\mathbf x - \mathbf q_i)\,\mathbf n_i\,\rho_i
\qquad \text{(field to observation)},
$$

$$
C_{ij} = A_{ij}\, D_{ij},
\qquad
A_{ij} = \mathbf n_i^{\mathsf T} R(\mathbf q_i - \mathbf q_j)\, \mathbf n_j,
\qquad
D_{ij} = e^{-|a_i - a_j|/T}
\qquad \text{(observation to observation)}.
$$

$A$ is the existing frozen constraint matrix. $D$ is the covariance of an
Ornstein-Uhlenbeck process in the age, which is positive definite for distinct
ages and has a unit diagonal. By the Schur product theorem $C$ is positive
definite whenever $A$ is. It is also positive definite when $A$ is singular
only because of repeated observations at different ages, so repeated samples
of the same frozen position at different times become valid.

### Constrained realization

The prior field $\mathbf u_{\mathrm{prior}}$ is the unconstrained Mann field of
the seed, as now. The prior observations must have the joint statistics of the
model:

$$
y_{\mathrm{prior},i} = \rho_i\, \mathbf n_i \cdot \mathbf u_{\mathrm{prior}}(\mathbf q_i) + e_i,
$$

where $\mathbf e$ is independent of $\mathbf u_{\mathrm{prior}}$ with

$$
\operatorname{Cov}(e_i, e_j) = \sigma^2 A_{ij}\, E_{ij},
\qquad
E_{ij} = e^{-|a_i - a_j|/T} - e^{-(a_i + a_j)/T}.
$$

$\sigma^2$ converts the normalized $A$ (unit $UU$ variance) to the variance of
the generated field at the given $\alpha\varepsilon^{2/3}$. $E_{ij} = 0$ whenever
$a_i = 0$ or $a_j = 0$, so only the observations with a positive age need noise.
$E$ is positive semidefinite (an Ornstein-Uhlenbeck process started at zero),
so $\operatorname{Cov}(\mathbf e)$ is positive definite on those observations
whenever $A$ is.

The weights solve

$$
C\,\mathbf s = \mathbf y - \mathbf y_{\mathrm{prior}},
$$

and the field is

$$
\mathbf u(\mathbf x) = \mathbf u_{\mathrm{prior}}(\mathbf x)
+ \sum_j R(\mathbf x - \mathbf q_j)\, \mathbf n_j\, \rho_j s_j .
$$

This is the existing correction with the weight of constraint $j$ multiplied
by $\rho_j$. Its mean over seeds is $K C^{-1} \mathbf y$ and its covariance is the
conditional covariance $R - K C^{-1} K^{\mathsf T}$.

For one observation at the target position the mean is $\rho\, y$ and the
variance $\sigma^2 (1 - \rho^2)$. A sample with age $0$ is still an exact
constraint. For two observations at the same position with ages
$a_1 < a_2$, the Markov property of the decay gives the older one zero weight.

## Scope and restrictions

- Grid nodes only. When decay is active and any age is positive, every
  constraint must lie on a grid node. The refinement passes for off-grid
  constraints compare the field response to $A$, which no longer equals $C$;
  extending them is future work. Off-grid constraints raise a `ValueError`.
- Exact solve only. `corr_thres > 0` together with decay raises a `ValueError`.
- No measurement noise term. Adding $\sigma_{\mathrm{noise}}^2 I$ to $C$ is a
  natural follow-up but is not part of this change.
- The kernels of the correction and of $A$ are compressed, while the prior is
  not. The constraints with age $0$ stay exact, but the conditional statistics
  are exact only at `spectral_compression_target = 0`. Document this.

## API

### Python

- `Constraint` gains `travel_time: float = 0.0` (seconds, finite, $\ge 0$),
  also accepted by `Constraint.los(..., travel_time=...)`.
- `Stencil.constrain(...)` and `ConstraintSpec` gain
  `decorrelation_time: Optional[float] = None` (seconds, finite, $> 0$).
  `None` is the frozen model, which ignores the travel times, so one set of
  constraints can be built with and without decay.
- `to_observation_rows` emits an eighth column, the travel time. Component
  shorthands expanded to several rows share the travel time of the constraint.
- `StencilInstance.constraint_errors` keeps its definition, `value - observed`.
  With decay only the constraints with age $0$ have zero error, which is
  documented.
- TOML input follows the pydantic models, so `travel_time` per constraint and
  `decorrelation_time` in the constraint specification work in the CLI.

### Rust

- `WindConstraint` gains `travel_time: f32`. `WindConstraint::new` keeps its
  signature with age $0$; add `with_travel_time(self, a) -> Result<Self, String>`.
- `parse_wind_constraints` accepts 4, 7 or 8 columns
  (`[x, y, z, nx, ny, nz, value, travel_time]`).
- `try_new_with_observations_and_parallel` (and the Python constructors in
  `python_interface.rs` and `mannrs.pyi`) take
  `decorrelation_time: Option<f64>`.

## Implementation

1. `constraint_system.rs`: validate the travel time in `observations` and store
   it in `Observation` as `age`. When decay is active, multiply each entry of
   `PairEvaluator` by $D_{ij}$ before factorization; this is the only change to
   $A$.
2. `constrained.rs`, build: compute $\rho_i$. If any age is positive, check the
   restrictions, assemble $A E$ on the observations with positive age and store
   its dense Cholesky factor $L_e$. Store the variance per unit
   $\alpha\varepsilon^{2/3}$ that `retained_spectrum` already computes as
   `scale`.
3. `constrained.rs`, `residual`: subtract $\rho_i\, \mathbf n_i \cdot
   \mathbf u_{\mathrm{prior}}(\mathbf q_i) + e_i$ instead of
   $\mathbf n_i \cdot \mathbf u_{\mathrm{prior}}(\mathbf q_i)$, with
   $\mathbf e = \sqrt{\sigma^2}\, L_e\, \mathbf z$ and $\sigma^2 = \alpha\varepsilon^{2/3}
   \times$ `scale` (check the units against the generated field; see the
   acceptance tests).
4. `constrained.rs`, `correction`: multiply the weights by $\rho_j$ in both
   the direct and the FFT paths.
5. Draw $\mathbf z$ from a random stream derived from the seed but separate from
   the one of `partial_turbulate`, so the prior field of a seed does not
   depend on the decay settings.
6. Skip all of the above when `decorrelation_time` is `None`, keeping the
   existing code path.

## Cost

| Item | Frozen | Exponential decay |
|---|---|---|
| Matrix assembly | $O(N^2)$ | $O(N^2)$, one extra multiply per entry |
| Factorization | $O(N^3)$, once | $O(N^3)$ for $C$ plus $O(N_+^3)$ for $L_e$, once |
| Memory | $8 N^2$ bytes | up to $8 (N^2 + N_+^2)$ bytes |
| Per realization | one correction | one correction plus $O(N_+^2)$ for $\mathbf e$ |

$N$ is the number of observations and $N_+$ the number with a positive age.
The extra factor doubles memory in the worst case (40 000 aged constraints
need about 13 GB more), which is documented.

## Acceptance

- Without a decorrelation time, and with a decorrelation time and all travel
  times zero, generated fields and constraint errors are identical to the
  current implementation.
- The decayed matrix equals the frozen matrix times $D_{ij}$ entry by entry.
- With `spectral_compression_target = 0`, grid-aligned constraints and many
  seeds:
  - one observation: the sample mean and variance of
    $\mathbf n \cdot \mathbf u(\mathbf q)$ match $\rho\, y$ and
    $\sigma^2 (1 - \rho^2)$ within the sampling tolerance, and the mean at
    another grid node matches $K C^{-1} y$;
  - two observations at the same position with ages $a_1 < a_2$: the
    conditional mean at that position is $\rho_1 y_1$ and does not depend on
    $y_2$, and the case does not raise a singular-system error;
  - the variance of the unconstrained prior at a node matches $\sigma^2$,
    confirming the noise scale.
- Constraints with age $0$ are met exactly when mixed with aged constraints.
- The same seed gives the same field; the prior field of a seed is the same
  with and without decay.
- Errors are raised for a negative or non-finite travel time, a non-positive or
  non-finite decorrelation time, off-grid constraints with decay, and
  `corr_thres > 0` with decay.
- Python and TOML: travel time and decorrelation time round-trip, and 8-column
  rows are accepted.

## Documentation

- `docs/usage/stencil.md`: a section on decaying constraints with the travel
  time and box position formulas, the meaning of $T$, the restrictions above
  and that aged constraints are not met exactly.
- `docs/api/schema.md` and `mannrs/mannrs.pyi`: the new fields and arguments.
- An example comparing the frozen and the exponential model on the same
  timestamped scan, by building one constrained stencil per model.

## References

- `src/constraint_system.rs`: `Observation`, `observations`, `PairEvaluator`,
  `Factorization`.
- `src/constrained.rs`: `WindConstraint`, `ConstrainedStencil::build`,
  `residual`, `correction`, `generate`, `retained_spectrum`.
- `src/python_interface.rs`, `mannrs/Stencil.py`, `mannrs/mannrs.pyi`.
- `plans/spectral-constraints/07-los-constraint-mathematics.md`.
- Hoffman and Ribak (1991), constrained realizations of Gaussian fields.

## Status

Not started.
