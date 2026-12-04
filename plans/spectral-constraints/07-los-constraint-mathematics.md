# 7. Mathematics: LOS constraints in the spectral method

This note extends the constrained-turbulence formulation of Liew (2026) to
line-of-sight (LOS) velocity constraints, the observation type treated in the
spatial domain by Hannesdóttir (2026). Notation follows Liew (2026). The
Hannesdóttir correspondence is given only in section 6.

## 1. Liew (2026) formulation (recap)

The constrained field is a superposition of the correlation tensor
$\mathbf C(\mathbf x)$ ($3\times3$, symmetric, six unique fields
$UU,UV,UW,VV,VW,WW$) centred on the $N_c$ constraint locations
$\mathbf x_{c,i}$, with a vector weight $\mathbf q_i\in\mathbb R^3$ per constraint:

$$
\mathbf u(\mathbf x)=\mathbf u_{\mathrm{cont}}(\mathbf x)+\sum_{i=1}^{N_c}\mathbf C(\mathbf x-\mathbf x_{c,i})\,\mathbf q_i .
\tag{1}
$$

$\mathbf u_{\mathrm{cont}}$ is the unconstrained Mann field. By the Fourier shift
theorem the correction needs no interpolation of $\mathbf C$:

$$
\mathbf u^f(\mathbf k)=\mathbf u^f_{\mathrm{cont}}(\mathbf k)+\sum_{i=1}^{N_c}e^{2\pi i\,\mathbf k\cdot\mathbf x_{c,i}}\,\mathbf C^f(\mathbf k)\,\mathbf q_i .
\tag{2}
$$

Requiring $\mathbf u(\mathbf x_{c,i})=\mathbf u_{c,i}$ gives the weights

$$
\mathbf A\,\mathbf Q=\mathbf u_c-\mathbf u_{\mathrm{cont}}(\mathbf x_c),
\qquad
\mathbf A_{ij}=\mathbf C(\mathbf x_{c,i}-\mathbf x_{c,j})\in\mathbb R^{3\times3},
\tag{3}
$$

where $\mathbf Q=[\mathbf q_1;\dots;\mathbf q_{N_c}]$ and
$\mathbf u_c=[u_1,v_1,w_1,\dots]$ are stacked, and $\mathbf A\in\mathbb R^{3N_c\times3N_c}$
is the influence matrix. $\mathbf A$ depends only on constraint geometry and the
turbulence statistics, so it is factorized once and reused for every seed. Only
the lowest-$|\mathbf k|$ fraction $R=R_{\mathrm{ret}}/R_{\mathrm{full}}$ of each
kernel $\mathbf C^f$ is retained.

Eq. (1)-(3) prescribe a full velocity vector at each constraint. A LOS
measurement prescribes one scalar. That is the only change needed.

## 2. LOS constraint

Constraint $i$ has a unit direction $\mathbf n_i$ and a measured value $d_i$:

$$
d_i=\mathbf n_i^\mathsf T\,\mathbf u(\mathbf x_{c,i}).
$$

- LOS gate: $\mathbf n_i=(\cos\varepsilon\cos\alpha,\ \cos\varepsilon\sin\alpha,\ \sin\varepsilon)^\mathsf T$
  (azimuth $\alpha$ from $+x$ towards $+y$, elevation $\varepsilon$), pointing outward from the lidar. The
  radial-velocity sign convention is applied to the value, not the direction. Because $\mathbf u$ is zero-mean,
  $d_i=V_{\mathrm{LOS},i}-\mathbf n_i^\mathsf T\bar{\mathbf U}$.
- U, V, W point constraint: $\mathbf n_i=\mathbf e_x,\mathbf e_y,\mathbf e_z$.
- Legacy coefficients $\mathbf c$, value $d$: $\mathbf n=\mathbf c/\lVert\mathbf c\rVert$,
  value $d/\lVert\mathbf c\rVert$.

A LOS constraint fixes only the beam projection. $U$, $V$ and $W$ are not
individually fixed; they respond through the cross-correlations in $\mathbf C$.

Stack the directions in the block-diagonal matrix
$\mathbf N\in\mathbb R^{3N_c\times N_c}$ ($\mathbf N=\mathrm{blkdiag}(\mathbf n_1,\dots,\mathbf n_{N_c})$)
and the values in $\mathbf d\in\mathbb R^{N_c}$. The constraints are
$\mathbf N^\mathsf T\mathbf u(\mathbf x_c)=\mathbf d$.

## 3. LOS weights

Because one scalar is observed per constraint, the weight in Eq. (1) is
restricted to the beam direction, $\mathbf q_i=\mathbf n_i s_i$, i.e.
$\mathbf Q=\mathbf N\mathbf s$ with a scalar weight $s_i$. Inserting Eq. (1) into
$\mathbf N^\mathsf T\mathbf u(\mathbf x_c)=\mathbf d$ gives the LOS counterpart of Eq. (3):

$$
\boxed{\;\mathbf A_{\mathrm{LOS}}\,\mathbf s=\mathbf d-\mathbf N^\mathsf T\mathbf u_{\mathrm{cont}}(\mathbf x_c),
\qquad
\mathbf A_{\mathrm{LOS}}=\mathbf N^\mathsf T\mathbf A\,\mathbf N\;}
\tag{4}
$$

$$
(\mathbf A_{\mathrm{LOS}})_{ij}=\mathbf n_i^\mathsf T\,\mathbf C(\mathbf x_{c,i}-\mathbf x_{c,j})\,\mathbf n_j ,
\qquad
\big(\mathbf N^\mathsf T\mathbf u_{\mathrm{cont}}\big)_i=\mathbf n_i^\mathsf T\mathbf u_{\mathrm{cont}}(\mathbf x_{c,i}).
$$

The constrained field in the frequency domain follows from Eq. (2):

$$
\boxed{\;\mathbf u^f(\mathbf k)=\mathbf u^f_{\mathrm{cont}}(\mathbf k)+\sum_{i=1}^{N_c}e^{2\pi i\,\mathbf k\cdot\mathbf x_{c,i}}\,\mathbf C^f(\mathbf k)\,\mathbf n_i\,s_i\;}
\tag{5}
$$

Compared with Liew (2026):

| | Vector constraint | LOS constraint |
|---|---|---|
| Unknown per constraint | $\mathbf q_i\in\mathbb R^3$ | $s_i\in\mathbb R$ |
| System | $\mathbf A\mathbf Q=\mathbf u_c-\mathbf u_{\mathrm{cont}}$, $3N_c\times3N_c$ | $\mathbf N^\mathsf T\mathbf A\mathbf N\,\mathbf s=\mathbf d-\mathbf N^\mathsf T\mathbf u_{\mathrm{cont}}$, $N_c\times N_c$ |
| Kernels | six $\mathbf C^f$ components | the same six, contracted with $\mathbf n_i$ |
| Superposition | $\mathbf C^f\mathbf q_i$ | $\mathbf C^f(\mathbf n_is_i)$, same cost per constraint |

$\mathbf A_{\mathrm{LOS}}$ has 9x fewer entries than $\mathbf A$ (about 27x fewer
dense-LU flops). Special cases: $\mathbf n_i=\mathbf e_x$ for all $i$ is the
existing U-only constraint, including its V and W corrections through $UV$ and
$UW$; three orthogonal $\mathbf n$ at one point reproduce a full $(u,v,w)$
constraint there; scaling $\mathbf n_i\to\lambda\mathbf n_i$, $d_i\to\lambda d_i$ leaves
the field unchanged (so unit normalization is an API convention).

## 4. Spectral evaluation of the pieces

Evaluate everything in the frequency domain with the same kernels, phases and
support as Eq. (5):

$$
(\mathbf A_{\mathrm{LOS}})_{ij}=\sum_{\mathbf k}\mathbf n_i^\mathsf T\,\mathbf C^f(\mathbf k)\,\mathbf n_j\;e^{2\pi i\,\mathbf k\cdot(\mathbf x_{c,i}-\mathbf x_{c,j})}\,\Delta\mathbf k ,
$$

$$
\mathbf n_i^\mathsf T\mathbf u_{\mathrm{cont}}(\mathbf x_{c,i})=\sum_{\mathbf k}e^{-2\pi i\,\mathbf k\cdot\mathbf x_{c,i}}\;\mathbf n_i^\mathsf T\mathbf u^f_{\mathrm{cont}}(\mathbf k)\,\Delta\mathbf k ,
$$

(real field from a half spectrum: count the conjugate half and treat the
zero-frequency and Nyquist modes explicitly). The second line is evaluated
directly from the spectrum actually synthesized, so constraints may lie off the
grid without interpolation. The sign of the exponent is tied to the transform
convention: `irfft3d` is the `1/N` inverse transform, so reconstructing the
field at `x_c,i` uses `exp(+2 pi i k.x_c,i)` with `k = m / (N dx)` for the signed
`fftfreq` mode `m`, and the correction of Eq. (2) uses the opposite sign `-`.
`utilities::fourier_observation_grid` implements this (the Nyquist mode of an
even-length axis is split as a cosine; the zero and Nyquist z-planes are not
doubled).

### 4.1 Compression

With retention ratio $R$, let $\mathbf C^f_R$ denote the cropped kernels. Use the
same $\mathbf C^f_R$ in $\mathbf A_{\mathrm{LOS}}$ and in Eq. (5). Then
$\mathbf N^\mathsf T\mathbf u(\mathbf x_c)=\mathbf d$ holds up to the linear solve for
any $R$; compression changes the correction's wavenumber content, not
constraint satisfaction. A full-kernel $\mathbf A_{\mathrm{LOS}}$ with a compressed
correction does not have this property. $\mathbf A_{\mathrm{LOS}}$ is a Gram
matrix of the retained modes, so it is positive semi-definite and singular if
constraints are duplicate or collinear, if too few modes are retained, or
because $\mathbf C^f$ has rank 2 per $\mathbf k$ (incompressibility). The solver
must report this as an error.

### 4.2 Sparsification

Liew (2026) hard-thresholds $\mathbf A$ and uses sparse LU. For LOS the residual of
a thresholded matrix $\mathbf A_\tau$ is
$\mathbf d-\mathbf N^\mathsf T\mathbf u=(\mathbf A_{\mathrm{LOS}}-\mathbf A_\tau)\mathbf s\neq0$. It is opt-in and
the residual must be reported; the default is the exact $N_c\times N_c$ solve.

### 4.3 Aperiodicity

As in Liew (2026), boxes are generated aperiodically: observations and
$\mathbf A_{\mathrm{LOS}}$ are evaluated on the extended box, and the output is cropped.

## 5. Algorithm

Once per constraint set and stencil:

1. Crop the six $\mathbf C^f$ kernels to retention ratio $R$.
2. Assemble $\mathbf A_{\mathrm{LOS}}$ and factorize (dense LU or Cholesky; sparse LU if thresholded).

Per realization (seed, intensity):

3. Synthesize $\mathbf u^f_{\mathrm{cont}}$ on the extended box.
4. Form $\mathbf d-\mathbf N^\mathsf T\mathbf u_{\mathrm{cont}}(\mathbf x_c)$ from the spectrum.
5. Solve for $\mathbf s$ with the stored factorization.
6. Accumulate the correction of Eq. (5) on the retained support, add it to
   $\mathbf u^f_{\mathrm{cont}}$, inverse FFT and crop.

If $\mathbf u_{\mathrm{cont}}$ is scaled by $\sigma$ (turbulence intensity), then
$\mathbf C$ and $\mathbf A_{\mathrm{LOS}}$ scale by $\sigma^2$ and the right-hand
side by $\sigma$; assembly and residual must use consistent scaling.

Cost per realization: $O(N_c|S_R|)$ for the correction ($|S_R|$ retained modes)
plus one inverse FFT; $O(N_c)$ (on-grid) or $O(N_cN_g)$ (off-grid) for the
right-hand side; $O(N_c^2)$ for the solve with a stored dense factorization.

## 6. Correspondence with Hannesdóttir (2026)

Hannesdóttir et al. use spatial Hoffman-Ribak conditioning
$f=\tilde f+\xi_{\alpha,\mathrm{rot}}\,\xi^{-1}_{\alpha\beta,\mathrm{rot}}\,[V_{\mathrm{LOS},\beta}-\mathbf n_\beta\cdot\tilde f(\mathbf r_\beta)]$ (Eq. 9) with

| Hannesdóttir | This note |
|---|---|
| $\mathbf R(\mathbf r)$ (full $3\times3$ covariance) | $\mathbf C(\mathbf x)$ |
| $T_\alpha$ (beam vector) | $\mathbf n_i$ |
| $\xi_{\alpha\beta,\mathrm{rot}}=T_\alpha^\mathsf T\mathbf R(\mathbf r_\alpha-\mathbf r_\beta)T_\beta$ | $(\mathbf A_{\mathrm{LOS}})_{ij}$, Eq. (4) |
| $\xi_{\alpha,\mathrm{rot}}(\mathbf r)=\mathbf R(\mathbf r-\mathbf r_\alpha)T_\alpha$ | $\mathbf C(\mathbf x-\mathbf x_{c,i})\mathbf n_i$ in Eq. (1) |
| $\xi^{-1}_{\alpha\beta,\mathrm{rot}}[V_{\mathrm{LOS}}-\dots]$ | $\mathbf s$ |

Eq. (1)-(4) are the same expression; the difference is that here it is
evaluated in the frequency domain through Eq. (5), with grid-free constraint
positions, compressed kernels and a reusable factorization, rather than on
spatial correlation grids. Their $R_{uu}$-only earlier implementation is
$\mathbf n=\mathbf e_x$ with only the $UU$ kernel retained.

## 7. Verification targets

| Case | Expected behavior |
|---|---|
| $\mathbf n_i=\mathbf e_x$, all $i$ | Legacy U-only result including V/W correction |
| Three orthogonal $\mathbf n$ at one point | Same field as a $(u,v,w)$ constraint there |
| Duplicate position and direction | Singular $\mathbf A_{\mathrm{LOS}}$, error, no panic |
| $(\lambda\mathbf n_i,\lambda d_i)$ | Identical field |
| $R$ and $\tau$ both exact | $\max_i\lvert\mathbf n_i^\mathsf T\mathbf u(\mathbf x_{c,i})-d_i\rvert\le10^{-4}$ |
| Spatial reference | On a small periodic grid with on-grid constraints, build $\mathbf C(\mathbf x)$ by inverse FFT of $\mathbf C^f$ and evaluate Eq. (1) and (4) spatially; must match the spectral result to float tolerance |

## 8. Optional extension: probe-volume averaging

Hannesdóttir treats the gate as a point. For a range weighting $w(s)$ along the beam,
$d_i=\int w(s)\,\mathbf n_i^\mathsf T\mathbf u(\mathbf x_{c,i}+s\,\mathbf n_i)\,ds$. In the
frequency domain this multiplies each constraint's phase factor in Eq. (5) and
in the sums of section 4 by $\hat w(\mathbf k\cdot\mathbf n_i)$ (sinc for a top-hat,
Gaussian for a Gaussian weighting), with no change to the solve:

$$
(\mathbf A_{\mathrm{LOS}})_{ij}=\sum_{\mathbf k}\hat w(\mathbf k\cdot\mathbf n_i)\,\hat w(\mathbf k\cdot\mathbf n_j)\;\mathbf n_i^\mathsf T\mathbf C^f(\mathbf k)\,\mathbf n_j\;e^{2\pi i\,\mathbf k\cdot(\mathbf x_{c,i}-\mathbf x_{c,j})}\Delta\mathbf k .
$$

It also attenuates high wavenumbers, which interacts with compression. Not
implemented in this PR; the observation operator should keep the per-constraint
spectral factor separate so $\hat w$ can be added later.

## 9. Implemented algorithm

This section fixes the discrete conventions of the code (`src/utilities.rs`,
`src/constraint_system.rs`, `src/constrained.rs`) and derives how the matrix
$\mathbf A_{\mathrm{LOS}}$ is evaluated and how its approximation is refined.

### 9.1 Discrete observation operator

The extended grid has $N_a$ points per axis ($a=x,y,z$), $N=N_xN_yN_z$ and spacing
$\Delta_a$. Mode $m_a$ (signed `fftfreq` index) has $k_a=m_a/(N_a\Delta_a)$.
Positions are written in grid units, $u_a=x_a/\Delta_a$. The synthesized field is
`irfft3d` of a half spectrum $\mathbf v(\mathbf m)$ ($m_z=0\ldots N_z/2$). Its value at
a grid node $\mathbf l$ is

$$
\mathbf u(\mathbf l)=\frac1N\sum_{\mathbf m}w_{m_z}\,\mathrm{Re}\Big[\mathbf v(\mathbf m)\prod_a e^{2\pi i\,m_a l_a/N_a}\Big],
\qquad w_{m_z}=\begin{cases}1&m_z=0\text{ or }N_z/2\\2&\text{otherwise}\end{cases}
$$

(the conjugate half in $z$ is counted by $w$; the real part is what the
complex-to-real transform keeps). The continuous observation replaces the integer
$l_a$ by $u_a$, with the factor of each axis

$$
\phi_a(m_a,u_a)=\begin{cases}\cos(\pi u_a)&|m_a|=N_a/2\ (\text{Nyquist})\\ e^{2\pi i\,m_au_a/N_a}&\text{otherwise,}\end{cases}
\qquad P_i(\mathbf m)=\prod_a\phi_a(m_a,u_{i,a}).
$$

The Nyquist mode of an even axis is a single index that stands for both
$\pm N_a/2$, so it is split evenly between them (a cosine); at grid nodes
$\cos(\pi l)=(-1)^l$ equals the transform. The observation of a spectrum, with
the unit direction $\mathbf n_i$, is

$$
O_i[\mathbf v]=\frac1N\sum_{\mathbf m}w_{m_z}\,\mathrm{Re}\big[P_i(\mathbf m)\,\mathbf n_i^\mathsf T\mathbf v(\mathbf m)\big].
$$

It is linear in $\mathbf v$, equals the generated field at grid nodes (tested to
$10^{-5}$ against `irfft3d`) and is evaluated for any position, periodic in
the extended box. Constraints within $10^{-4}$ grid spacings of a node are moved
onto it and flagged as aligned. The right-hand side is
$r_i=d_i-O_i[\mathbf u^f_{\mathrm{cont}}]$ over the full extended spectrum: aligned
constraints read the generated field, the others sum the spectrum with the
separable factors $P_i$ in $O(N)$ each.

### 9.2 Correction as the adjoint, and the matrix as a Gram matrix

Let $\mathcal R$ be the retained modes (compression) and $\mathbf C(\mathbf m)$ the six
unique kernels $UU,UV,UW,VV,VW,WW$ (real, symmetric $3\times3$), normalized so that
the variance of $U$ is one, $\sigma_u^2=\frac1N\sum w_{m_z}C_{UU}=1$. The normalization
drops out of $\mathbf s$ because the correction and $\mathbf A$ carry it
equally (and the intensity scaling of $\mathbf u_{\mathrm{cont}}$ only enters
through the right-hand side, Section 5). The correction spectrum of weights
$\mathbf s$ is

$$
\mathbf S(\mathbf m)=\mathbf C(\mathbf m)\,\mathbf g(\mathbf m),\qquad
\mathbf g(\mathbf m)=\sum_j s_j\,\mathbf n_j\,\overline{P_j(\mathbf m)}\quad(\mathbf m\in\mathcal R),
$$

which is Eq. (5) with the phase of the code's transform ($\overline{P_j}=e^{-2\pi i\,\mathbf k\cdot\mathbf x_{c,j}}$
at non-Nyquist modes). Applying the observation operator to it gives the weights'
response at every constraint, $O_i[\mathbf S]=\sum_j A_{ij}s_j$ with

$$
A_{ij}=\frac1N\sum_{\mathbf m\in\mathcal R}w_{m_z}\,\mathrm{Re}\big[P_i\overline{P_j}\big]\;\mathbf n_i^\mathsf T\mathbf C(\mathbf m)\,\mathbf n_j .
$$

Using the conjugate $\overline{P_j}$ in the correction makes the correction the
adjoint of the observation, so $\mathbf A$ is a Gram matrix of the retained modes:
symmetric and positive semidefinite, and it describes exactly the response that
is applied, for every retention ratio and for the Nyquist planes. For
non-Nyquist modes $\mathrm{Re}[P_i\overline{P_j}]=\cos(2\pi\,\mathbf k\cdot(\mathbf x_i-\mathbf x_j))$, so
$A_{ij}$ depends on the lag $\boldsymbol\Delta=\mathbf x_i-\mathbf x_j$ only:

$$
A_{ij}=\sum_{a,b}n_{i,a}\,n_{j,b}\,C_{ab}(\boldsymbol\Delta_{ij}),\qquad
C_{ab}(\boldsymbol\Delta)=\frac1N\sum_{\mathbf m\in\mathcal R}w_{m_z}\,C_{ab}(\mathbf m)\cos\big(2\pi\,\mathbf k\cdot\boldsymbol\Delta\big).
$$

The correction itself needs $\mathbf g$ at the retained modes only, followed by
one multiplication by $\mathbf C$ per mode and one inverse FFT per component:
the kernels are applied once, not once per constraint. For constraints on grid
nodes $\mathbf g$ is the forward real FFT of the weights placed on the grid
(forward transform $e^{-2\pi i\,ml/N}=\overline{P_j}$ at nodes), at cost
$O(N\log N)$ independent of $N_c$. For the others it is the separable sum
$\sum_j s_jn_j\overline{P_j}$ over $\mathcal R$, at cost $O(N_c|\mathcal R|)$.

### 9.3 Lag table and interpolation of $\mathbf A$

Evaluating $C_{ab}(\boldsymbol\Delta)$ for every pair is $O(N_c^2|\mathcal R|)$. At
whole-grid lags $\boldsymbol\Delta=\mathbf l$ the sum is an inverse FFT of the retained
kernel, so one inverse FFT per used kernel gives the table
$T_{ab}[\mathbf l]=C_{ab}(\mathbf l)$ on the whole extended grid. Then

- both constraints on grid nodes: $\Delta=\mathbf l_i-\mathbf l_j$ is whole, and $A_{ij}=\sum_{ab}n_{i,a}n_{j,b}T_{ab}[\mathbf l_i-\mathbf l_j]$ is **exact**;
- otherwise $A_{ij}$ is replaced by trilinear interpolation (periodic) of the table at the fractional lag, giving $\tilde A_{ij}=A_{ij}+E_{ij}$.

Each entry costs eight table reads per kernel, independent of $|\mathcal R|$. The
error $E$ cannot be reduced by a higher-order local interpolation, because the
retained spectrum has energy up to the grid Nyquist wavenumber where a local
polynomial cannot reproduce a trigonometric mode (a mode with phase step
$\vartheta$ per grid spacing has a relative trilinear error of about
$\vartheta^2/8$, of order one at $\vartheta=\pi$). The measured entry error is
$10^{-3}$ for $L\approx 2$ to $8$ grid spacings, and decreases with finer
grids (Section 9.5).

$\tilde{\mathbf A}$ is factorized once, $\tilde{\mathbf A}=\mathbf L\mathbf L^\mathsf T$ (dense Cholesky, $N_c^3/3$
operations, $8N_c^2$ bytes). A non-positive pivot means that constraints are
duplicated or linearly dependent or that too few modes are retained
(Section 4.1), and is reported as an error. Each solve then costs $2N_c^2$.

### 9.4 Refinement against the exact response

Let $\mathbf s^\ast=\mathbf A^{-1}\mathbf r$ be the exact weights. The exact residual of
any $\mathbf s$ does not need $\mathbf A$: it is
$\mathbf e(\mathbf s)=\mathbf r-O[\mathbf S(\mathbf s)]=\mathbf r-\mathbf A\mathbf s$, obtained by applying
the correction and observing it at the constraints, at cost $O(N_c|\mathcal R|)$ for the
off-grid constraints and an inverse FFT of the extended grid per component for the others. The
refinement is the stationary iteration with $\tilde{\mathbf A}$ as preconditioner:

$$
\mathbf s^{(0)}=\tilde{\mathbf A}^{-1}\mathbf r,\qquad
\mathbf s^{(p+1)}=\mathbf s^{(p)}+\tilde{\mathbf A}^{-1}\mathbf e\big(\mathbf s^{(p)}\big),\qquad p=0,\dots,P-1,
$$

where $P$ is `refinement_iterations`. With $\boldsymbol\varepsilon^{(p)}=\mathbf s^\ast-\mathbf s^{(p)}$,
$\mathbf e=\mathbf A\boldsymbol\varepsilon$ and $\tilde{\mathbf A}=\mathbf A+\mathbf E$, so

$$
\boldsymbol\varepsilon^{(p+1)}=\big(\mathbf I-\tilde{\mathbf A}^{-1}\mathbf A\big)\boldsymbol\varepsilon^{(p)}=\big(\tilde{\mathbf A}^{-1}\mathbf E\big)\boldsymbol\varepsilon^{(p)},
\qquad
\boldsymbol\varepsilon^{(p)}=\big(\tilde{\mathbf A}^{-1}\mathbf E\big)^{p+1}\mathbf s^\ast,
$$

and the remaining constraint error after $p$ passes is $\mathbf e^{(p)}=\mathbf A\boldsymbol\varepsilon^{(p)}$.

- $P=0$ is plain interpolation, with the error $\mathbf e^{(0)}$ of the interpolated solve (the same approximation as in `dev`). It is not zero between grid nodes.
- The iteration converges if and only if the spectral radius $\rho(\tilde{\mathbf A}^{-1}\mathbf E)<1$, roughly when the entry error is smaller than the smallest eigenvalues of $\mathbf A$ that the data excites, $\|\mathbf E\|\lesssim\lambda_{\min}(\mathbf A)$. The rate is then about $\|\mathbf E\|/\lambda_{\min}$ per pass.
- Constraints on grid nodes have $E_{ij}=0$ (exact table lookups), so a set of aligned constraints has $\mathbf E=0$ and converges at once: refinement is skipped.
- Constraints that are dense relative to the correlation length (spacing below $L$) have a small $\lambda_{\min}(\mathbf A)$ and $\rho\ge1$: the error stagnates. The code compares $\lVert\mathbf e\rVert_\infty$ at each pass and returns the previous iterate if it increased. The remaining error is returned by `constraint_errors`, evaluated with $O_i$ on the extended field.

Cost per realization: one correction ($\mathbf g$ plus an inverse FFT per component) and
one observation per pass, plus a solve with the stored factor,
$O\big(P\,[N_c|\mathcal R|+N\log N+N_c^2]\big)$.

### 9.5 Measured behaviour

Box $128\times64\times64$, $L=30$ m, scattered off-grid U constraints, maximum constraint error in m/s
(see `docs/usage/stencil.md` for the table):

| constraints (spacing) | $P=0$ | $P=3$ | $P=5$ | $P=8$ |
|---|---|---|---|---|
| 900 (33 m) | 0.21 | $2.5\times10^{-4}$ | $5\times10^{-6}$ | $2\times10^{-6}$ |
| 1 600 (25 m) | 1.7 | 0.23 | 0.077 | 0.020 |
| 3 600 (16 m) | 1.6 | no convergence | | |

Halving the grid spacing relative to $L$ roughly halves $\|\mathbf E\|$ and makes the
900-constraint case reach $3\times10^{-5}$ after three passes. The exact per-pair
sum of Section 9.2 gives errors of $10^{-5}$ for all of these but costs
$O(N_c^2|\mathcal R|)$ (73 s for 3 600 constraints, against 1.4 s here).

## References

- Liew (2026), J. Phys.: Conf. Ser. 3224, 032054: spectral constrained turbulence (Eq. 2-8, retention ratio $R$).
- Liew (2023), J. Phys.: Conf. Ser. 2626, 012050: Mann.rs stencil generation.
- Hannesdóttir et al. (2026), J. Phys.: Conf. Ser. 3224, 022067: LOS constraints in the spatial domain (Eq. 6-9).
