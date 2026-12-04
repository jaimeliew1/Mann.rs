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
`utilities::fourier_observation` implements this (the Nyquist mode of an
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

## References

- Liew (2026), J. Phys.: Conf. Ser. 3224, 032054: spectral constrained turbulence (Eq. 2-8, retention ratio $R$).
- Liew (2023), J. Phys.: Conf. Ser. 2626, 012050: Mann.rs stencil generation.
- Hannesdóttir et al. (2026), J. Phys.: Conf. Ser. 3224, 022067: LOS constraints in the spatial domain (Eq. 6-9).
