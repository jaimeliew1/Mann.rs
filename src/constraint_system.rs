//! The linear system `A s = d - n^T u_cont(x_c)` of the spectral constraints.
//!
//! `A_ij = n_i^T C(x_i - x_j) n_j` is the response of constraint `i` to the
//! correction of constraint `j`, evaluated from the retained kernels. It is
//! read from a lag table (one inverse FFT per kernel): exact for constraints
//! on grid nodes, trilinearly interpolated otherwise.
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch, LltError};
use faer::linalg::cholesky::llt::solve::solve_in_place_with_conj;
use faer::sparse::linalg::lu::{factorize_symbolic_lu, LuRef, NumericLu, SymbolicLu};
use faer::sparse::{SparseColMat, Triplet};
use faer::{Conj, MatMut, MatRef};
use ndarray::prelude::*;
use num::complex::{Complex32, Complex64};
use rayon::prelude::*;

use crate::constraints::Constraint;
use crate::diagnostics::ConstraintSolver;
use crate::fft::{irfft3d, Execution};
use crate::spectral_support::{kernel_index, Mode, RetainedSpectrum};
use crate::stencil::StencilConfig;
use std::time::Instant;

/// Positions within this many grid spacings of a grid node are snapped to it.
const ALIGNMENT_TOLERANCE: f64 = 1e-4;

/// A constraint resolved onto the grid: a unit `direction`, the `value` of its
/// projection and the position in grid units (`x / dx`).
pub(crate) struct Observation {
    pub grid_position: [f64; 3],
    pub aligned: Option<[usize; 3]>,
    /// Euclidean distance (in grid spacings) moved when snapped to an aligned
    /// grid node; `0.0` for exact grid nodes and off-grid observations.
    pub snap_distance_grid: f64,
    pub direction: [f64; 3],
    pub value: f64,
}

/// Validates the constraints and resolves them onto the grid of `config`.
pub(crate) fn observations(
    config: &StencilConfig,
    constraints: &[Constraint],
) -> Result<Vec<Observation>, String> {
    let dx = config.spacing();
    let box_size = config.grid_shape;
    constraints
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let norm = c.direction.iter().map(|v| (v * v) as f64).sum::<f64>().sqrt();
            let finite = c
                .position
                .iter()
                .chain(&[c.value])
                .chain(&c.direction)
                .all(|v| v.is_finite());
            if !finite || norm == 0.0 {
                return Err(format!(
                    "constraint {index} must have finite values and a nonzero direction"
                ));
            }

            let mut grid_position = [0.0; 3];
            let mut grid_index = [0; 3];
            let mut aligned = true;
            let mut snap_dist_sq = 0.0_f64;
            for (axis, (name, x)) in ["x", "y", "z"].iter().zip(c.position).enumerate() {
                let max = (box_size[axis] - 1) as f64;
                let mut u = x as f64 / dx[axis] as f64;
                if u < -ALIGNMENT_TOLERANCE || u > max + ALIGNMENT_TOLERANCE {
                    return Err(format!(
                        "constraint {index}: {name} coordinate {x} is outside the grid domain [0, {}]",
                        max as f32 * dx[axis]
                    ));
                }
                let delta = (u - u.round()).abs();
                if delta <= ALIGNMENT_TOLERANCE {
                    u = u.round();
                    snap_dist_sq += delta * delta;
                } else {
                    aligned = false;
                }
                grid_position[axis] = u;
                grid_index[axis] = u.round() as usize;
            }
            Ok(Observation {
                grid_position,
                aligned: aligned.then_some(grid_index),
                snap_distance_grid: if aligned { snap_dist_sq.sqrt() } else { 0.0 },
                direction: c.direction.map(|v| v as f64 / norm),
                value: c.value as f64 / norm,
            })
        })
        .collect()
}

/// Spectral factor `exp(+2 pi i m u / N)` of signed mode `m` along an axis of
/// `N` samples, for a position `u` in grid units (`x / dx`).
///
/// `irfft3d` is the unnormalized-forward / `1/N` inverse transform, so the
/// phase sign is `+`. The Nyquist mode of an even `N` has no unique sign, so it
/// is split evenly between `+N/2` and `-N/2` (factor `cos`), which equals the
/// grid value `(-1)^n` at grid points. Integer `u` is reduced modulo `N` in
/// integer arithmetic.
///
/// Probe-volume weights multiply these factors without changing the solve.
pub(crate) fn axis_phase(n: usize, mode: i64, u: f64) -> Complex64 {
    let turns = if u == u.round() {
        (mode * u as i64).rem_euclid(n as i64) as f64 / n as f64
    } else {
        mode as f64 * u / n as f64
    };
    let angle = 2.0 * std::f64::consts::PI * turns;
    if 2 * mode.unsigned_abs() as usize == n {
        Complex64::new(angle.cos(), 0.0)
    } else {
        Complex64::from_polar(1.0, angle)
    }
}

/// Evaluates `direction . u(position)` of the continuous Fourier
/// reconstruction of the real field that `irfft3d` produces from the half
/// spectra `u_f` (`(Nx, Ny, Nz/2 + 1)`, one per component). `position` is in
/// grid units (`x / dx`), so a mode `m` along an axis of `N` samples is
/// `m / (N dx)`.
///
/// Real output is the real part of the half-spectrum sum. The conjugate half in
/// z is counted by weight 2, except for the zero and Nyquist modes. The
/// imaginary part of the zero and Nyquist z-planes is discarded by the c2r
/// transform and so by this sum. At grid points this equals the `irfft3d`
/// output.
#[cfg(test)]
pub(crate) fn fourier_observation_grid(
    u_f: [&Array3<Complex32>; 3],
    position: [f64; 3],
    direction: [f64; 3],
) -> f64 {
    fourier_observation_grid_with_execution(u_f, position, direction, Execution::Parallel)
}

/// [`fourier_observation_grid`] with a choice of serial or parallel summation.
pub(crate) fn fourier_observation_grid_with_execution(
    u_f: [&Array3<Complex32>; 3],
    position: [f64; 3],
    direction: [f64; 3],
    execution: Execution,
) -> f64 {
    let (nx, ny, nzh) = u_f[0].dim();
    let nz = 2 * (nzh - 1);
    let signed = |i: usize, n: usize| {
        if i <= (n - 1) / 2 {
            i as i64
        } else {
            i as i64 - n as i64
        }
    };
    let fx: Vec<Complex64> = (0..nx)
        .map(|i| axis_phase(nx, signed(i, nx), position[0]))
        .collect();
    let fy: Vec<Complex64> = (0..ny)
        .map(|i| axis_phase(ny, signed(i, ny), position[1]))
        .collect();
    let fz: Vec<Complex64> = (0..nzh)
        .map(|i| {
            axis_phase(nz, i as i64, position[2]) * if i == 0 || 2 * i == nz { 1.0 } else { 2.0 }
        })
        .collect();
    let [d0, d1, d2] = direction;

    let slab = |ix| {
        let mut slab = Complex64::new(0.0, 0.0);
        for iy in 0..ny {
            let mut row = Complex64::new(0.0, 0.0);
            for iz in 0..nzh {
                let (a, b, c) = (
                    u_f[0][[ix, iy, iz]],
                    u_f[1][[ix, iy, iz]],
                    u_f[2][[ix, iy, iz]],
                );
                let re = d0 * a.re as f64 + d1 * b.re as f64 + d2 * c.re as f64;
                let im = d0 * a.im as f64 + d1 * b.im as f64 + d2 * c.im as f64;
                row += Complex64::new(re, im) * fz[iz];
            }
            slab += row * fy[iy];
        }
        slab * fx[ix]
    };
    let total: Complex64 = match execution {
        Execution::Serial => (0..nx).map(slab).sum(),
        Execution::Parallel => (0..nx).into_par_iter().map(slab).sum(),
    };
    total.re / (nx * ny * nz) as f64
}

/// [`fourier_observation_grid`] with `position` and the grid spacing `dx` in
/// physical units.
#[cfg(test)]
pub(crate) fn fourier_observation(
    u_f: [&Array3<Complex32>; 3],
    dx: [f32; 3],
    position: [f32; 3],
    direction: [f32; 3],
) -> f32 {
    let grid = [0, 1, 2].map(|a| position[a] as f64 / dx[a] as f64);
    fourier_observation_grid(u_f, grid, direction.map(f64::from)) as f32
}

/// Per-axis spectral factors `exp(+2 pi i k.x)` of an observation on the
/// retained modes.
#[derive(Clone)]
pub(crate) struct ObservationPhases {
    pub x: Vec<Complex64>,
    pub y: Vec<Complex64>,
    pub z: Vec<Complex64>,
}

impl ObservationPhases {
    pub(crate) fn new(spectrum: &RetainedSpectrum, u: [f64; 3]) -> Self {
        let axis = |modes: &[Mode], n: usize, u: f64| -> Vec<Complex64> {
            modes.iter().map(|m| axis_phase(n, m.signed, u)).collect()
        };
        ObservationPhases {
            x: axis(&spectrum.x, spectrum.shape[0], u[0]),
            y: axis(&spectrum.y, spectrum.shape[1], u[1]),
            z: axis(&spectrum.z, spectrum.shape[2], u[2]),
        }
    }
}

/// Coefficients of the six unique kernels in `n_i^T C n_j`.
fn kernel_coefficients(ni: &[f64; 3], nj: &[f64; 3]) -> [f64; 6] {
    let mut coefficients = [0.0; 6];
    for a in 0..3 {
        for b in 0..3 {
            coefficients[kernel_index(a, b)] += ni[a] * nj[b];
        }
    }
    coefficients
}

/// The (up to two) neighbouring table indices and linear weights of a lag.
fn axis_taps(lag: f64, n: usize) -> ([(usize, f64); 2], usize) {
    let f = lag.rem_euclid(n as f64);
    let lower = f.floor();
    let t = f - lower;
    let i0 = lower as usize % n;
    if t == 0.0 {
        ([(i0, 1.0), (0, 0.0)], 1)
    } else {
        ([(i0, 1.0 - t), ((i0 + 1) % n, t)], 2)
    }
}

/// Evaluates entries of the matrix `A` from lag tables.
///
/// The table of each used kernel holds the spatial correlation `C_ab(lag)` at
/// every whole-grid lag of the extended grid (one inverse FFT of the retained
/// kernel). Entries between grid nodes are trilinearly interpolated, which is
/// exact for lags that are whole grid spacings and approximate otherwise.
pub(crate) struct PairEvaluator<'a> {
    spectrum: &'a RetainedSpectrum,
    observations: &'a [Observation],
    tables: [Option<Array3<f32>>; 6],
}

impl<'a> PairEvaluator<'a> {
    pub(crate) fn new(spectrum: &'a RetainedSpectrum, observations: &'a [Observation]) -> Self {
        let active: Vec<bool> = (0..3)
            .map(|a| observations.iter().any(|o| o.direction[a] != 0.0))
            .collect();
        let tables = std::array::from_fn(|p| {
            let (a, b) = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)][p];
            let used = active[a] && active[b] && spectrum.kernels[p].iter().any(|&k| k != 0.0);
            used.then(|| {
                let mut full =
                    spectrum.embed(&spectrum.kernels[p].mapv(|k| Complex32::new(k, 0.0)));
                irfft3d(&mut full)
            })
        });
        PairEvaluator {
            spectrum,
            observations,
            tables,
        }
    }

    /// `A[i, j]`.
    pub(crate) fn entry(&self, i: usize, j: usize) -> f64 {
        let (oi, oj) = (&self.observations[i], &self.observations[j]);
        let coefficients = kernel_coefficients(&oi.direction, &oj.direction);
        let shape = self.spectrum.shape;
        let taps: [_; 3] =
            std::array::from_fn(|a| axis_taps(oi.grid_position[a] - oj.grid_position[a], shape[a]));

        let mut total = 0.0;
        for (p, table) in self.tables.iter().enumerate() {
            let Some(table) = table.as_ref().filter(|_| coefficients[p] != 0.0) else {
                continue;
            };
            let values = table.as_slice().unwrap();
            let mut interpolated = 0.0;
            for &(ix, wx) in &taps[0].0[..taps[0].1] {
                for &(iy, wy) in &taps[1].0[..taps[1].1] {
                    for &(iz, wz) in &taps[2].0[..taps[2].1] {
                        interpolated +=
                            wx * wy * wz * values[(ix * shape[1] + iy) * shape[2] + iz] as f64;
                    }
                }
            }
            total += coefficients[p] * interpolated;
        }
        total
    }

    /// Fills `out[k] = A[i, i + k]`.
    pub(crate) fn fill_row(&self, i: usize, out: &mut [f64]) {
        for (offset, entry) in out.iter_mut().enumerate() {
            *entry = self.entry(i, i + offset);
        }
    }
}

/// Relative size below which a Cholesky pivot (squared) counts as zero.
const SINGULAR_PIVOT: f64 = 1e-12;

/// Factorization of `A`: dense Cholesky for the exact system, sparse LU when
/// small entries were dropped.
pub(crate) enum Factorization {
    Dense {
        factor: Vec<f64>,
        n: usize,
    },
    // Boxed: the sparse factors are much larger than the dense variant.
    Sparse {
        symbolic: Box<SymbolicLu<usize>>,
        numeric: Box<NumericLu<usize, f64>>,
    },
}

/// Timing and solver stats returned alongside a [`Factorization`].
pub(crate) struct FactorizationStats {
    pub solver: ConstraintSolver,
    pub sparsity: f64,
    pub matrix_assembly_s: f64,
    pub factorization_s: f64,
}

impl Factorization {
    /// Assembles and factorizes `A`. Entries with `|A_ij| <= threshold` are
    /// dropped (the diagonal is kept); a zero threshold keeps the exact dense
    /// matrix. Returns the factorization and assembly/factorization stats.
    pub(crate) fn new(
        evaluator: &PairEvaluator,
        threshold: f32,
        execution: Execution,
    ) -> Result<(Self, FactorizationStats), String> {
        let n = evaluator.observations.len();
        if threshold <= 0.0 {
            let t_assemble = Instant::now();
            let mut factor = vec![0.0; n * n];
            // The upper triangle of the row-major matrix is the lower
            // triangle of the same symmetric matrix in column-major order.
            let fill = |(i, row): (usize, &mut [f64])| evaluator.fill_row(i, &mut row[i..]);
            match execution {
                Execution::Serial => factor.chunks_mut(n).enumerate().for_each(fill),
                Execution::Parallel => factor.par_chunks_mut(n).enumerate().for_each(fill),
            }
            let matrix_assembly_s = t_assemble.elapsed().as_secs_f64();

            let t_factor = Instant::now();
            let diagonal: Vec<f64> = (0..n).map(|i| factor[i * n + i]).collect();
            let par = execution.faer();
            let mut buffer =
                MemBuffer::new(cholesky_in_place_scratch::<f64>(n, par, Default::default()));
            let result = cholesky_in_place(
                MatMut::from_column_major_slice_mut(&mut factor, n, n),
                Default::default(),
                par,
                MemStack::new(&mut buffer),
                Default::default(),
            );
            // Exactly dependent constraints leave rounding noise as the pivot,
            // which may be positive, so also reject pivots that are negligible
            // against their diagonal entry.
            let singular = match result {
                Err(LltError::NonPositivePivot { index }) => Some(index),
                Ok(_) => (0..n).find(|&i| {
                    let pivot = factor[i * n + i];
                    // Also true for a NaN pivot.
                    (pivot * pivot).partial_cmp(&(SINGULAR_PIVOT * diagonal[i]))
                        != Some(std::cmp::Ordering::Greater)
                }),
            };
            if let Some(index) = singular {
                return Err(format!(
                    "the constraint covariance matrix is singular (pivot {index}): constraints are \
                     duplicated or linearly dependent, or too few spectral modes are retained \
                     (try a lower spectral_compression_target)"
                ));
            }
            let factorization_s = t_factor.elapsed().as_secs_f64();
            return Ok((
                Factorization::Dense { factor, n },
                FactorizationStats {
                    solver: ConstraintSolver::DenseCholesky,
                    sparsity: 0.0,
                    matrix_assembly_s,
                    factorization_s,
                },
            ));
        }

        let t_assemble = Instant::now();
        let row_triplets = |i| {
            let mut row = vec![0.0; n - i];
            evaluator.fill_row(i, &mut row);
            let mut kept = Vec::new();
            for (offset, value) in row.into_iter().enumerate() {
                let j = i + offset;
                if j == i || value.abs() > threshold as f64 {
                    kept.push(Triplet::new(i, j, value));
                    if j != i {
                        kept.push(Triplet::new(j, i, value));
                    }
                }
            }
            kept
        };
        let triplets: Vec<Triplet<usize, usize, f64>> = match execution {
            Execution::Serial => (0..n).flat_map(row_triplets).collect(),
            Execution::Parallel => (0..n).into_par_iter().flat_map_iter(row_triplets).collect(),
        };
        let sparsity = 1.0 - triplets.len() as f64 / (n as f64).powi(2);
        let matrix = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &triplets)
            .map_err(|_| "could not assemble the sparse constraint matrix".to_string())?;
        let matrix_assembly_s = t_assemble.elapsed().as_secs_f64();

        let t_factor = Instant::now();
        let symbolic = factorize_symbolic_lu(matrix.as_ref().symbolic(), Default::default())
            .map_err(|e| format!("could not analyze the sparse constraint matrix: {e}"))?;
        let mut numeric = NumericLu::new();
        let par = execution.faer();
        let mut buffer =
            MemBuffer::new(symbolic.factorize_numeric_lu_scratch::<f64>(par, Default::default()));
        symbolic.factorize_numeric_lu(&mut numeric, matrix.as_ref(), par, MemStack::new(&mut buffer), Default::default())
            .map_err(|e| format!("could not factorize the thresholded constraint covariance matrix (try lowering corr_thres): {e}"))?;
        let factorization_s = t_factor.elapsed().as_secs_f64();
        Ok((
            Factorization::Sparse {
                symbolic: Box::new(symbolic),
                numeric: Box::new(numeric),
            },
            FactorizationStats {
                solver: ConstraintSolver::SparseLu,
                sparsity,
                matrix_assembly_s,
                factorization_s,
            },
        ))
    }

    pub(crate) fn solve(&self, rhs: &[f64], execution: Execution) -> Vec<f64> {
        match self {
            Factorization::Dense { factor, n } => {
                let mut solution = rhs.to_vec();
                solve_in_place_with_conj(
                    MatRef::from_column_major_slice(factor, *n, *n),
                    Conj::No,
                    MatMut::from_column_major_slice_mut(&mut solution, *n, 1),
                    execution.faer(),
                    MemStack::new(&mut []),
                );
                solution
            }
            Factorization::Sparse { symbolic, numeric } => {
                let mut solution = rhs.to_vec();
                let par = execution.faer();
                let mut buffer = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(1, par));
                // Numeric factors were produced from this symbolic factorization.
                let lu = unsafe { LuRef::new_unchecked(symbolic, numeric) };
                lu.solve_in_place_with_conj(
                    Conj::No,
                    MatMut::from_column_major_slice_mut(&mut solution, rhs.len(), 1),
                    par,
                    MemStack::new(&mut buffer),
                );
                solution
            }
        }
    }
}
