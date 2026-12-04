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
use numpy::{Complex32, Complex64};
use rayon::prelude::*;

use crate::constrained::WindConstraint;
use crate::spectral_impulse::{kernel_index, Mode, RetainedSpectrum};
use crate::unconstrained::StencilParams;
use crate::utilities::{axis_phase, irfft3d, Execution};

/// Positions within this many grid spacings of a grid node are snapped to it.
const ALIGNMENT_TOLERANCE: f64 = 1e-4;

/// A constraint resolved onto the grid: a unit `direction`, the `value` of its
/// projection and the position in grid units (`x / dx`).
pub struct Observation {
    pub grid_position: [f64; 3],
    pub aligned: Option<[usize; 3]>,
    pub direction: [f64; 3],
    pub value: f64,
}

/// Validates the constraints and resolves them onto the grid of `params`.
pub fn observations(
    params: &StencilParams,
    constraints: &[WindConstraint],
) -> Result<Vec<Observation>, String> {
    let dx = params.spacing();
    let box_size = [params.Nx, params.Ny, params.Nz];
    constraints
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let norm = c.direction.iter().map(|v| (v * v) as f64).sum::<f64>().sqrt();
            let finite = [c.x, c.y, c.z, c.value]
                .iter()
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
            for (axis, (name, x)) in [("x", c.x), ("y", c.y), ("z", c.z)].iter().enumerate() {
                let max = (box_size[axis] - 1) as f64;
                let mut u = *x as f64 / dx[axis] as f64;
                if u < -ALIGNMENT_TOLERANCE || u > max + ALIGNMENT_TOLERANCE {
                    return Err(format!(
                        "constraint {index}: {name} coordinate {x} is outside the grid domain [0, {}]",
                        max as f32 * dx[axis]
                    ));
                }
                if (u - u.round()).abs() <= ALIGNMENT_TOLERANCE {
                    u = u.round();
                } else {
                    aligned = false;
                }
                grid_position[axis] = u;
                grid_index[axis] = u.round() as usize;
            }
            Ok(Observation {
                grid_position,
                aligned: aligned.then_some(grid_index),
                direction: c.direction.map(|v| v as f64 / norm),
                value: c.value as f64 / norm,
            })
        })
        .collect()
}

/// Per-axis spectral factors `exp(+2 pi i k.x)` of an observation on the
/// retained modes.
#[derive(Clone)]
pub struct Phases {
    pub x: Vec<Complex64>,
    pub y: Vec<Complex64>,
    pub z: Vec<Complex64>,
}

impl Phases {
    pub fn new(spectrum: &RetainedSpectrum, u: [f64; 3]) -> Self {
        let axis = |modes: &[Mode], n: usize, u: f64| -> Vec<Complex64> {
            modes.iter().map(|m| axis_phase(n, m.signed, u)).collect()
        };
        Phases {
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
pub struct PairEvaluator<'a> {
    spectrum: &'a RetainedSpectrum,
    observations: &'a [Observation],
    tables: [Option<Array3<f32>>; 6],
}

impl<'a> PairEvaluator<'a> {
    pub fn new(spectrum: &'a RetainedSpectrum, observations: &'a [Observation]) -> Self {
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
    pub fn entry(&self, i: usize, j: usize) -> f64 {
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
    pub fn fill_row(&self, i: usize, out: &mut [f64]) {
        for (offset, entry) in out.iter_mut().enumerate() {
            *entry = self.entry(i, i + offset);
        }
    }
}

/// Relative size below which a Cholesky pivot (squared) counts as zero.
const SINGULAR_PIVOT: f64 = 1e-12;

/// Factorization of `A`: dense Cholesky for the exact system, sparse LU when
/// small entries were dropped.
pub enum Factorization {
    Dense {
        factor: Vec<f64>,
        n: usize,
    },
    Sparse {
        symbolic: SymbolicLu<usize>,
        numeric: NumericLu<usize, f64>,
    },
}

impl Factorization {
    /// Assembles and factorizes `A`. Entries with `|A_ij| <= threshold` are
    /// dropped (the diagonal is kept); a zero threshold keeps the exact dense
    /// matrix. Returns the fraction of dropped entries.
    pub fn new(
        evaluator: &PairEvaluator,
        threshold: f32,
        execution: Execution,
    ) -> Result<(Self, f64), String> {
        let n = evaluator.observations.len();
        if threshold <= 0.0 {
            let mut factor = vec![0.0; n * n];
            // The upper triangle of the row-major matrix is the lower
            // triangle of the same symmetric matrix in column-major order.
            let fill = |(i, row): (usize, &mut [f64])| evaluator.fill_row(i, &mut row[i..]);
            match execution {
                Execution::Serial => factor.chunks_mut(n).enumerate().for_each(fill),
                Execution::Parallel => factor.par_chunks_mut(n).enumerate().for_each(fill),
            }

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
                    !(pivot * pivot > SINGULAR_PIVOT * diagonal[i])
                }),
            };
            if let Some(index) = singular {
                return Err(format!(
                    "the constraint covariance matrix is singular (pivot {index}): constraints are \
                     duplicated or linearly dependent, or too few spectral modes are retained \
                     (try a lower spectral_compression_target)"
                ));
            }
            return Ok((Factorization::Dense { factor, n }, 0.0));
        }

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
        let symbolic = factorize_symbolic_lu(matrix.as_ref().symbolic(), Default::default())
            .map_err(|e| format!("could not analyze the sparse constraint matrix: {e}"))?;
        let mut numeric = NumericLu::new();
        let par = execution.faer();
        let mut buffer =
            MemBuffer::new(symbolic.factorize_numeric_lu_scratch::<f64>(par, Default::default()));
        symbolic.factorize_numeric_lu(&mut numeric, matrix.as_ref(), par, MemStack::new(&mut buffer), Default::default())
            .map_err(|e| format!("could not factorize the thresholded constraint covariance matrix (try lowering corr_thres): {e}"))?;
        Ok((Factorization::Sparse { symbolic, numeric }, sparsity))
    }

    pub fn solve(&self, rhs: &[f64], execution: Execution) -> Vec<f64> {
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
