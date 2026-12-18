//! The discrete spectrum of generated fields: Hermitian boundary planes and the
//! covariance `ae (2 pi)^3 / V N^2 Phi(k)` of every mode of the real field.

use crate::fft::irfft3d;
use crate::stencil::freq_components;
use crate::*;
use ndarray::prelude::*;
use num::complex::Complex32;

const AE: f32 = 0.3;
const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Periodic and extended grids with odd and even x and y sizes (extended
/// shapes 6x4x8, 5x7x6, 7x5x6 and 5x7x8).
const GRIDS: [([usize; 3], [bool; 3]); 4] = [
    ([6, 4, 8], [false, false, false]),
    ([5, 7, 6], [false, false, false]),
    ([4, 3, 3], [true, true, true]),
    ([5, 4, 4], [false, true, true]),
];

fn stencil(n: [usize; 3], aperiodic: [bool; 3], sinc_thres: f32) -> Stencil {
    super::build_stencil(
        super::config(1.5, 2.5, [14.0, 9.0, 7.0], n, aperiodic),
        sinc_thres,
        Execution::Serial,
    )
}

fn cases() -> Vec<Stencil> {
    let mut all = Vec::new();
    for &(n, aperiodic) in GRIDS.iter() {
        for &sinc_thres in [0.0, 12.0].iter() {
            all.push(stencil(n, aperiodic, sinc_thres));
        }
    }
    all
}

fn neg(i: usize, n: usize) -> usize {
    (n - i) % n
}

fn spectra(stencil: &Stencil, seed: u64, parallel: bool) -> [Array3<Complex32>; 3] {
    let (u, v, w) = stencil.generate_velocity_spectra(AE, seed, parallel.into());
    [u, v, w]
}

fn peak(f: &Array3<Complex32>) -> f32 {
    f.iter().map(|v| v.norm()).fold(0.0, f32::max)
}

#[test]
fn boundary_planes_are_hermitian_and_serial_matches_parallel() {
    for stencil in cases() {
        let serial = spectra(&stencil, 3, false);
        let parallel = spectra(&stencil, 3, true);
        for (f, g) in serial.iter().zip(parallel.iter()) {
            let scale = peak(f);
            assert!(f
                .iter()
                .zip(g.iter())
                .all(|(a, b)| (a - b).norm() <= 1e-5 * scale));
            assert_eq!(f[[0, 0, 0]], Complex32::new(0.0, 0.0));

            let (nx, ny, nzh) = f.dim();
            for iz in [0, nzh - 1] {
                let plane = f.index_axis(Axis(2), iz);
                assert!(plane.iter().any(|v| v.norm() > 1e-3 * scale));
                for ((i, j), &value) in plane.indexed_iter() {
                    let partner = plane[[neg(i, nx), neg(j, ny)]].conj();
                    assert!(
                        (value - partner).norm() <= 1e-6 * scale,
                        "{:?} plane {} at {:?}: {} vs {}",
                        f.dim(),
                        iz,
                        (i, j),
                        value,
                        partner
                    );
                }
            }
        }
    }
}

#[test]
fn half_spectrum_survives_an_fft_round_trip() {
    for stencil in cases() {
        for f in spectra(&stencil, 4, false).iter() {
            let field = irfft3d(&mut f.clone());
            let back = Execution::Serial.rfft3d(&mut field.clone());
            let scale = peak(f);
            for ((index, a), b) in f.indexed_iter().zip(back.iter()) {
                assert!(
                    (a - b).norm() <= 1e-4 * scale,
                    "{:?} at {:?}: {} vs {}",
                    f.dim(),
                    index,
                    a,
                    b
                );
            }
        }
    }
}

#[test]
fn spectrum_is_divergence_free_away_from_nyquist() {
    for &(n, aperiodic) in GRIDS.iter() {
        let stencil = stencil(n, aperiodic, 0.0);
        let [nx, ny, nz] = stencil.config().extended_shape();
        let [lx, ly, lz] = stencil.config().extended_lengths();
        let (kx, ky, kz) = freq_components([lx, ly, lz], [nx, ny, nz]);
        let [u, v, w] = spectra(&stencil, 5, false);
        let scale = peak(&u).max(peak(&v)).max(peak(&w));
        for ((i, j, k), &a) in u.indexed_iter() {
            if 2 * i == nx || 2 * j == ny || 2 * k == nz {
                continue;
            }
            let divergence = a * kx[i] + v[[i, j, k]] * ky[j] + w[[i, j, k]] * kz[k];
            let norm = (kx[i] * kx[i] + ky[j] * ky[j] + kz[k] * kz[k]).sqrt();
            assert!(divergence.norm() <= 1e-5 * norm * scale);
        }
    }
}

/// Mode classes on which the covariance is checked separately.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    Interior,
    BoundaryPair,
    NyquistAlias,
    SelfConjugate,
}

fn class(index: (usize, usize, usize), shape: (usize, usize, usize)) -> Option<Class> {
    let ((i, j, k), (nx, ny, nzh)) = (index, shape);
    if index == (0, 0, 0) {
        None
    } else if k != 0 && k != nzh - 1 {
        Some(Class::Interior)
    } else if neg(i, nx) == i && neg(j, ny) == j {
        Some(Class::SelfConjugate)
    } else if 2 * i == nx || 2 * j == ny {
        Some(Class::NyquistAlias)
    } else {
        Some(Class::BoundaryPair)
    }
}

/// `E[H_a conj(H_b)]` of the real field's spectrum `H`: `s^2 D D^T` with
/// `s^2 = ae (2 pi)^3 / V N^2`; on the boundary planes the average with the
/// conjugate partner, which only differs from `D D^T` at Nyquist aliases.
fn target(stencil: &Stencil, a: usize, b: usize) -> Array3<f64> {
    let c = stencil.spectral_covariance_grid(a, b);
    let [nx, ny, nz] = stencil.config().extended_shape();
    let volume: f32 = stencil.config().extended_lengths().iter().product();
    let n = (nx * ny * nz) as f64;
    let scale = AE as f64 * (2.0 * std::f64::consts::PI).powi(3) / volume as f64 * n * n;
    let nzh = nz / 2 + 1;
    Array3::from_shape_fn(c.dim(), |(i, j, k)| {
        let value = if k == 0 || k == nzh - 1 {
            0.5 * (c[[i, j, k]] + c[[neg(i, nx), neg(j, ny), k]])
        } else {
            c[[i, j, k]]
        };
        scale * value as f64
    })
}

/// Mean and standard error of the per-seed values.
fn mean_and_error(values: &[f64]) -> (f64, f64) {
    let m = values.len() as f64;
    let mean = values.iter().sum::<f64>() / m;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0);
    (mean, (var / m).sqrt())
}

#[test]
#[allow(clippy::needless_range_loop)] // `seed` is also the generator seed
fn field_spectrum_matches_the_discrete_covariance() {
    let seeds = 800;
    for stencil in cases() {
        let targets: Vec<Array3<f64>> =
            PAIRS.iter().map(|&(a, b)| target(&stencil, a, b)).collect();
        let shape = targets[0].dim();
        let classes = [
            Class::Interior,
            Class::BoundaryPair,
            Class::NyquistAlias,
            Class::SelfConjugate,
        ];
        // Per seed, class and pair: sum of Re(H_a conj H_b) T_ab over the class.
        let mut projections = vec![vec![vec![0.0; seeds]; PAIRS.len()]; classes.len()];
        for seed in 0..seeds {
            let fields: Vec<Array3<Complex32>> = spectra(&stencil, seed as u64, false)
                .iter()
                .map(|f| Execution::Serial.rfft3d(&mut irfft3d(&mut f.clone())))
                .collect();
            for (p, &(a, b)) in PAIRS.iter().enumerate() {
                for (index, &t) in targets[p].indexed_iter() {
                    if let Some(c) = class(index, shape) {
                        let h = fields[a][index] * fields[b][index].conj();
                        let ci = classes.iter().position(|&x| x == c).unwrap();
                        projections[ci][p][seed] += h.re as f64 * t;
                    }
                }
            }
        }
        for (ci, &c) in classes.iter().enumerate() {
            for (p, &pair) in PAIRS.iter().enumerate() {
                let norm: f64 = targets[p]
                    .indexed_iter()
                    .filter(|&(index, _)| class(index, shape) == Some(c))
                    .map(|(_, t)| t * t)
                    .sum();
                let auto: f64 = targets[0]
                    .indexed_iter()
                    .filter(|&(index, _)| class(index, shape) == Some(c))
                    .map(|(_, t)| t * t)
                    .sum();
                if norm <= 1e-6 * auto || norm == 0.0 {
                    continue;
                }
                let ratios: Vec<f64> = projections[ci][p].iter().map(|v| v / norm).collect();
                let (mean, error) = mean_and_error(&ratios);
                // Cross terms are noisy relative to their own size.
                if pair.0 == pair.1 {
                    assert!(
                        error < 0.1,
                        "{:?} {:?} {:?}: error {}",
                        shape,
                        c,
                        pair,
                        error
                    );
                }
                assert!(
                    (mean - 1.0).abs() < 5.0 * error + 0.01,
                    "{:?} {:?} {:?}: ratio {} +- {}",
                    shape,
                    c,
                    pair,
                    mean,
                    error
                );
            }
        }
    }
}

#[test]
fn spatial_covariance_matches_the_covariance_kernel() {
    let seeds = 100;
    for &(n, aperiodic) in GRIDS.iter() {
        let stencil = stencil(n, aperiodic, 12.0);
        let [nx, ny, nz] = stencil.config().extended_shape();
        let volume: f32 = stencil.config().extended_lengths().iter().product();
        let n_total = (nx * ny * nz) as f64;
        let scale = AE as f64 * (2.0 * std::f64::consts::PI).powi(3) / volume as f64 * n_total;
        let lags = [[0, 0, 0], [1, 0, 0], [0, 1, 1]];
        let kernels: Vec<Array3<f32>> = PAIRS
            .iter()
            .map(|&(a, b)| {
                // The generated fields have no mean mode.
                let mut c = stencil
                    .spectral_covariance_grid(a, b)
                    .mapv(|v| Complex32::new(v, 0.0));
                c[[0, 0, 0]] = Complex32::new(0.0, 0.0);
                irfft3d(&mut c)
            })
            .collect();
        let fields: Vec<[Array3<f32>; 3]> = (0..seeds)
            .map(|seed| spectra(&stencil, seed, false).map(|mut f| irfft3d(&mut f)))
            .collect();
        for (p, &(a, b)) in PAIRS.iter().enumerate() {
            for lag in lags.iter() {
                let expected = scale * kernels[p][[lag[0], lag[1], lag[2]]] as f64;
                let values: Vec<f64> = fields
                    .iter()
                    .map(|f| {
                        let mut sum = 0.0;
                        for ((i, j, k), &x) in f[a].indexed_iter() {
                            let y = f[b][[
                                (i + nx - lag[0]) % nx,
                                (j + ny - lag[1]) % ny,
                                (k + nz - lag[2]) % nz,
                            ]];
                            sum += x as f64 * y as f64;
                        }
                        sum / n_total
                    })
                    .collect();
                let (mean, error) = mean_and_error(&values);
                let variance = scale * kernels[0][[0, 0, 0]] as f64;
                assert!(error < 0.05 * variance);
                assert!(
                    (mean - expected).abs() < 5.0 * error + 1e-3 * variance,
                    "{:?} {:?} lag {:?}: {} vs {} +- {}",
                    (nx, ny, nz),
                    (a, b),
                    lag,
                    mean,
                    expected,
                    error
                );
            }
        }
    }
}

/// Solves the small dense system `a x = b` by Gaussian elimination.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            let pivot_row = a[col].clone();
            for k in col..n {
                a[row][k] -= f * pivot_row[k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    x
}

/// Constrained fields on grid nodes against dense Gaussian conditioning
/// with the covariance of the generated field: the conditional mean (the
/// response to the constraint values, which is exact for one seed) and the
/// conditional covariance (over seeds).
#[test]
#[allow(clippy::needless_range_loop)] // `seed` is also the generator seed
fn constrained_field_has_the_conditional_mean_and_covariance() {
    let stencil = super::build_stencil(
        super::config(3.0, 2.5, [6.0, 4.0, 4.0], [6, 4, 4], [true; 3]),
        12.0,
        Execution::Serial,
    );
    let [nx, ny, nz] = stencil.config().extended_shape();
    let volume: f32 = stencil.config().extended_lengths().iter().product();
    let scale =
        AE as f64 * (2.0 * std::f64::consts::PI).powi(3) / volume as f64 * (nx * ny * nz) as f64;
    // Covariance `E[u_a(x) u_b(y)] = kernel[a][b](x - y)` without the mean mode.
    let kernels: Vec<Vec<Array3<f32>>> = (0..3)
        .map(|a| {
            (0..3)
                .map(|b| {
                    let mut c = stencil
                        .spectral_covariance_grid(a, b)
                        .mapv(|v| Complex32::new(v, 0.0));
                    c[[0, 0, 0]] = Complex32::new(0.0, 0.0);
                    irfft3d(&mut c)
                })
                .collect()
        })
        .collect();
    let cov = |a: usize, b: usize, x: [usize; 3], y: [usize; 3]| {
        let lag = [
            (x[0] + nx - y[0]) % nx,
            (x[1] + ny - y[1]) % ny,
            (x[2] + nz - y[2]) % nz,
        ];
        scale * kernels[a][b][lag] as f64
    };

    let nodes = [[1, 1, 1], [3, 2, 2], [2, 3, 0], [4, 1, 3]];
    let directions = [
        [1.0, 0.0, 0.0],
        [0.6, 0.0, 0.8],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let values = [1.0, -0.5, 0.7, 0.3];
    let build = |values: [f32; 4]| {
        let constraints = (0..4)
            .map(|i| {
                let x = nodes[i].map(|v| v as f32);
                Constraint::new(x, directions[i], values[i]).unwrap()
            })
            .collect();
        ConstrainedStencil::try_new(
            stencil.clone(),
            constraints,
            ConstraintOptions {
                correlation_threshold: 0.0,
                spectral_compression_target: 0.0,
                refinement_iterations: 0,
            },
            Execution::Parallel,
        )
        .unwrap()
    };

    let obs_cov = |a: usize, x: [usize; 3], j: usize| -> f64 {
        (0..3)
            .map(|b| directions[j][b] as f64 * cov(a, b, x, nodes[j]))
            .sum()
    };
    let matrix: Vec<Vec<f64>> = (0..4)
        .map(|i| {
            (0..4)
                .map(|j| {
                    (0..3)
                        .map(|a| directions[i][a] as f64 * obs_cov(a, nodes[i], j))
                        .sum()
                })
                .collect()
        })
        .collect();
    let weights = solve(matrix.clone(), values.iter().map(|&v| v as f64).collect());
    let [p, q, r] = stencil.config().grid_shape;
    let mut mean = vec![Array3::<f64>::zeros((p, q, r)); 3];
    let mut variance = vec![Array3::<f64>::zeros((p, q, r)); 3];
    let mut uw = Array3::<f64>::zeros((p, q, r));
    for ((i, j, k), _) in Array3::<f64>::zeros((p, q, r)).indexed_iter() {
        let x = [i, j, k];
        let c: Vec<Vec<f64>> = (0..3)
            .map(|a| (0..4).map(|n| obs_cov(a, x, n)).collect())
            .collect();
        let reduced: Vec<Vec<f64>> = c
            .iter()
            .map(|ca| solve(matrix.clone(), ca.clone()))
            .collect();
        let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
        for a in 0..3 {
            mean[a][x] = dot(&c[a], &weights);
            variance[a][x] = cov(a, a, x, x) - dot(&c[a], &reduced[a]);
        }
        uw[x] = cov(0, 2, x, x) - dot(&c[0], &reduced[2]);
    }

    let constrained = build(values);
    let zero = build([0.0; 4]);
    let (u, v, w) = constrained.generate_turbulence(AE, 11, Execution::Serial);
    let (u0, v0, w0) = zero.generate_turbulence(AE, 11, Execution::Serial);
    let peak = mean
        .iter()
        .flat_map(|m| m.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, (f, f0)) in [(u, u0), (v, v0), (w, w0)].iter().enumerate() {
        for ((x, &s), &t) in f.indexed_iter().zip(f0.iter()) {
            let response = s as f64 - t as f64;
            assert!(
                (response - mean[a][x]).abs() < 1e-3 * peak,
                "component {} at {:?}: {} vs {}",
                a,
                x,
                response,
                mean[a][x]
            );
        }
    }

    let seeds = 400;
    let mut sums = vec![vec![0.0; seeds]; 4];
    for seed in 0..seeds {
        let (u, v, w) = constrained.generate_turbulence(AE, seed as u64, Execution::Serial);
        let fields = [u, v, w];
        for (x, _) in fields[0].indexed_iter() {
            let r: Vec<f64> = (0..3).map(|a| fields[a][x] as f64 - mean[a][x]).collect();
            for a in 0..3 {
                sums[a][seed] += r[a] * r[a];
            }
            sums[3][seed] += r[0] * r[2];
        }
    }
    let expected = [
        variance[0].sum(),
        variance[1].sum(),
        variance[2].sum(),
        uw.sum(),
    ];
    for (s, &e) in sums.iter().zip(expected.iter()) {
        let (m, error) = mean_and_error(s);
        assert!(error < 0.05 * expected[0]);
        assert!(
            (m - e).abs() < 5.0 * error,
            "conditional covariance {} vs {} +- {}",
            m,
            e,
            error
        );
    }
}
