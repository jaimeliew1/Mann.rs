#![allow(non_snake_case)]
#![cfg(test)]

use crate::{Execution, Stencil, StencilConfig};

fn config(
    length_scale: f32,
    gamma: f32,
    box_lengths: [f32; 3],
    grid_shape: [usize; 3],
    aperiodic_axes: [bool; 3],
) -> StencilConfig {
    StencilConfig {
        length_scale,
        gamma,
        box_lengths,
        grid_shape,
        aperiodic_axes,
    }
}

fn build_stencil(config: StencilConfig, sinc_threshold: f32, execution: Execution) -> Stencil {
    Stencil::try_new(config, sinc_threshold, execution).unwrap()
}

mod unit {
    use crate::tensors::*;
    use crate::*;
    static TOL: f32 = 1e-5;

    #[test]
    fn test_vonkarman_spectrum() {
        let ae = 2.0;
        let k = 2.0;
        let L = 2.0;

        let correct = 0.530_535_76;
        let ans = tensors::vonkarman_spectrum(ae, k, L);

        assert!((ans - correct).abs() < TOL);
    }

    #[test]
    fn test_lifetime_approx() {
        let kL = 1.0;
        let correct = 1.234_123_3;

        let ans = tensors::lifetime_approx(kL);

        assert!((ans - correct).abs() < TOL);
    }

    #[test]
    fn test_isotropic_tensor() {
        let ae: f32 = 1.0;
        let L: f32 = 1.0;
        let K = &[1.0, 2.0, 3.0];

        let correct = [
            [4.813_654_5e-4, -7.405_622_5e-5, -1.110_843_4e-4],
            [-7.405_622_5e-5, 3.702_811e-4, -2.221_686_7e-4],
            [-1.110_843_4e-4, -2.221_686_7e-4, 1.851_405_5e-4],
        ];
        let ans: Array2<f32> = IsotropicTensor::new(ae, L).tensor(K);
        ans.into_iter()
            .zip(correct.iter().flatten())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }
    #[test]
    fn test_sqrt_isotropic_tensor() {
        let ae: f32 = 1.0;
        let L: f32 = 1.0;
        let K = &[1.0, 2.0, 3.0];

        let correct = [
            [0., 0.01825522, -0.01217015],
            [-0.01825522, 0., 0.00608507],
            [0.01217015, -0.00608507, 0.],
        ];
        let ans: Array2<f32> = IsotropicTensor::new(ae, L).decomp(K);
        ans.into_iter()
            .zip(correct.iter().flatten())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }
    #[test]
    fn test_sheared_transform() {
        let gamma = 1.0;
        let ae: f32 = 1.0;
        let L: f32 = 1.0;
        let K = &[1.0, 2.0, 3.0];

        let correct = [
            [1., 0., -0.40395476],
            [0., 1., 0.12190881],
            [0., 0., 1.195048],
        ];
        let ans: Array2<f32> = MannTensor::new(ae, L, gamma).sheared_transform(K);

        ans.into_iter()
            .zip(correct.iter().flatten())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }
    #[test]
    fn test_sheared_sqrt() {
        let gamma = 1.0;
        let ae: f32 = 1.0;
        let L: f32 = 1.0;
        let K = &[1.0, 2.0, 3.0];

        let correct = [
            [-0.0038791, 0.01838437, -0.0096028],
            [-0.01527416, -0.00058533, 0.0048014],
            [0.0114758, -0.0057379, 0.],
        ];
        let ans: Array2<f32> = MannTensor::new(ae, L, gamma).decomp(K);
        ans.into_iter()
            .zip(correct.iter().flatten())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }
    #[test]
    fn test_sheared() {
        let gamma = 1.0;
        let ae: f32 = 1.0;
        let L: f32 = 1.0;
        let K = &[1.0, 2.0, 3.0];

        let correct = [
            [4.452_460_9e-4, 2.382_084_9e-6, -1.500_034_1e-4],
            [2.382_084_9e-6, 2.566_958_7e-4, -1.719_246e-4],
            [-1.500_034_1e-4, -1.719_246e-4, 1.646_175_4e-4],
        ];
        let ans: Array2<f32> = MannTensor::new(ae, L, gamma).tensor(K);
        ans.into_iter()
            .zip(correct.iter().flatten())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_freq_components_even() {
        let (Lx, Ly, Lz) = (10.0, 20.0, 30.0);
        let (Nx, Ny, Nz) = (10, 10, 10);
        let (Kx, Ky, Kz): (Array1<f32>, Array1<f32>, Array1<f32>) =
            stencil::freq_components([Lx, Ly, Lz], [Nx, Ny, Nz]);
        let ans_Kx = [
            0.,
            0.62831855,
            1.256_637_1,
            1.884_955_6,
            2.513_274_2,
            -std::f32::consts::PI,
            -2.513_274_2,
            -1.884_955_6,
            -1.256_637_1,
            -0.62831855,
        ];
        let ans_Ky = [
            0.,
            0.31415927,
            0.62831855,
            0.942_477_8,
            1.256_637_1,
            -1.570_796_4,
            -1.256_637_1,
            -0.942_477_8,
            -0.62831855,
            -0.31415927,
        ];
        let ans_Kz = [
            0.,
            0.20943952,
            0.41887903,
            0.62831855,
            0.83775806,
            std::f32::consts::FRAC_PI_3,
        ];
        Kx.into_iter()
            .zip(ans_Kx.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
        Ky.into_iter()
            .zip(ans_Ky.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
        Kz.into_iter()
            .zip(ans_Kz.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_fftfreq_standard() {
        let arr: Array1<f32> = stencil::fftfreq(10, 1.0);
        let expected = [0.0, 0.1, 0.2, 0.3, 0.4, -0.5, -0.4, -0.3, -0.2, -0.1];
        arr.into_iter()
            .zip(expected.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_rfftfreq_standard() {
        let arr: Array1<f32> = stencil::rfftfreq(10, 1.0);
        let expected = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5];
        arr.into_iter()
            .zip(expected.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_get_axes_fft_grid_spacing() {
        let p = StencilConfig {
            length_scale: 1.0,
            gamma: 0.0,
            box_lengths: [10.0, 20.0, 30.0],
            grid_shape: [10, 10, 10],
            aperiodic_axes: [false; 3],
        };
        let (x, y, z) = p.axes();
        assert_eq!(x[0], 0.0);
        assert_eq!(x[9], 9.0);
        assert_eq!(y[9], 18.0);
        assert_eq!(z[9], 27.0);
        assert!((x[1] - x[0] - p.box_lengths[0] / p.grid_shape[0] as f32).abs() < TOL);
        assert!((y[1] - y[0] - p.box_lengths[1] / p.grid_shape[1] as f32).abs() < TOL);
        assert!((z[1] - z[0] - p.box_lengths[2] / p.grid_shape[2] as f32).abs() < TOL);
    }

    #[test]
    fn test_constrained_stencil_preserves_constraint_point() {
        let stencil = Stencil::try_new(
            StencilConfig {
                length_scale: 1.0,
                gamma: 0.0,
                box_lengths: [10.0; 3],
                grid_shape: [8; 3],
                aperiodic_axes: [false; 3],
            },
            0.0,
            Execution::Serial,
        )
        .unwrap();
        let ae = 1.0;
        let seed = 42;
        let (U, _, _) = stencil.generate_turbulence(ae, seed, Execution::Serial);
        let (x, y, z) = stencil.config().axes();

        let ix = 1;
        let iy = 2;
        let iz = 3;
        let constraint = Constraint::u([x[ix], y[iy], z[iz]], U[[ix, iy, iz]]).unwrap();
        let constrained = ConstrainedStencil::try_new(
            stencil.clone(),
            vec![constraint],
            ConstraintOptions {
                correlation_threshold: 0.0,
                spectral_compression_target: 0.0,
                refinement_iterations: 5,
            },
            Execution::Parallel,
        )
        .unwrap();
        let (U_constrained, _, _) = constrained.generate_turbulence(ae, seed, Execution::Serial);

        assert!((U_constrained[[ix, iy, iz]] - U[[ix, iy, iz]]).abs() < 1e-5);
    }

    #[test]
    fn test_axes_fft_box_convention() {
        let p = StencilConfig {
            length_scale: 1.0,
            gamma: 0.0,
            box_lengths: [10.0, 20.0, 30.0],
            grid_shape: [10, 11, 12],
            aperiodic_axes: [false; 3],
        };
        let (x, y, z) = p.axes();
        let [lx, ly, lz] = p.box_lengths;
        let [nx, ny, nz] = p.grid_shape;

        assert_eq!(x.len(), nx);
        assert_eq!(y.len(), ny);
        assert_eq!(z.len(), nz);

        assert!((x[0] - 0.0).abs() < TOL);
        assert!((x[nx - 1] - lx * (nx - 1) as f32 / nx as f32).abs() < TOL);
        assert!((x[1] - x[0] - lx / nx as f32).abs() < TOL);

        assert!((y[0] - 0.0).abs() < TOL);
        assert!((y[ny - 1] - ly * (ny - 1) as f32 / ny as f32).abs() < TOL);
        assert!((y[1] - y[0] - ly / ny as f32).abs() < TOL);

        assert!((z[0] - 0.0).abs() < TOL);
        assert!((z[nz - 1] - lz * (nz - 1) as f32 / nz as f32).abs() < TOL);
        assert!((z[1] - z[0] - lz / nz as f32).abs() < TOL);
    }

    #[test]
    fn test_linear_wave_numbers_physical_box() {
        let p = StencilConfig {
            length_scale: 1.0,
            gamma: 0.0,
            box_lengths: [10.0, 20.0, 30.0],
            grid_shape: [10, 10, 10],
            aperiodic_axes: [false; 3],
        };
        let (kx, ky, kz) = p.linear_wave_numbers();
        let [nx, ny, nz] = p.grid_shape;

        assert_eq!(kx.len(), nx);
        assert_eq!(ky.len(), ny);
        assert_eq!(kz.len(), nz / 2 + 1);
        assert!((kx[1] - 0.1).abs() < TOL);
        assert!((ky[1] - 0.05).abs() < TOL);
        assert!((kz[1] - 1.0 / 30.0).abs() < TOL);
        assert!((kx[nx - 1] + 0.1).abs() < TOL);
    }

    #[test]
    fn test_aperiodic_linear_wave_numbers_physical_box() {
        let p = StencilConfig {
            length_scale: 1.0,
            gamma: 0.0,
            box_lengths: [10.0, 20.0, 30.0],
            grid_shape: [10, 10, 10],
            aperiodic_axes: [true, false, false],
        };

        let (kx, ky, kz) = p.aperiodic_linear_wave_numbers();
        let [nx, ny, nz] = p.grid_shape;
        let Nx_ext = 2 * nx - 1;

        assert_eq!(kx.len(), Nx_ext);
        assert_eq!(ky.len(), ny);
        assert_eq!(kz.len(), nz / 2 + 1);
        assert!((kx[1] - 1.0 / Nx_ext as f32).abs() < TOL);
        assert!((kx[Nx_ext - 1] + 1.0 / Nx_ext as f32).abs() < TOL);
        assert!((ky[1] - 0.05).abs() < TOL);
        assert!((kz[1] - 1.0 / 30.0).abs() < TOL);
    }

    #[test]
    fn test_distance_matrix() {
        let x: Array1<f32> = array![1.0, 2.0, 4.0];

        let expected: Array2<f32> = array![[0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [3.0, 2.0, 0.0]];
        let ans: Array2<f32> = numerics::distance_matrix(&x);
        ans.into_iter()
            .zip(expected.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    /// Independent reference: forward DFT of the real field, evaluated as a
    /// trigonometric series with signed modes (Nyquist split as a cosine).
    fn dft_reference(field: &Array3<f32>, dx: [f32; 3], x: [f32; 3]) -> f64 {
        let (nx, ny, nz) = field.dim();
        let n = [nx, ny, nz];
        let tau = 2.0 * std::f64::consts::PI;
        let signed = |i: usize, n: usize| {
            if i <= (n - 1) / 2 {
                i as f64
            } else {
                i as f64 - n as f64
            }
        };
        let mut total = 0.0;
        for m in 0..nx * ny * nz {
            let im = [m / (ny * nz), (m / nz) % ny, m % nz];
            let mut coefficient = num::Complex::<f64>::new(0.0, 0.0);
            for (idx, &value) in field.indexed_iter() {
                let angle = -tau
                    * (0..3)
                        .map(|a| {
                            [idx.0, idx.1, idx.2][a] as f64 * signed(im[a], n[a]) / n[a] as f64
                        })
                        .sum::<f64>();
                coefficient += num::Complex::from_polar(value as f64, angle);
            }
            total += series_term(coefficient, im, n, dx, x);
        }
        total / (nx * ny * nz) as f64
    }

    /// Series term with every Nyquist axis replaced by its cosine.
    fn series_term(
        coefficient: num::Complex<f64>,
        im: [usize; 3],
        n: [usize; 3],
        dx: [f32; 3],
        x: [f32; 3],
    ) -> f64 {
        let tau = 2.0 * std::f64::consts::PI;
        let mut term = coefficient;
        for a in 0..3 {
            let mode = if im[a] <= (n[a] - 1) / 2 {
                im[a] as f64
            } else {
                im[a] as f64 - n[a] as f64
            };
            let angle = tau * mode * x[a] as f64 / (n[a] as f64 * dx[a] as f64);
            term *= if n[a].is_multiple_of(2) && im[a] == n[a] / 2 {
                num::Complex::new(angle.cos(), 0.0)
            } else {
                num::Complex::from_polar(1.0, angle)
            };
        }
        term.re
    }

    fn periodic_trilinear(field: &Array3<f32>, dx: [f32; 3], x: [f32; 3]) -> f64 {
        let n = field.dim();
        let n = [n.0, n.1, n.2];
        let base: Vec<(usize, f64)> = (0..3)
            .map(|a| {
                let g = x[a] as f64 / dx[a] as f64;
                (g.floor() as usize, g - g.floor())
            })
            .collect();
        let mut total = 0.0;
        for corner in 0..8 {
            let mut weight = 1.0;
            let mut idx = [0; 3];
            for a in 0..3 {
                let up = (corner >> a) & 1;
                weight *= if up == 1 { base[a].1 } else { 1.0 - base[a].1 };
                idx[a] = (base[a].0 + up) % n[a];
            }
            total += weight * field[[idx[0], idx[1], idx[2]]] as f64;
        }
        total
    }

    fn test_spectrum(dim: (usize, usize, usize), phase: f32) -> Array3<numpy::Complex32> {
        Array3::from_shape_fn(dim, |(i, j, k)| {
            let s = (i * 7 + j * 3 + k * 5) as f32 + phase;
            numpy::Complex32::new(s.sin(), (1.7 * s).cos())
        })
    }

    #[test]
    fn test_fourier_observation_matches_irfft_and_dft() {
        let direction = [0.3_f32, -0.5, 0.8];
        let norm = direction.iter().map(|c| c * c).sum::<f32>().sqrt();
        let direction = direction.map(|c| c / norm);
        let dx = [0.5_f32, 0.7, 1.3];

        // Even and odd lengths in x and y, even only in z (as irfft3d requires).
        for dim in [(4, 6, 4), (5, 3, 6), (4, 5, 2)] {
            let spectra = [
                test_spectrum((dim.0, dim.1, dim.2 / 2 + 1), 0.1),
                test_spectrum((dim.0, dim.1, dim.2 / 2 + 1), 1.3),
                test_spectrum((dim.0, dim.1, dim.2 / 2 + 1), 2.9),
            ];
            let fields: Vec<Array3<f32>> = spectra
                .iter()
                .map(|s| crate::fft::irfft3d(&mut s.clone()))
                .collect();
            let refs = [&spectra[0], &spectra[1], &spectra[2]];
            let projected =
                &fields[0] * direction[0] + &fields[1] * direction[1] + &fields[2] * direction[2];

            for ((i, j, k), &value) in projected.indexed_iter() {
                let x = [i as f32 * dx[0], j as f32 * dx[1], k as f32 * dx[2]];
                let obs = constraint_system::fourier_observation(refs, dx, x, direction);
                assert!(
                    (obs - value).abs() < TOL,
                    "{:?} {:?}: {} vs {}",
                    dim,
                    (i, j, k),
                    obs,
                    value
                );
            }

            for x in [[0.3_f32, 0.4, 0.9], [0.9, 1.5, 2.2], [1.7, 0.2, 0.1]] {
                let obs = constraint_system::fourier_observation(refs, dx, x, direction) as f64;
                let reference: f64 = (0..3)
                    .map(|c| direction[c] as f64 * dft_reference(&fields[c], dx, x))
                    .sum();
                assert!(
                    (obs - reference).abs() < 1e-4,
                    "{:?} {:?}: {} vs {}",
                    dim,
                    x,
                    obs,
                    reference
                );
            }
        }
    }

    #[test]
    fn test_fourier_observation_differs_from_trilinear_off_grid() {
        let dx = [0.5_f32, 0.7, 1.3];
        let spectrum = test_spectrum((6, 6, 4), 0.4);
        let zero = Array3::zeros(spectrum.dim());
        let field = crate::fft::irfft3d(&mut spectrum.clone());
        let x = [0.77_f32, 1.1, 1.9];
        let obs = constraint_system::fourier_observation(
            [&spectrum, &zero, &zero],
            dx,
            x,
            [1.0, 0.0, 0.0],
        );
        let trilinear = periodic_trilinear(&field, dx, x);
        assert!((obs as f64 - trilinear).abs() > 1e-3);
    }

    #[test]
    fn test_fourier_observation_matches_aperiodic_extended_field() {
        let stencil = super::build_stencil(
            super::config(1.0, 1.0, [4.0, 3.0, 4.0], [4, 3, 4], [true; 3]),
            0.0,
            Execution::Serial,
        );
        let [nx, ny, nz] = stencil.config().grid_shape;
        let [lx, ly, lz] = stencil.config().box_lengths;
        let dx = [lx / nx as f32, ly / ny as f32, lz / nz as f32];
        let (u_f, v_f, w_f) = stencil.generate_velocity_spectra(0.2, 7, Execution::Serial);
        let (u, _, w) = stencil.generate_turbulence(0.2, 7, Execution::Serial);
        let direction = [0.6_f32, 0.0, 0.8];

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let x = [i as f32 * dx[0], j as f32 * dx[1], k as f32 * dx[2]];
                    let obs = constraint_system::fourier_observation(
                        [&u_f, &v_f, &w_f],
                        dx,
                        x,
                        direction,
                    );
                    let expected = 0.6 * u[[i, j, k]] + 0.8 * w[[i, j, k]];
                    assert!(
                        (obs - expected).abs() < TOL,
                        "{:?}: {} vs {}",
                        (i, j, k),
                        obs,
                        expected
                    );
                }
            }
        }
    }
}

mod generation_baseline {
    use crate::*;
    use ndarray::prelude::*;
    use numpy::Complex32;

    /// Sum of squares and a sum weighted by the position of each entry, so that a
    /// permuted array (an axis-order mistake) changes the checksum.
    fn checksum<'a, T: 'a>(array: &'a Array3<T>, parts: impl Fn(&T) -> (f64, f64)) -> [f64; 2] {
        let (nx, ny, nz) = array.dim();
        let n = (nx * ny * nz) as f64;
        let (mut squares, mut weighted) = (0.0, 0.0);
        for ((i, j, k), value) in array.indexed_iter() {
            let (power, signed) = parts(value);
            squares += power;
            weighted += signed * ((i + 1) * (2 * j + 1) * (3 * k + 1)) as f64;
        }
        [squares / n, weighted / n]
    }

    fn real(f: &Array3<f32>) -> [f64; 2] {
        checksum(f, |&v| ((v as f64).powi(2), v as f64))
    }

    fn complex(f: &Array3<Complex32>) -> [f64; 2] {
        checksum(f, |v| {
            ((v.norm_sqr() as f64), v.re as f64 + 0.5 * v.im as f64)
        })
    }

    /// Periodic, mixed and fully aperiodic grids with odd and even sizes.
    const GRIDS: [([bool; 3], [usize; 3]); 3] = [
        ([false, false, false], [7, 5, 6]),
        ([true, false, true], [7, 5, 5]),
        ([true, true, true], [6, 5, 4]),
    ];

    /// Fingerprints of the partial spectra (U, V, W) and the cropped fields.
    fn fingerprints(parallel: bool) -> Vec<[f64; 12]> {
        let mut all = Vec::new();
        for (aperiodic, n) in GRIDS.iter() {
            for sinc_thres in [0.0, 12.0].iter() {
                let stencil = super::build_stencil(
                    super::config(1.5, 2.5, [14.0, 9.0, 7.0], *n, *aperiodic),
                    *sinc_thres,
                    Execution::from(parallel),
                );
                let (uf, vf, wf) = stencil.generate_velocity_spectra(0.3, 17, parallel.into());
                let (u, v, w) = stencil.generate_turbulence(0.3, 17, parallel.into());
                let mut row = [0.0; 12];
                let parts = [
                    complex(&uf),
                    complex(&vf),
                    complex(&wf),
                    real(&u),
                    real(&v),
                    real(&w),
                ];
                for (i, part) in parts.iter().enumerate() {
                    row[2 * i] = part[0];
                    row[2 * i + 1] = part[1];
                }
                all.push(row);
            }
        }
        all
    }

    /// Output with Hermitian boundary planes and the `N = nx ny nz` scale (seed
    /// 17, `ae = 0.3`): one row per grid and sinc threshold, in the order of
    /// `GRIDS` with sinc thresholds 0 and 12. The serial/parallel refactor kept
    /// the previous reference unchanged; the boundary-plane fix changed it.
    const REFERENCE: [[f64; 12]; 6] = [
        [
            1.319579438e+02,
            -2.128095146e+01,
            2.686948641e+01,
            4.467451311e+00,
            2.818240092e+01,
            -2.629829504e+01,
            4.703487250e-01,
            -3.305512037e+01,
            1.426570588e-01,
            1.055838043e+01,
            1.047591103e-01,
            8.439618922e+00,
        ],
        [
            4.272898172e+01,
            -6.517549102e+01,
            2.398326570e+01,
            -3.460887418e+01,
            1.548902697e+01,
            8.317202433e-01,
            2.033539559e-01,
            -1.490183462e+01,
            1.192989897e-01,
            -2.054339278e+00,
            6.938749761e-02,
            -1.565596801e+00,
        ],
        [
            1.123786097e+02,
            1.165597445e+02,
            7.610712863e+01,
            1.616338115e+02,
            7.310911139e+01,
            8.900717898e+01,
            1.913245830e-01,
            -8.575540364e+00,
            1.233458172e-01,
            4.983334185e+00,
            1.352096395e-01,
            -2.114312855e+01,
        ],
        [
            1.895742013e+02,
            -1.269248996e+02,
            9.476602709e+01,
            7.098357137e+01,
            7.221811512e+01,
            1.302842836e+02,
            2.654984505e-01,
            6.596554795e+00,
            1.450884565e-01,
            8.711558113e+00,
            1.215136401e-01,
            6.467226335e+00,
        ],
        [
            2.494593020e+02,
            1.257506864e+02,
            1.111839048e+02,
            1.091977661e+01,
            7.856787139e+01,
            3.804671709e+01,
            2.774140182e-01,
            1.800433270e+00,
            1.321978639e-01,
            1.387105379e+01,
            6.204822369e-02,
            -2.200681359e+00,
        ],
        [
            2.656386639e+02,
            2.468415888e+02,
            1.259733195e+02,
            9.530145370e+01,
            9.899634024e+01,
            2.053228051e+01,
            1.896884580e-01,
            -6.034518433e+00,
            1.093517757e-01,
            1.013413891e+01,
            7.903171488e-02,
            -1.156263888e+00,
        ],
    ];

    #[test]
    fn generation_matches_the_reference() {
        let serial = fingerprints(false);
        let parallel = fingerprints(true);
        for (i, expected) in REFERENCE.iter().enumerate() {
            for (j, &value) in expected.iter().enumerate() {
                let tolerance = 1e-5 * value.abs().max(1.0);
                assert!(
                    (serial[i][j] - value).abs() < tolerance,
                    "serial row {} entry {}: {} vs {}",
                    i,
                    j,
                    serial[i][j],
                    value
                );
                assert!(
                    (parallel[i][j] - value).abs() < tolerance,
                    "parallel row {} entry {}: {} vs {}",
                    i,
                    j,
                    parallel[i][j],
                    value
                );
            }
        }
    }

    #[test]
    fn fft_pipelines_agree_and_invert_on_non_cubic_grids() {
        for &(nx, ny, nz) in [(7, 5, 6), (4, 9, 8), (3, 2, 10)].iter() {
            let field = Array3::from_shape_fn((nx, ny, nz), |(i, j, k)| {
                ((i * 31 + j * 17 + k * 7) % 13) as f32 - 6.0 + 0.1 * i as f32
            });
            let serial = Execution::Serial.rfft3d(&mut field.clone());
            let parallel = Execution::Parallel.rfft3d(&mut field.clone());
            assert_eq!(serial.dim(), (nx, ny, nz / 2 + 1));
            for (a, b) in serial.iter().zip(parallel.iter()) {
                assert!((a - b).norm() < 1e-4);
            }
            let back = crate::fft::irfft3d(&mut serial.clone());
            let back_par = Execution::Parallel.irfft3d(&mut serial.clone());
            for ((a, b), c) in field.iter().zip(back.iter()).zip(back_par.iter()) {
                assert!((a - b).abs() < 1e-4 && (a - c).abs() < 1e-4);
            }
        }
    }
}

/// The discrete spectrum of generated fields: Hermitian boundary planes and the
/// covariance `ae (2 pi)^3 / V N^2 Phi(k)` of every mode of the real field.
mod discrete_spectrum {
    use crate::fft::irfft3d;
    use crate::stencil::freq_components;
    use crate::*;
    use ndarray::prelude::*;
    use numpy::Complex32;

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
        let scale = AE as f64 * (2.0 * std::f64::consts::PI).powi(3) / volume as f64
            * (nx * ny * nz) as f64;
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
}
