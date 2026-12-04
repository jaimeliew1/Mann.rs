#![allow(non_snake_case)]
#![cfg(test)]

mod tests {
    use crate::tensors::Tensors::*;
    use crate::*;
    static TOL: f32 = 1e-5;

    #[test]
    fn test_vonkarman_spectrum() {
        let ae = 2.0;
        let k = 2.0;
        let L = 2.0;

        let correct = 0.5305357774587827;
        let ans = tensors::vonkarman_spectrum(ae, k, L);

        assert!((ans - correct).abs() < TOL);
    }

    #[test]
    fn test_lifetime_approx() {
        let kL = 1.0;
        let correct = 1.2341234009393085;

        let ans = tensors::lifetime_approx(kL);

        assert!((ans - correct).abs() < TOL);
    }

    #[test]
    fn test_isotropic_tensor() {
        let ae: f32 = 1.0;
        let L: f32 = 1.0;
        let K = &[1.0, 2.0, 3.0];

        let correct = [
            [4.81365456e-04, -7.40562240e-05, -1.11084336e-04],
            [-7.40562240e-05, 3.70281120e-04, -2.22168672e-04],
            [-1.11084336e-04, -2.22168672e-04, 1.85140560e-04],
        ];
        let ans: Array2<f32> = Tensors::Isotropic::from_params(ae, L).tensor(K);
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
        let ans: Array2<f32> = Tensors::Isotropic::from_params(ae, L).decomp(K);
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
        let ans: Array2<f32> = Tensors::Sheared::from_params(ae, L, gamma).sheared_transform(K);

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
        let ans: Array2<f32> = Tensors::Sheared::from_params(ae, L, gamma).decomp(K);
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
            [4.45246082e-04, 2.38208492e-06, -1.50003417e-04],
            [2.38208492e-06, 2.56695868e-04, -1.71924607e-04],
            [-1.50003417e-04, -1.71924607e-04, 1.64617544e-04],
        ];
        let ans: Array2<f32> = Tensors::Sheared::from_params(ae, L, gamma).tensor(K);
        ans.into_iter()
            .zip(correct.iter().flatten())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_freq_components_even() {
        let (Lx, Ly, Lz) = (10.0, 20.0, 30.0);
        let (Nx, Ny, Nz) = (10, 10, 10);
        let (Kx, Ky, Kz): (Array1<f32>, Array1<f32>, Array1<f32>) =
            utilities::freq_components(Lx, Ly, Lz, Nx, Ny, Nz);
        let ans_Kx = [
            0.,
            0.62831855,
            1.25663710,
            1.88495565,
            2.51327419,
            -3.14159274,
            -2.51327419,
            -1.88495565,
            -1.25663710,
            -0.62831855,
        ];
        let ans_Ky = [
            0.,
            0.31415927,
            0.62831855,
            0.94247782,
            1.25663710,
            -1.57079637,
            -1.25663710,
            -0.94247782,
            -0.62831855,
            -0.31415927,
        ];
        let ans_Kz = [
            0., 0.20943952, 0.41887903, 0.62831855, 0.83775806, 1.04719758,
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
        let arr: Array1<f32> = utilities::fftfreq(10, 1.0);
        let expected = [0.0, 0.1, 0.2, 0.3, 0.4, -0.5, -0.4, -0.3, -0.2, -0.1];
        arr.into_iter()
            .zip(expected.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_rfftfreq_standard() {
        let arr: Array1<f32> = utilities::rfftfreq(10, 1.0);
        let expected = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5];
        arr.into_iter()
            .zip(expected.iter())
            .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    }

    #[test]
    fn test_get_axes_fft_grid_spacing() {
        let p = crate::unconstrained::StencilParams {
            L: 1.0,
            gamma: 0.0,
            Lx: 10.0,
            Ly: 20.0,
            Lz: 30.0,
            Nx: 10,
            Ny: 10,
            Nz: 10,
            aperiodic_x: false,
            aperiodic_y: false,
            aperiodic_z: false,
        };
        let (x, y, z) = p.get_axes();
        assert_eq!(x[0], 0.0);
        assert_eq!(x[9], 9.0);
        assert_eq!(y[9], 18.0);
        assert_eq!(z[9], 27.0);
        assert!((x[1] - x[0] - p.Lx / p.Nx as f32).abs() < TOL);
        assert!((y[1] - y[0] - p.Ly / p.Ny as f32).abs() < TOL);
        assert!((z[1] - z[0] - p.Lz / p.Nz as f32).abs() < TOL);
    }

    #[test]
    fn test_constrained_stencil_preserves_constraint_point() {
        let stencil = Stencil::from_params(
            1.0, 0.0, 10.0, 10.0, 10.0, 8, 8, 8, false, false, false, 0.0, false,
        );
        let ae = 1.0;
        let seed = 42;
        let (U, _, _) = stencil.turbulate(ae, seed, false);
        let (x, y, z) = stencil.p.get_axes();

        let ix = 1;
        let iy = 2;
        let iz = 3;
        let constraint = Constraint {
            x: x[ix],
            y: y[iy],
            z: z[iz],
            u: U[[ix, iy, iz]],
        };
        let constrained = ConstrainedStencil::new(stencil.clone(), vec![constraint], 0.0, 0.0);
        let (U_constrained, _, _) = constrained.turbulate(ae, seed, false);

        assert!((U_constrained[[ix, iy, iz]] - U[[ix, iy, iz]]).abs() < 1e-5);
    }

    #[test]
    fn test_axes_fft_box_convention() {
        let p = crate::unconstrained::StencilParams {
            L: 1.0,
            gamma: 0.0,
            Lx: 10.0,
            Ly: 20.0,
            Lz: 30.0,
            Nx: 10,
            Ny: 11,
            Nz: 12,
            aperiodic_x: false,
            aperiodic_y: false,
            aperiodic_z: false,
        };
        let (x, y, z) = p.get_axes();

        assert_eq!(x.len(), p.Nx);
        assert_eq!(y.len(), p.Ny);
        assert_eq!(z.len(), p.Nz);

        assert!((x[0] - 0.0).abs() < TOL);
        assert!((x[p.Nx - 1] - p.Lx * (p.Nx - 1) as f32 / p.Nx as f32).abs() < TOL);
        assert!((x[1] - x[0] - p.Lx / p.Nx as f32).abs() < TOL);

        assert!((y[0] - 0.0).abs() < TOL);
        assert!((y[p.Ny - 1] - p.Ly * (p.Ny - 1) as f32 / p.Ny as f32).abs() < TOL);
        assert!((y[1] - y[0] - p.Ly / p.Ny as f32).abs() < TOL);

        assert!((z[0] - 0.0).abs() < TOL);
        assert!((z[p.Nz - 1] - p.Lz * (p.Nz - 1) as f32 / p.Nz as f32).abs() < TOL);
        assert!((z[1] - z[0] - p.Lz / p.Nz as f32).abs() < TOL);
    }

    #[test]
    fn test_linear_wave_numbers_physical_box() {
        let p = crate::unconstrained::StencilParams {
            L: 1.0,
            gamma: 0.0,
            Lx: 10.0,
            Ly: 20.0,
            Lz: 30.0,
            Nx: 10,
            Ny: 10,
            Nz: 10,
            aperiodic_x: false,
            aperiodic_y: false,
            aperiodic_z: false,
        };
        let (kx, ky, kz) = p.linear_wave_numbers();

        assert_eq!(kx.len(), p.Nx);
        assert_eq!(ky.len(), p.Ny);
        assert_eq!(kz.len(), p.Nz / 2 + 1);
        assert!((kx[1] - 0.1).abs() < TOL);
        assert!((ky[1] - 0.05).abs() < TOL);
        assert!((kz[1] - 1.0 / 30.0).abs() < TOL);
        assert!((kx[p.Nx - 1] + 0.1).abs() < TOL);
    }

    #[test]
    fn test_aperiodic_linear_wave_numbers_physical_box() {
        let p = crate::unconstrained::StencilParams {
            L: 1.0,
            gamma: 0.0,
            Lx: 10.0,
            Ly: 20.0,
            Lz: 30.0,
            Nx: 10,
            Ny: 10,
            Nz: 10,
            aperiodic_x: true,
            aperiodic_y: false,
            aperiodic_z: false,
        };

        let (kx, ky, kz) = p.aperiodic_linear_wave_numbers();
        let Nx_ext = 2 * p.Nx - 1;

        assert_eq!(kx.len(), Nx_ext);
        assert_eq!(ky.len(), p.Ny);
        assert_eq!(kz.len(), p.Nz / 2 + 1);
        assert!((kx[1] - 1.0 / Nx_ext as f32).abs() < TOL);
        assert!((kx[Nx_ext - 1] + 1.0 / Nx_ext as f32).abs() < TOL);
        assert!((ky[1] - 0.05).abs() < TOL);
        assert!((kz[1] - 1.0 / 30.0).abs() < TOL);
    }

    #[test]
    fn test_distance_matrix() {
        let x: Array1<f32> = array![1.0, 2.0, 4.0];

        let expected: Array2<f32> = array![[0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [3.0, 2.0, 0.0]];
        let ans: Array2<f32> = utilities::distance_matrix(&x);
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
            term *= if n[a] % 2 == 0 && im[a] == n[a] / 2 {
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
                .map(|s| utilities::irfft3d(&mut s.clone()))
                .collect();
            let refs = [&spectra[0], &spectra[1], &spectra[2]];
            let projected =
                &fields[0] * direction[0] + &fields[1] * direction[1] + &fields[2] * direction[2];

            for ((i, j, k), &value) in projected.indexed_iter() {
                let x = [i as f32 * dx[0], j as f32 * dx[1], k as f32 * dx[2]];
                let obs = utilities::fourier_observation(refs, dx, x, direction);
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
                let obs = utilities::fourier_observation(refs, dx, x, direction) as f64;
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
        let field = utilities::irfft3d(&mut spectrum.clone());
        let x = [0.77_f32, 1.1, 1.9];
        let obs = utilities::fourier_observation([&spectrum, &zero, &zero], dx, x, [1.0, 0.0, 0.0]);
        let trilinear = periodic_trilinear(&field, dx, x);
        assert!((obs as f64 - trilinear).abs() > 1e-3);
    }

    #[test]
    fn test_fourier_observation_matches_aperiodic_extended_field() {
        let stencil = Stencil::from_params(
            1.0, 1.0, 4.0, 3.0, 4.0, 4, 3, 4, true, true, true, 0.0, false,
        );
        let p = &stencil.p;
        let dx = [p.Lx / p.Nx as f32, p.Ly / p.Ny as f32, p.Lz / p.Nz as f32];
        let (u_f, v_f, w_f) = stencil.partial_turbulate(0.2, 7, false);
        let (u, _, w) = stencil.turbulate(0.2, 7, false);
        let direction = [0.6_f32, 0.0, 0.8];

        for i in 0..p.Nx {
            for j in 0..p.Ny {
                for k in 0..p.Nz {
                    let x = [i as f32 * dx[0], j as f32 * dx[1], k as f32 * dx[2]];
                    let obs = utilities::fourier_observation([&u_f, &v_f, &w_f], dx, x, direction);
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
                let stencil = Stencil::from_params(
                    1.5,
                    2.5,
                    14.0,
                    9.0,
                    7.0,
                    n[0],
                    n[1],
                    n[2],
                    aperiodic[0],
                    aperiodic[1],
                    aperiodic[2],
                    *sinc_thres,
                    parallel,
                );
                let (uf, vf, wf) = stencil.partial_turbulate(0.3, 17, parallel);
                let (u, v, w) = stencil.turbulate(0.3, 17, parallel);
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

    /// Output of the implementation before the serial/parallel code was shared
    /// (seed 17, `ae = 0.3`): one row per grid and sinc threshold, in the order of
    /// `GRIDS` with sinc thresholds 0 and 12.
    const REFERENCE: [[f64; 12]; 6] = [
        [
            1.443782588e+02,
            -2.222410913e+01,
            4.625873568e+01,
            -8.811654349e-01,
            4.065611497e+01,
            -3.131406331e+01,
            5.095269298e-01,
            -3.044492812e+01,
            2.287744125e-01,
            1.264309778e+01,
            1.203034834e-01,
            7.460108091e+00,
        ],
        [
            1.457925923e+02,
            -7.679239981e+01,
            4.334543305e+01,
            -6.416420398e+01,
            3.311408480e+01,
            1.659316130e+01,
            3.011259500e-01,
            -1.990963688e+01,
            1.827753158e-01,
            -7.533907281e-01,
            9.761729219e-02,
            -1.114543944e+00,
        ],
        [
            2.161069956e+02,
            1.253734198e+02,
            1.185829584e+02,
            1.770852233e+02,
            1.115283952e+02,
            1.018210973e+02,
            2.432179927e-01,
            -8.180938204e+00,
            1.700106589e-01,
            5.934257449e+00,
            1.543190330e-01,
            -1.885973926e+01,
        ],
        [
            2.113527640e+02,
            -1.137173051e+02,
            1.312188202e+02,
            5.532919395e+01,
            8.928707909e+01,
            1.274406805e+02,
            2.877898657e-01,
            2.513654083e+00,
            1.920501792e-01,
            7.420794992e+00,
            1.345276304e-01,
            9.443607354e+00,
        ],
        [
            3.867370643e+02,
            9.635508879e+01,
            1.769286955e+02,
            1.636740795e+01,
            1.370796972e+02,
            6.652497471e+01,
            3.626536155e-01,
            7.341732917e+00,
            1.880476513e-01,
            1.749029361e+01,
            7.690586343e-02,
            -1.773511072e+00,
        ],
        [
            3.889542820e+02,
            2.526914449e+02,
            1.857729015e+02,
            1.181848445e+02,
            1.382677515e+02,
            9.611357201e+01,
            2.462817509e-01,
            -1.253530799e+01,
            1.458405764e-01,
            1.294029561e+01,
            9.895549877e-02,
            -1.806718371e+00,
        ],
    ];

    #[test]
    fn generation_matches_the_pre_refactor_reference() {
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
            let serial = utilities::Execution::Serial.rfft3d(&mut field.clone());
            let parallel = utilities::Execution::Parallel.rfft3d(&mut field.clone());
            assert_eq!(serial.dim(), (nx, ny, nz / 2 + 1));
            for (a, b) in serial.iter().zip(parallel.iter()) {
                assert!((a - b).norm() < 1e-4);
            }
            let back = utilities::irfft3d(&mut serial.clone());
            let back_par = utilities::Execution::Parallel.irfft3d(&mut serial.clone());
            for ((a, b), c) in field.iter().zip(back.iter()).zip(back_par.iter()) {
                assert!((a - b).abs() < 1e-4 && (a - c).abs() < 1e-4);
            }
        }
    }
}
