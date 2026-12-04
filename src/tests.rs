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
