use super::TOL;
use crate::*;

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
                    .map(|a| [idx.0, idx.1, idx.2][a] as f64 * signed(im[a], n[a]) / n[a] as f64)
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

fn test_spectrum(dim: (usize, usize, usize), phase: f32) -> Array3<num::complex::Complex32> {
    Array3::from_shape_fn(dim, |(i, j, k)| {
        let s = (i * 7 + j * 3 + k * 5) as f32 + phase;
        num::complex::Complex32::new(s.sin(), (1.7 * s).cos())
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
    let obs =
        constraint_system::fourier_observation([&spectrum, &zero, &zero], dx, x, [1.0, 0.0, 0.0]);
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
                let obs =
                    constraint_system::fourier_observation([&u_f, &v_f, &w_f], dx, x, direction);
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
