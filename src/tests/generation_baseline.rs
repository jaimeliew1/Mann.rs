use crate::*;
use ndarray::prelude::*;
use num::complex::Complex32;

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
