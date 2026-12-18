//! Spectral impulse responses of the stencil, rolled to put zero frequency in
//! the middle of the x and y axes.

use ndarray::prelude::*;
use num::complex::Complex32;

/// A spectral impulse response with its wave numbers, rolled so that zero
/// frequency is in the middle of the x and y axes.
pub struct SpectralImpulseResponse {
    pub impulse: Array3<Complex32>,
    pub kx: Array1<f32>,
    pub ky: Array1<f32>,
    pub kz: Array1<f32>,
}

impl SpectralImpulseResponse {
    pub fn new(impulse: Array3<f32>, kx: Array1<f32>, ky: Array1<f32>, kz: Array1<f32>) -> Self {
        let (nx_extended, ny_extended): (usize, usize) = (kx.len(), ky.len());
        let (xroll, yroll, zroll): (isize, isize, isize) =
            ((nx_extended / 2) as isize, (ny_extended / 2) as isize, 0);

        let kxs: Array1<f32> = roll_1d_array(&kx, &xroll);
        let kys: Array1<f32> = roll_1d_array(&ky, &yroll);
        let kzs: Array1<f32> = roll_1d_array(&kz, &zroll);

        let impulse_out: Array3<Complex32> =
            roll_3d_array(&impulse, &xroll, &yroll, &zroll).mapv(|x| Complex32::new(x, 0.0));

        SpectralImpulseResponse {
            impulse: impulse_out,
            kx: kxs,
            ky: kys,
            kz: kzs,
        }
    }
}

/// Rolls `arr` forward by `roll` elements, wrapping around.
pub(crate) fn roll_1d_array(arr: &Array1<f32>, roll: &isize) -> Array1<f32> {
    let n = arr.len() as isize;
    let roll = (roll % n + n) % n;

    let mut rolled = arr.clone();

    for i in 0..n {
        let new_i = (i + roll) % n;
        rolled[new_i as usize] = arr[i as usize];
    }

    rolled
}

/// Rolls `arr` forward along each axis, wrapping around.
pub(crate) fn roll_3d_array<T>(
    arr: &Array3<T>,
    xroll: &isize,
    yroll: &isize,
    zroll: &isize,
) -> Array3<T>
where
    T: Clone + Copy,
{
    let shape = arr.shape();
    let (nx, ny, nz) = (shape[0] as isize, shape[1] as isize, shape[2] as isize);

    let xroll = (xroll % nx + nx) % nx;
    let yroll = (yroll % ny + ny) % ny;
    let zroll = (zroll % nz + nz) % nz;

    let mut rolled = arr.clone();

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let new_i = (i + xroll) % nx;
                let new_j = (j + yroll) % ny;
                let new_k = (k + zroll) % nz;
                rolled[[new_i as usize, new_j as usize, new_k as usize]] =
                    arr[[i as usize, j as usize, k as usize]];
            }
        }
    }

    rolled
}
