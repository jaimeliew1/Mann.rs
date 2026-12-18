//! Random generation of the velocity spectra and their inverse transforms.

use crate::fft::Execution;
use crate::stencil::StencilConfig;
use ndarray::prelude::*;
use ndarray::Zip;
use ndarray_rand::{rand::SeedableRng, rand_distr::Normal, RandomExt};
use num::complex::Complex32;
use std::f32::consts::{PI, SQRT_2};

/// Returns an array `(nx, ny, nz, 3)` of complex, gaussian distributed random
/// numbers with unit variance.
pub(crate) fn complex_random_gaussian(
    seed: u64,
    nx: usize,
    ny: usize,
    nz: usize,
) -> Array4<Complex32> {
    let mut rng = ndarray_rand::rand::rngs::SmallRng::seed_from_u64(seed);
    let dist = Normal::new(0.0, SQRT_2.recip()).unwrap();
    let real: Array4<Complex32> = Array4::random_using((nx, ny, nz, 3), dist, &mut rng)
        .mapv(|elem| Complex32::new(elem, 0.0));
    let imag: Array4<Complex32> = Array4::random_using((nx, ny, nz, 3), dist, &mut rng)
        .mapv(|elem| Complex32::new(0.0, elem));

    real + imag
}

/// The spectra `scale * D n` of the three velocity components on the extended
/// half spectrum, for unit complex Gaussian `n`, without the inverse
/// transform. Only the iteration over the two outer axes depends on
/// `execution`.
///
/// With the `1 / N` inverse transform, `scale = N sqrt(ae (2 pi)^3 / V)`
/// (`N = nx ny nz`, `V` the extended volume) gives every mode `k` of the real
/// field the covariance `ae (2 pi)^3 / V D D^T` of its wavenumber cell. The
/// `kz = 0` and `kz = nz / 2` planes are made Hermitian, see
/// [`hermitian_boundary_planes`]. The origin is zero.
pub(crate) fn generate_velocity_spectra(
    stencil: &ArrayView5<f32>,
    ae: f32,
    seed: u64,
    config: &StencilConfig,
    execution: Execution,
) -> [Array3<Complex32>; 3] {
    let [nx, ny, nz] = config.extended_shape();
    let [lx, ly, lz] = config.extended_lengths();

    let volume_scale: Complex32 = Complex32::new(
        (nx * ny * nz) as f32 * ((8.0 * ae * PI.powi(3)) / (lx * ly * lz)).sqrt(),
        0.0,
    );
    let random: Array4<Complex32> = complex_random_gaussian(seed, nx, ny, nz / 2 + 1);

    let mut uvw_f: Array4<Complex32> = Array4::zeros((nx, ny, nz / 2 + 1, 3));

    let mode = |mut freq_comp: ArrayViewMut1<Complex32>,
                tensor: ArrayView2<f32>,
                n: ArrayView1<Complex32>| {
        let complex_tensor = tensor.mapv(|elem| Complex32::new(elem, 0.0));
        freq_comp.assign(&complex_tensor.dot(&n));
        freq_comp *= volume_scale;
    };
    let column = |mut uvw_col: ArrayViewMut2<Complex32>,
                  stencil_col: ArrayView3<f32>,
                  random_col: ArrayView2<Complex32>| {
        Zip::from(uvw_col.outer_iter_mut())
            .and(stencil_col.outer_iter())
            .and(random_col.outer_iter())
            .for_each(mode)
    };
    let slab = |mut uvw_slice: ArrayViewMut3<Complex32>,
                stencil_slice: ArrayView4<f32>,
                random_slice: ArrayView3<Complex32>| {
        let columns = Zip::from(uvw_slice.outer_iter_mut())
            .and(stencil_slice.outer_iter())
            .and(random_slice.outer_iter());
        match execution {
            Execution::Serial => columns.for_each(column),
            Execution::Parallel => columns.par_for_each(column),
        }
    };
    let slabs = Zip::from(uvw_f.outer_iter_mut())
        .and(stencil.outer_iter())
        .and(random.outer_iter());
    match execution {
        Execution::Serial => slabs.for_each(slab),
        Execution::Parallel => slabs.par_for_each(slab),
    }

    hermitian_boundary_planes(&mut uvw_f);
    for c in 0..3 {
        uvw_f[[0, 0, 0, c]] = Complex32::new(0.0, 0.0);
    }
    std::array::from_fn(|c| uvw_f.slice(s![.., .., .., c]).to_owned())
}

/// Replaces `F(k)` on the `kz = 0` and `kz = nz / 2` planes of the half spectra
/// `(nx, ny, nz / 2 + 1, 3)` by `(F(k) + conj F(-k)) / sqrt(2)`, where `-k` is
/// the conjugate partner `(-kx, -ky)` within the plane.
///
/// These planes are their own conjugate half, so the real field only keeps
/// their Hermitian part `(F(k) + conj F(-k)) / 2`, which halves their energy.
/// For independent `F(k)` and `F(-k)` with covariances `Phi(k)` and `Phi(-k)`,
/// the result is Hermitian with covariance `(Phi(k) + Phi(-k)) / 2`. That is
/// `Phi(k)` (the tensor is even), except at x or y Nyquist aliases, where the
/// two stored tensors differ and are averaged, as `irfft3d` averages a real
/// covariance spectrum. Self-conjugate points become `sqrt(2) Re F(k)`, real
/// with covariance `Phi(k)`. No factorization is needed, so singular tensors are
/// fine. The result is divergence-free where `-k` is not an alias, that is away
/// from the x, y and z Nyquist modes.
fn hermitian_boundary_planes(spectra: &mut Array4<Complex32>) {
    let (nx, ny, nzh, _) = spectra.dim();
    for iz in [0, nzh - 1] {
        let plane = spectra.index_axis(Axis(2), iz).to_owned();
        spectra
            .index_axis_mut(Axis(2), iz)
            .indexed_iter_mut()
            .for_each(|((i, j, c), value)| {
                let partner = plane[[(nx - i) % nx, (ny - j) % ny, c]];
                *value = (plane[[i, j, c]] + partner.conj()) * std::f32::consts::FRAC_1_SQRT_2;
            });
    }
}

/// The three velocity fields on the extended grid.
pub(crate) fn generate_velocity_fields(
    stencil: &ArrayView5<f32>,
    ae: f32,
    seed: u64,
    config: &StencilConfig,
    execution: Execution,
) -> [Array3<f32>; 3] {
    // Each spectrum is released as soon as it has been transformed.
    generate_velocity_spectra(stencil, ae, seed, config, execution)
        .map(|mut spectrum| execution.irfft3d(&mut spectrum))
}
