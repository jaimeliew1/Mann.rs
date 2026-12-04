use crate::spectral_impulse::SpectralImpulseResponse;
use crate::tensors::Tensors::{Sheared, ShearedSinc, TensorGenerator};
use crate::utilities::{
    complex_random_gaussian, fftfreq, freq_components, irfft3d, rfftfreq, Execution,
};
use ndrustfft::Complex;
use numpy::Complex32;
use std::f32::consts::PI;

use ndarray::parallel::prelude::*;
use ndarray::prelude::*;
use ndarray::Zip;

#[derive(Debug, Clone)]
pub struct StencilParams {
    pub L: f32,
    pub gamma: f32,
    pub Lx: f32,
    pub Ly: f32,
    pub Lz: f32,
    pub Nx: usize,
    pub Ny: usize,
    pub Nz: usize,
    pub aperiodic_x: bool,
    pub aperiodic_y: bool,
    pub aperiodic_z: bool,
}

impl StencilParams {
    /// Returns FFT sample coordinates on the half-open domain `[0, L)`.
    pub fn get_axes(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        (
            Array1::from_iter((0..self.Nx).map(|i| i as f32 * self.Lx / self.Nx as f32)),
            Array1::from_iter((0..self.Ny).map(|i| i as f32 * self.Ly / self.Ny as f32)),
            Array1::from_iter((0..self.Nz).map(|i| i as f32 * self.Lz / self.Nz as f32)),
        )
    }

    /// Rejects parameters the transforms cannot handle.
    pub fn validate(&self) -> Result<(), String> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if ![self.L, self.Lx, self.Ly, self.Lz]
            .iter()
            .copied()
            .all(positive)
        {
            return Err("L, Lx, Ly and Lz must be finite and positive".to_string());
        }
        if !self.gamma.is_finite() || self.gamma < 0.0 {
            return Err("gamma must be finite and non-negative".to_string());
        }
        if self.Nx == 0 || self.Ny == 0 || self.Nz == 0 {
            return Err("Nx, Ny and Nz must be at least 1".to_string());
        }
        // The real transform along z needs an even length.
        if !self.aperiodic_z && self.Nz % 2 == 1 {
            return Err(format!(
                "Nz must be even when z is periodic (got {}); use an even Nz or aperiodic_z",
                self.Nz
            ));
        }
        Ok(())
    }

    /// Returns the grid spacing, which the aperiodic extension does not change.
    pub fn spacing(&self) -> [f32; 3] {
        [
            self.Lx / self.Nx as f32,
            self.Ly / self.Ny as f32,
            self.Lz / self.Nz as f32,
        ]
    }

    pub fn linear_wave_numbers(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        let kxs: Array1<f32> = fftfreq(self.Nx, self.Lx / self.Nx as f32);
        let kys: Array1<f32> = fftfreq(self.Ny, self.Ly / self.Ny as f32);
        let kzs: Array1<f32> = rfftfreq(self.Nz, self.Lz / self.Nz as f32);
        (kxs, kys, kzs)
    }

    /// Shape of the extended grid: aperiodic x and y axes use `2 N - 1` points
    /// and an aperiodic z axis `2 N`.
    pub fn extended_shape(&self) -> [usize; 3] {
        [
            if self.aperiodic_x {
                2 * self.Nx - 1
            } else {
                self.Nx
            },
            if self.aperiodic_y {
                2 * self.Ny - 1
            } else {
                self.Ny
            },
            if self.aperiodic_z {
                2 * self.Nz
            } else {
                self.Nz
            },
        ]
    }

    /// Lengths of the extended grid, which keep the grid spacing.
    pub fn extended_lengths(&self) -> [f32; 3] {
        let [nx, ny, nz] = self.extended_shape();
        [
            nx as f32 * self.Lx / self.Nx as f32,
            ny as f32 * self.Ly / self.Ny as f32,
            nz as f32 * self.Lz / self.Nz as f32,
        ]
    }

    pub fn aperiodic_linear_wave_numbers(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        // Use the physical grid spacing for the aperiodic extension.
        let [Nx, Ny, Nz] = self.extended_shape();
        let kxs: Array1<f32> = fftfreq(Nx, self.Lx / self.Nx as f32);
        let kys: Array1<f32> = fftfreq(Ny, self.Ly / self.Ny as f32);
        let kzs: Array1<f32> = rfftfreq(Nz, self.Lz / self.Nz as f32);
        (kxs, kys, kzs)
    }
    pub fn angular_wave_numbers(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        let kxs: Array1<f32> = 2.0 * PI * fftfreq(self.Nx, self.Lx / self.Nx as f32);
        let kys: Array1<f32> = 2.0 * PI * fftfreq(self.Ny, self.Ly / self.Ny as f32);
        let kzs: Array1<f32> = 2.0 * PI * rfftfreq(self.Nz, self.Lz / self.Nz as f32);
        (kxs, kys, kzs)
    }
}

#[derive(Clone)]
pub struct Stencil {
    pub p: StencilParams,
    stencil: Array5<f32>,
}

impl Stencil {
    pub fn from_params(
        L: f32,
        gamma: f32,
        Lx: f32,
        Ly: f32,
        Lz: f32,
        Nx: usize,
        Ny: usize,
        Nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        sinc_thres: f32,
        parallel: bool,
    ) -> Self {
        Self::try_from_params(
            L,
            gamma,
            Lx,
            Ly,
            Lz,
            Nx,
            Ny,
            Nz,
            aperiodic_x,
            aperiodic_y,
            aperiodic_z,
            sinc_thres,
            parallel,
        )
        .expect("invalid stencil parameters")
    }

    /// Like `from_params`, but returns an error for invalid parameters.
    pub fn try_from_params(
        L: f32,
        gamma: f32,
        Lx: f32,
        Ly: f32,
        Lz: f32,
        Nx: usize,
        Ny: usize,
        Nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        sinc_thres: f32,
        parallel: bool,
    ) -> Result<Self, String> {
        let p: StencilParams = StencilParams {
            L: L,
            gamma: gamma,
            Lx: Lx,
            Ly: Ly,
            Lz: Lz,
            Nx: Nx,
            Ny: Ny,
            Nz: Nz,
            aperiodic_x: aperiodic_x,
            aperiodic_y: aperiodic_y,
            aperiodic_z: aperiodic_z,
        };
        p.validate()?;
        let stencil = stencilate(&p, sinc_thres, parallel.into());
        Ok(Stencil {
            p: p,
            stencil: stencil,
        })
    }

    pub fn turbulate(
        &self,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> (Array3<f32>, Array3<f32>, Array3<f32>) {
        let p = &self.p;
        let [U, V, W] = turbulate(&self.stencil.view(), ae, seed, p, parallel.into())
            .map(|field| field.slice(s![..p.Nx, ..p.Ny, ..p.Nz]).to_owned());
        (U, V, W)
    }
    pub fn partial_turbulate(
        &self,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> (Array3<Complex32>, Array3<Complex32>, Array3<Complex32>) {
        let [U_f, V_f, W_f] =
            partial_turbulate(&self.stencil.view(), ae, seed, &self.p, parallel.into());
        (U_f, V_f, W_f)
    }

    fn decompose_stencil(
        &self,
        execution: Execution,
    ) -> (
        Array3<Complex32>,
        Array3<Complex32>,
        Array3<Complex32>,
        Array3<Complex32>,
    ) {
        let [Nx, Ny, Nz] = self.p.extended_shape();

        let mut Ruu_f: Array3<Complex32> = Array3::zeros((Nx, Ny, Nz / 2 + 1));
        let mut Rvv_f: Array3<Complex32> = Array3::zeros((Nx, Ny, Nz / 2 + 1));
        let mut Rww_f: Array3<Complex32> = Array3::zeros((Nx, Ny, Nz / 2 + 1));
        let mut Ruw_f: Array3<Complex32> = Array3::zeros((Nx, Ny, Nz / 2 + 1));
        let slices = Zip::from(Ruu_f.outer_iter_mut())
            .and(Rvv_f.outer_iter_mut())
            .and(Rww_f.outer_iter_mut())
            .and(Ruw_f.outer_iter_mut())
            .and(self.stencil.outer_iter());
        let slice = |mut Ruu_f_slice: ArrayViewMut2<'_, Complex32>,
                     mut Rvv_f_slice: ArrayViewMut2<'_, Complex32>,
                     mut Rww_f_slice: ArrayViewMut2<'_, Complex32>,
                     mut Ruw_f_slice: ArrayViewMut2<'_, Complex32>,
                     stencil_slice: ArrayView4<'_, f32>| {
            let columns = Zip::from(Ruu_f_slice.outer_iter_mut())
                .and(Rvv_f_slice.outer_iter_mut())
                .and(Rww_f_slice.outer_iter_mut())
                .and(Ruw_f_slice.outer_iter_mut())
                .and(stencil_slice.outer_iter());
            let column = |mut Ruu_f_col: ArrayViewMut1<'_, Complex32>,
                          mut Rvv_f_col: ArrayViewMut1<'_, Complex32>,
                          mut Rww_f_col: ArrayViewMut1<'_, Complex32>,
                          mut Ruw_f_col: ArrayViewMut1<'_, Complex32>,
                          stencil_col: ArrayView3<'_, f32>| {
                Zip::from(Ruu_f_col.outer_iter_mut())
                    .and(Rvv_f_col.outer_iter_mut())
                    .and(Rww_f_col.outer_iter_mut())
                    .and(Ruw_f_col.outer_iter_mut())
                    .and(stencil_col.outer_iter())
                    .for_each(
                        |mut Ruu_comp, mut Rvv_comp, mut Rww_comp, mut Ruw_comp, decomp| {
                            let _tensor = decomp.dot(&decomp.t());
                            Ruu_comp
                                .assign(&_tensor.slice(s![0, 0]).mapv(|x| Complex32::new(x, 0.0)));
                            Rvv_comp
                                .assign(&_tensor.slice(s![1, 1]).mapv(|x| Complex32::new(x, 0.0)));
                            Rww_comp
                                .assign(&_tensor.slice(s![2, 2]).mapv(|x| Complex32::new(x, 0.0)));
                            Ruw_comp
                                .assign(&_tensor.slice(s![0, 2]).mapv(|x| Complex32::new(x, 0.0)));
                        },
                    )
            };
            match execution {
                Execution::Serial => columns.for_each(column),
                Execution::Parallel => columns.par_for_each(column),
            }
        };
        match execution {
            Execution::Serial => slices.for_each(slice),
            Execution::Parallel => slices.par_for_each(slice),
        }
        (Ruu_f, Rvv_f, Rww_f, Ruw_f)
    }
    /// Returns the normalized spectral component from a stencil of shape `(Nx, Ny,
    /// Nz, 3, 3)`.
    ///
    /// This function extracts the `Ruu`, `Rvv`, `Rww`, and `Ruw` components from
    /// the stencil. These components are normalized such that their inverse fourier
    /// transform as a maximum value of 1.
    ///
    /// - `Ruu_f`: Normalized spectral energy of the `u` component
    /// - `Rvv_f`: Normalized spectral energy of the `v` component
    /// - `Rww_f`: Normalized spectral energy of the `w` component
    /// - `Ruw_f`: Normalized spectral cross-component `uw`
    ///
    /// # Arguments
    ///
    /// * `stencil` - A 5D array containing the velocity correlation tensor across a
    ///   3D grid.
    ///
    /// # Returns
    ///
    /// A tuple of 3D arrays `(Ruu_f, Rvv_f, Rww_f, Ruw_f)` where each is the real
    /// part of the normalized spectral component for the corresponding correlation
    /// tensor entry.
    pub fn spectral_component_grids(&self) -> (Array3<f32>, Array3<f32>, Array3<f32>, Array3<f32>) {
        self.spectral_component_grids_with_parallel(true)
    }

    pub fn spectral_component_grids_with_parallel(
        &self,
        parallel: bool,
    ) -> (Array3<f32>, Array3<f32>, Array3<f32>, Array3<f32>) {
        let (mut Ruu_f, mut Rvv_f, mut Rww_f, mut Ruw_f) = self.decompose_stencil(parallel.into());

        let Ruu: Array3<f32> = irfft3d(&mut Ruu_f);
        let Rvv: Array3<f32> = irfft3d(&mut Rvv_f);
        let Rww: Array3<f32> = irfft3d(&mut Rww_f);
        // let Ruw: Array3<f32> = irfft3d(&mut Ruw_f);
        (
            Ruu_f.mapv(|x| x.re / Ruu[[0, 0, 0]]),
            Rvv_f.mapv(|x| x.re / Rvv[[0, 0, 0]]),
            Rww_f.mapv(|x| x.re / Rww[[0, 0, 0]]),
            Ruw_f.mapv(|x| x.re / (Ruu[[0, 0, 0]] * Rww[[0, 0, 0]]).sqrt()),
        )
    }

    /// Returns one component of the spectral covariance tensor `D * D^T`.
    pub fn spectral_covariance_grid(&self, component_a: usize, component_b: usize) -> Array3<f32> {
        let (nx, ny, nz_half, _, _) = self.stencil.dim();
        let mut covariance = Array3::<f32>::zeros((nx, ny, nz_half));

        for random_component in 0..3 {
            Zip::from(&mut covariance)
                .and(
                    self.stencil
                        .slice(s![.., .., .., component_a, random_component]),
                )
                .and(
                    self.stencil
                        .slice(s![.., .., .., component_b, random_component]),
                )
                .for_each(|sum, &a, &b| *sum += a * b);
        }

        covariance
    }

    /// Returns the normalized correlation matrices from a stencil of shape `(Nx,
    /// Ny, Nz, 3, 3)`.
    ///
    /// This function extracts the `Ruu`, `Rvv`, `Rww`, and `Ruw` components from
    /// the stencil and performs an inverse fourier transform to arrive at the
    /// spatial correlation. These components are normalized such that their inverse
    /// fourier transform as a maximum value of 1.
    ///
    /// # Arguments
    ///
    /// * `stencil` - A 5D array containing the velocity correlation tensor across a
    ///   3D grid.
    ///
    /// # Returns
    ///
    /// A tuple of 3D arrays `(Ruu, Rvv, Rww, Ruw)` where each is the spatial
    /// correlation matrix for the U, V and W wind components as well as the cross
    /// correlation between U and W.
    pub fn correlation_grids(&self) -> (Array3<f32>, Array3<f32>, Array3<f32>, Array3<f32>) {
        self.correlation_grids_with_parallel(true)
    }

    pub fn correlation_grids_with_parallel(
        &self,
        parallel: bool,
    ) -> (Array3<f32>, Array3<f32>, Array3<f32>, Array3<f32>) {
        let (mut Ruu_f, mut Rvv_f, mut Rww_f, mut Ruw_f) = self.decompose_stencil(parallel.into());
        let Ruu: Array3<f32> = irfft3d(&mut Ruu_f);
        drop(Ruu_f);
        let Rvv: Array3<f32> = irfft3d(&mut Rvv_f);
        drop(Rvv_f);
        let Rww: Array3<f32> = irfft3d(&mut Rww_f);
        drop(Rww_f);
        let Ruw: Array3<f32> = irfft3d(&mut Ruw_f);
        drop(Ruw_f);
        (
            Ruu.mapv(|x| x / Ruu[[0, 0, 0]]),
            Rvv.mapv(|x| x / Rvv[[0, 0, 0]]),
            Rww.mapv(|x| x / Rww[[0, 0, 0]]),
            Ruw.mapv(|x| x / (Ruu[[0, 0, 0]] * Rww[[0, 0, 0]]).sqrt()),
        )
    }

    pub fn spectral_impulses(
        &self,
    ) -> (
        SpectralImpulseResponse,
        SpectralImpulseResponse,
        SpectralImpulseResponse,
        SpectralImpulseResponse,
    ) {
        self.spectral_impulses_with_parallel(true)
    }

    pub fn spectral_impulses_with_parallel(
        &self,
        parallel: bool,
    ) -> (
        SpectralImpulseResponse,
        SpectralImpulseResponse,
        SpectralImpulseResponse,
        SpectralImpulseResponse,
    ) {
        let (kxs, kys, kzs) = self.p.aperiodic_linear_wave_numbers();
        let (Ruu_f, Rvv_f, Rww_f, Ruw_f) = self.spectral_component_grids_with_parallel(parallel);
        let impulse_u = SpectralImpulseResponse::new(Ruu_f, kxs.clone(), kys.clone(), kzs.clone());
        let impulse_v = SpectralImpulseResponse::new(Rvv_f, kxs.clone(), kys.clone(), kzs.clone());
        let impulse_w = SpectralImpulseResponse::new(Rww_f, kxs.clone(), kys.clone(), kzs.clone());
        let impulse_uw = SpectralImpulseResponse::new(Ruw_f, kxs, kys, kzs);

        (impulse_u, impulse_v, impulse_w, impulse_uw)
    }
}

/// Fills the stencil with the decomposition `tensor(K)` of every wavenumber of
/// the extended grid. Only the iteration over the outer axis depends on
/// `execution`.
fn fill_stencil<F>(
    stencil: &mut Array5<f32>,
    wave_numbers: (&Array1<f32>, &Array1<f32>, &Array1<f32>),
    execution: Execution,
    tensor: F,
) where
    F: Fn(&[f32; 3]) -> Array2<f32> + Sync,
{
    let (kx, ky, kz) = wave_numbers;
    let fill_slab = |(i, mut slice): (usize, ArrayViewMut4<f32>)| {
        for (j, mut column) in slice.outer_iter_mut().enumerate() {
            for (k, mut component) in column.outer_iter_mut().enumerate() {
                component.assign(&tensor(&[kx[i], ky[j], kz[k]]));
            }
        }
    };
    match execution {
        Execution::Serial => stencil.outer_iter_mut().enumerate().for_each(fill_slab),
        Execution::Parallel => stencil
            .outer_iter_mut()
            .into_par_iter()
            .enumerate()
            .for_each(fill_slab),
    }
}

/// The stencil of tensor decompositions on the extended grid. Wavenumbers with
/// `|K|^2 < sinc_thres / L` use the sinc-corrected tensor.
fn stencilate(p: &StencilParams, sinc_thres: f32, execution: Execution) -> Array5<f32> {
    let [nx, ny, nz] = p.extended_shape();
    let [lx, ly, lz] = p.extended_lengths();

    let mut stencil: Array5<f32> = Array5::zeros((nx, ny, nz / 2 + 1, 3, 3));
    let (kx, ky, kz) = freq_components(lx, ly, lz, nx, ny, nz);
    let tensor_gen_sinc = ShearedSinc::from_params(1.0, p.L, p.gamma, ly, lz, 1.0, 2);
    let tensor_gen = Sheared::from_params(1.0, p.L, p.gamma);

    fill_stencil(&mut stencil, (&kx, &ky, &kz), execution, |k| {
        let norm = k.iter().fold(0.0, |acc, &x| acc + x * x);
        if norm < sinc_thres / p.L {
            tensor_gen_sinc.decomp(k)
        } else {
            tensor_gen.decomp(k)
        }
    });
    stencil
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
fn partial_turbulate(
    stencil: &ArrayView5<f32>,
    ae: f32,
    seed: u64,
    p: &StencilParams,
    execution: Execution,
) -> [Array3<Complex32>; 3] {
    let [nx, ny, nz] = p.extended_shape();
    let [lx, ly, lz] = p.extended_lengths();

    let KVolScaleFac: Complex32 = Complex::new(
        (nx * ny * nz) as f32 * ((8.0 * ae * PI.powi(3)) / (lx * ly * lz)).sqrt(),
        0.0,
    );
    let random: Array4<Complex32> = complex_random_gaussian(seed, nx, ny, nz / 2 + 1);

    let mut UVW_f: Array4<Complex32> = Array4::zeros((nx, ny, nz / 2 + 1, 3));

    let mode = |mut freq_comp: ArrayViewMut1<Complex32>,
                tensor: ArrayView2<f32>,
                n: ArrayView1<Complex32>| {
        let _tensor = tensor.mapv(|elem| Complex32::new(elem, 0.0));
        freq_comp.assign(&_tensor.dot(&n));
        freq_comp *= KVolScaleFac;
    };
    let column = |mut UVW_col: ArrayViewMut2<Complex32>,
                  stencil_col: ArrayView3<f32>,
                  random_col: ArrayView2<Complex32>| {
        Zip::from(UVW_col.outer_iter_mut())
            .and(stencil_col.outer_iter())
            .and(random_col.outer_iter())
            .for_each(&mode)
    };
    let slab = |mut UVW_slice: ArrayViewMut3<Complex32>,
                stencil_slice: ArrayView4<f32>,
                random_slice: ArrayView3<Complex32>| {
        let columns = Zip::from(UVW_slice.outer_iter_mut())
            .and(stencil_slice.outer_iter())
            .and(random_slice.outer_iter());
        match execution {
            Execution::Serial => columns.for_each(&column),
            Execution::Parallel => columns.par_for_each(&column),
        }
    };
    let slabs = Zip::from(UVW_f.outer_iter_mut())
        .and(stencil.outer_iter())
        .and(random.outer_iter());
    match execution {
        Execution::Serial => slabs.for_each(&slab),
        Execution::Parallel => slabs.par_for_each(&slab),
    }

    hermitian_boundary_planes(&mut UVW_f);
    for c in 0..3 {
        UVW_f[[0, 0, 0, c]] = Complex::new(0.0, 0.0);
    }
    std::array::from_fn(|c| UVW_f.slice(s![.., .., .., c]).to_owned())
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
fn turbulate(
    stencil: &ArrayView5<f32>,
    ae: f32,
    seed: u64,
    p: &StencilParams,
    execution: Execution,
) -> [Array3<f32>; 3] {
    // Each spectrum is released as soon as it has been transformed.
    partial_turbulate(stencil, ae, seed, p, execution)
        .map(|mut spectrum| execution.irfft3d(&mut spectrum))
}
