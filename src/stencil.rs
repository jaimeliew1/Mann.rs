//! The stencil configuration and the precomputed spectral stencil.

use crate::diagnostics::{
    BuildDiagnostics, BuildTimings, TurbulenceDiagnostics, TurbulenceTimings,
};
use crate::fft::{irfft3d, Execution};
use crate::generation::{generate_velocity_fields, generate_velocity_spectra};
use crate::spectral_impulse::SpectralImpulseResponse;
use crate::tensors::{MannTensor, SincCorrectedMannTensor, SpectralTensor};
use num::complex::Complex32;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use ndarray::parallel::prelude::*;
use ndarray::prelude::*;
use ndarray::{concatenate, Zip};

/// Three arrays, one per velocity component `(u, v, w)`.
pub(crate) type VelocityComponents<T> = (Array3<T>, Array3<T>, Array3<T>);

/// Four arrays, one per unique tensor component `(uu, vv, ww, uw)`.
pub(crate) type TensorComponents<T> = (Array3<T>, Array3<T>, Array3<T>, Array3<T>);

/// Returns the frequency components for a fft given a signal length (`n`) and a
/// sampling distance. This function replicates the behaviour of
/// `numpy.fft.fftfreq`.
pub(crate) fn fftfreq(n: usize, dx: f32) -> Array1<f32> {
    let df = 1.0 / ((n as f32) * dx);
    let n_positive = (n as i32 - 1) / 2 + 1;
    let f1: Array1<f32> = Array1::from_iter(0..n_positive).mapv(|elem| elem as f32);
    let f2: Array1<f32> = Array1::from_iter(-(n as i32) / 2..0).mapv(|elem| elem as f32);
    df * concatenate![Axis(0), f1, f2]
}

/// Returns the frequency components for a real fft given a signal length (`n`)
/// and a sampling distance. This function replicates the behaviour of
/// `numpy.fft.rfftfreq`.
pub(crate) fn rfftfreq(n: usize, dx: f32) -> Array1<f32> {
    let df = 1.0 / ((n as f32) * dx);
    let n_modes = (n as i32) / 2 + 1;
    let f: Array1<f32> = Array1::from_iter(0..n_modes).mapv(|elem| elem as f32);
    df * f
}

/// Returns wave numbers for a turbulence box specification.
pub(crate) fn freq_components(
    box_lengths: [f32; 3],
    grid_shape: [usize; 3],
) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
    let [lx, ly, lz] = box_lengths;
    let [nx, ny, nz] = grid_shape;
    (
        2.0 * PI * fftfreq(nx, lx / nx as f32),
        2.0 * PI * fftfreq(ny, ly / ny as f32),
        2.0 * PI * rfftfreq(nz, lz / nz as f32),
    )
}

/// The inputs that define a turbulence box.
#[derive(Debug, Clone)]
pub struct StencilConfig {
    /// Mann length scale, $L$.
    pub length_scale: f32,
    /// Lifetime parameter, $\Gamma$.
    pub gamma: f32,
    /// Box lengths `[Lx, Ly, Lz]`.
    pub box_lengths: [f32; 3],
    /// Number of grid points `[Nx, Ny, Nz]`.
    pub grid_shape: [usize; 3],
    /// Whether each axis is extended to suppress periodicity.
    pub aperiodic_axes: [bool; 3],
}

impl StencilConfig {
    /// Returns FFT sample coordinates on the half-open domain `[0, L)`.
    pub fn axes(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        let axis = |axis: usize| {
            let (length, n) = (self.box_lengths[axis], self.grid_shape[axis]);
            Array1::from_iter((0..n).map(|i| i as f32 * length / n as f32))
        };
        (axis(0), axis(1), axis(2))
    }

    /// Rejects parameters the transforms cannot handle.
    pub fn validate(&self) -> Result<(), String> {
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if !positive(self.length_scale) || !self.box_lengths.iter().copied().all(positive) {
            return Err("L, Lx, Ly and Lz must be finite and positive".to_string());
        }
        if !self.gamma.is_finite() || self.gamma < 0.0 {
            return Err("gamma must be finite and non-negative".to_string());
        }
        if self.grid_shape.contains(&0) {
            return Err("Nx, Ny and Nz must be at least 1".to_string());
        }
        // The real transform along z needs an even length.
        let nz = self.grid_shape[2];
        if !self.aperiodic_axes[2] && nz % 2 == 1 {
            return Err(format!(
                "Nz must be even when z is periodic (got {nz}); use an even Nz or aperiodic_z"
            ));
        }
        Ok(())
    }

    /// Returns the grid spacing, which the aperiodic extension does not change.
    pub fn spacing(&self) -> [f32; 3] {
        std::array::from_fn(|a| self.box_lengths[a] / self.grid_shape[a] as f32)
    }

    pub fn linear_wave_numbers(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        let [dx, dy, dz] = self.spacing();
        let [nx, ny, nz] = self.grid_shape;
        (fftfreq(nx, dx), fftfreq(ny, dy), rfftfreq(nz, dz))
    }

    /// Shape of the extended grid: aperiodic x and y axes use `2 N - 1` points
    /// and an aperiodic z axis `2 N`.
    pub fn extended_shape(&self) -> [usize; 3] {
        let [nx, ny, nz] = self.grid_shape;
        let [ax, ay, az] = self.aperiodic_axes;
        [
            if ax { 2 * nx - 1 } else { nx },
            if ay { 2 * ny - 1 } else { ny },
            if az { 2 * nz } else { nz },
        ]
    }

    /// Lengths of the extended grid, which keep the grid spacing.
    pub fn extended_lengths(&self) -> [f32; 3] {
        let extended = self.extended_shape();
        std::array::from_fn(|a| {
            extended[a] as f32 * self.box_lengths[a] / self.grid_shape[a] as f32
        })
    }

    /// Linear wave numbers of the extended grid, which uses the physical grid
    /// spacing.
    pub fn aperiodic_linear_wave_numbers(&self) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
        let [nx, ny, nz] = self.extended_shape();
        let [dx, dy, dz] = self.spacing();
        (fftfreq(nx, dx), fftfreq(ny, dy), rfftfreq(nz, dz))
    }
}

/// The turbulence stencil: the tensor decomposition at every wavenumber of
/// the extended grid, which depends on the configuration but not on the random
/// seed or `ae`.
#[derive(Clone)]
pub struct Stencil {
    config: StencilConfig,
    spectral_stencil: Array5<f32>,
    build_diagnostics: BuildDiagnostics,
}

impl Stencil {
    /// Builds the stencil. Wavenumbers with `|K|^2 < sinc_threshold / L` use
    /// the sinc-corrected tensor. Returns an error for an invalid
    /// configuration.
    pub fn try_new(
        config: StencilConfig,
        sinc_threshold: f32,
        execution: Execution,
    ) -> Result<Self, String> {
        Self::try_new_with_diagnostics(config, sinc_threshold, execution).map(|(s, _)| s)
    }

    /// Builds the stencil and returns build diagnostics alongside it.
    pub fn try_new_with_diagnostics(
        config: StencilConfig,
        sinc_threshold: f32,
        execution: Execution,
    ) -> Result<(Self, BuildDiagnostics), String> {
        let t_total = Instant::now();
        config.validate()?;
        let t_stencil = Instant::now();
        let (spectral_stencil, total_spectral_modes, sinc_corrected_modes) =
            build_spectral_stencil(&config, sinc_threshold, execution);
        let spectral_stencil_s = t_stencil.elapsed().as_secs_f64();
        let total_s = t_total.elapsed().as_secs_f64();

        let diagnostics = BuildDiagnostics {
            length_scale: config.length_scale,
            gamma: config.gamma,
            sinc_threshold,
            grid_shape: config.grid_shape,
            extended_shape: config.extended_shape(),
            box_lengths: config.box_lengths,
            spacing: config.spacing(),
            aperiodic_axes: config.aperiodic_axes,
            parallel: matches!(execution, Execution::Parallel),
            constrained: false,
            total_spectral_modes,
            sinc_corrected_modes,
            timings: BuildTimings {
                total_s,
                spectral_stencil_s,
                retained_spectrum_s: None,
                phases_s: None,
                lag_tables_s: None,
                matrix_assembly_s: None,
                factorization_s: None,
            },
            constraints: None,
        };
        let stencil = Stencil {
            config,
            spectral_stencil,
            build_diagnostics: diagnostics.clone(),
        };
        Ok((stencil, diagnostics))
    }

    pub fn config(&self) -> &StencilConfig {
        &self.config
    }

    pub fn build_diagnostics(&self) -> &BuildDiagnostics {
        &self.build_diagnostics
    }

    /// Generates the three velocity components on the box grid.
    pub fn generate_turbulence(
        &self,
        ae: f32,
        seed: u64,
        execution: Execution,
    ) -> VelocityComponents<f32> {
        let [nx, ny, nz] = self.config.grid_shape;
        let [u, v, w] = generate_velocity_fields(
            &self.spectral_stencil.view(),
            ae,
            seed,
            &self.config,
            execution,
        )
        .map(|field| field.slice(s![..nx, ..ny, ..nz]).to_owned());
        (u, v, w)
    }

    /// Generates the three velocity components on the box grid alongside
    /// generation diagnostics.
    pub fn generate_turbulence_with_diagnostics(
        &self,
        ae: f32,
        seed: u64,
        execution: Execution,
    ) -> (VelocityComponents<f32>, TurbulenceDiagnostics) {
        let t_total = Instant::now();
        let [nx, ny, nz] = self.config.grid_shape;

        let t_spec = Instant::now();
        let spectra = generate_velocity_spectra(
            &self.spectral_stencil.view(),
            ae,
            seed,
            &self.config,
            execution,
        );
        let spectral_generation_s = t_spec.elapsed().as_secs_f64();

        let t_fft = Instant::now();
        let [u, v, w] = spectra.map(|mut spectrum| {
            execution
                .irfft3d(&mut spectrum)
                .slice(s![..nx, ..ny, ..nz])
                .to_owned()
        });
        let inverse_fft_s = t_fft.elapsed().as_secs_f64();
        let total_s = t_total.elapsed().as_secs_f64();

        let diagnostics = TurbulenceDiagnostics {
            ae,
            seed,
            parallel: matches!(execution, Execution::Parallel),
            constrained: false,
            timings: TurbulenceTimings {
                total_s,
                spectral_generation_s,
                residual_s: None,
                solve_s: None,
                inverse_fft_s,
            },
            constraints: None,
        };
        ((u, v, w), diagnostics)
    }

    /// Generates the half spectra of the velocity components on the extended
    /// grid, before the inverse transform.
    pub fn generate_velocity_spectra(
        &self,
        ae: f32,
        seed: u64,
        execution: Execution,
    ) -> VelocityComponents<Complex32> {
        let [u_f, v_f, w_f] = generate_velocity_spectra(
            &self.spectral_stencil.view(),
            ae,
            seed,
            &self.config,
            execution,
        );
        (u_f, v_f, w_f)
    }

    /// The spectral covariances `uu`, `vv`, `ww` and `uw` of `D D^T` on the
    /// extended half spectrum.
    fn compute_spectral_covariances(&self, execution: Execution) -> TensorComponents<Complex32> {
        let [nx, ny, nz] = self.config.extended_shape();
        let shape = (nx, ny, nz / 2 + 1);

        let mut ruu_f: Array3<Complex32> = Array3::zeros(shape);
        let mut rvv_f: Array3<Complex32> = Array3::zeros(shape);
        let mut rww_f: Array3<Complex32> = Array3::zeros(shape);
        let mut ruw_f: Array3<Complex32> = Array3::zeros(shape);
        let slices = Zip::from(ruu_f.outer_iter_mut())
            .and(rvv_f.outer_iter_mut())
            .and(rww_f.outer_iter_mut())
            .and(ruw_f.outer_iter_mut())
            .and(self.spectral_stencil.outer_iter());
        let slice = |mut ruu_slice: ArrayViewMut2<'_, Complex32>,
                     mut rvv_slice: ArrayViewMut2<'_, Complex32>,
                     mut rww_slice: ArrayViewMut2<'_, Complex32>,
                     mut ruw_slice: ArrayViewMut2<'_, Complex32>,
                     stencil_slice: ArrayView4<'_, f32>| {
            let columns = Zip::from(ruu_slice.outer_iter_mut())
                .and(rvv_slice.outer_iter_mut())
                .and(rww_slice.outer_iter_mut())
                .and(ruw_slice.outer_iter_mut())
                .and(stencil_slice.outer_iter());
            let column = |mut ruu_col: ArrayViewMut1<'_, Complex32>,
                          mut rvv_col: ArrayViewMut1<'_, Complex32>,
                          mut rww_col: ArrayViewMut1<'_, Complex32>,
                          mut ruw_col: ArrayViewMut1<'_, Complex32>,
                          stencil_col: ArrayView3<'_, f32>| {
                Zip::from(ruu_col.outer_iter_mut())
                    .and(rvv_col.outer_iter_mut())
                    .and(rww_col.outer_iter_mut())
                    .and(ruw_col.outer_iter_mut())
                    .and(stencil_col.outer_iter())
                    .for_each(
                        |mut ruu_comp, mut rvv_comp, mut rww_comp, mut ruw_comp, decomp| {
                            let tensor = decomp.dot(&decomp.t());
                            ruu_comp
                                .assign(&tensor.slice(s![0, 0]).mapv(|x| Complex32::new(x, 0.0)));
                            rvv_comp
                                .assign(&tensor.slice(s![1, 1]).mapv(|x| Complex32::new(x, 0.0)));
                            rww_comp
                                .assign(&tensor.slice(s![2, 2]).mapv(|x| Complex32::new(x, 0.0)));
                            ruw_comp
                                .assign(&tensor.slice(s![0, 2]).mapv(|x| Complex32::new(x, 0.0)));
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
        (ruu_f, rvv_f, rww_f, ruw_f)
    }

    /// Returns the normalized spectral components of the stencil.
    ///
    /// This function extracts the `Ruu`, `Rvv`, `Rww`, and `Ruw` components from
    /// the stencil. These components are normalized such that their inverse fourier
    /// transform has a maximum value of 1.
    ///
    /// # Returns
    ///
    /// A tuple of 3D arrays `(ruu_f, rvv_f, rww_f, ruw_f)` where each is the real
    /// part of the normalized spectral component for the corresponding correlation
    /// tensor entry.
    pub fn spectral_component_grids(&self, execution: Execution) -> TensorComponents<f32> {
        let (mut ruu_f, mut rvv_f, mut rww_f, ruw_f) = self.compute_spectral_covariances(execution);

        let ruu: Array3<f32> = irfft3d(&mut ruu_f);
        let rvv: Array3<f32> = irfft3d(&mut rvv_f);
        let rww: Array3<f32> = irfft3d(&mut rww_f);
        (
            ruu_f.mapv(|x| x.re / ruu[[0, 0, 0]]),
            rvv_f.mapv(|x| x.re / rvv[[0, 0, 0]]),
            rww_f.mapv(|x| x.re / rww[[0, 0, 0]]),
            ruw_f.mapv(|x| x.re / (ruu[[0, 0, 0]] * rww[[0, 0, 0]]).sqrt()),
        )
    }

    /// Returns one component of the spectral covariance tensor `D * D^T`.
    pub fn spectral_covariance_grid(&self, component_a: usize, component_b: usize) -> Array3<f32> {
        let (nx, ny, nz_half, _, _) = self.spectral_stencil.dim();
        let mut covariance = Array3::<f32>::zeros((nx, ny, nz_half));

        for random_component in 0..3 {
            Zip::from(&mut covariance)
                .and(
                    self.spectral_stencil
                        .slice(s![.., .., .., component_a, random_component]),
                )
                .and(
                    self.spectral_stencil
                        .slice(s![.., .., .., component_b, random_component]),
                )
                .for_each(|sum, &a, &b| *sum += a * b);
        }

        covariance
    }

    /// Returns the normalized correlation matrices of the stencil.
    ///
    /// This function extracts the `Ruu`, `Rvv`, `Rww`, and `Ruw` components from
    /// the stencil and performs an inverse fourier transform to arrive at the
    /// spatial correlation. These components are normalized such that their
    /// maximum value is 1.
    ///
    /// # Returns
    ///
    /// A tuple of 3D arrays `(ruu, rvv, rww, ruw)` where each is the spatial
    /// correlation matrix for the U, V and W wind components as well as the cross
    /// correlation between U and W.
    pub fn correlation_grids(&self, execution: Execution) -> TensorComponents<f32> {
        let (mut ruu_f, mut rvv_f, mut rww_f, mut ruw_f) =
            self.compute_spectral_covariances(execution);
        let ruu: Array3<f32> = irfft3d(&mut ruu_f);
        drop(ruu_f);
        let rvv: Array3<f32> = irfft3d(&mut rvv_f);
        drop(rvv_f);
        let rww: Array3<f32> = irfft3d(&mut rww_f);
        drop(rww_f);
        let ruw: Array3<f32> = irfft3d(&mut ruw_f);
        drop(ruw_f);
        (
            ruu.mapv(|x| x / ruu[[0, 0, 0]]),
            rvv.mapv(|x| x / rvv[[0, 0, 0]]),
            rww.mapv(|x| x / rww[[0, 0, 0]]),
            ruw.mapv(|x| x / (ruu[[0, 0, 0]] * rww[[0, 0, 0]]).sqrt()),
        )
    }

    /// The `uu`, `vv`, `ww` and `uw` spectral impulse responses.
    pub fn spectral_impulses(
        &self,
        execution: Execution,
    ) -> (
        SpectralImpulseResponse,
        SpectralImpulseResponse,
        SpectralImpulseResponse,
        SpectralImpulseResponse,
    ) {
        let (kxs, kys, kzs) = self.config.aperiodic_linear_wave_numbers();
        let (ruu_f, rvv_f, rww_f, ruw_f) = self.spectral_component_grids(execution);
        let impulse_u = SpectralImpulseResponse::new(ruu_f, kxs.clone(), kys.clone(), kzs.clone());
        let impulse_v = SpectralImpulseResponse::new(rvv_f, kxs.clone(), kys.clone(), kzs.clone());
        let impulse_w = SpectralImpulseResponse::new(rww_f, kxs.clone(), kys.clone(), kzs.clone());
        let impulse_uw = SpectralImpulseResponse::new(ruw_f, kxs, kys, kzs);

        (impulse_u, impulse_v, impulse_w, impulse_uw)
    }
}

/// Fills the stencil with the decomposition `tensor(k)` of every wavenumber of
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
/// `|K|^2 < sinc_threshold / L` use the sinc-corrected tensor. Also returns
/// `(total_modes, sinc_corrected_modes)`.
fn build_spectral_stencil(
    config: &StencilConfig,
    sinc_threshold: f32,
    execution: Execution,
) -> (Array5<f32>, usize, usize) {
    let [nx, ny, nz] = config.extended_shape();
    let [lx, ly, lz] = config.extended_lengths();
    let nzh = nz / 2 + 1;

    let mut stencil: Array5<f32> = Array5::zeros((nx, ny, nzh, 3, 3));
    let (kx, ky, kz) = freq_components([lx, ly, lz], [nx, ny, nz]);
    let sinc_tensor =
        SincCorrectedMannTensor::new(1.0, config.length_scale, config.gamma, ly, lz, 1.0, 2);
    let mann_tensor = MannTensor::new(1.0, config.length_scale, config.gamma);
    let sinc_count = AtomicUsize::new(0);

    fill_stencil(&mut stencil, (&kx, &ky, &kz), execution, |k| {
        let norm = k.iter().fold(0.0, |acc, &x| acc + x * x);
        if norm < sinc_threshold / config.length_scale {
            sinc_count.fetch_add(1, Ordering::Relaxed);
            sinc_tensor.decomp(k)
        } else {
            mann_tensor.decomp(k)
        }
    });
    (stencil, nx * ny * nzh, sinc_count.into_inner())
}
