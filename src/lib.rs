//! Coherence turbulence box generation using the Mann turbulence model.
//!
//! `Mannrs` provides a computationally efficient module for generating Mann
//! turbulence boxes for wind turbine simulations. `Mannrs` is designed to be
//! called from Python, however the underlying functions are also available in
//! rust.
//!
//! A box is described by a [`StencilConfig`] and precomputed once as a
//! [`Stencil`], which then generates any number of realizations. Velocity
//! projections at chosen points are imposed by wrapping the stencil in a
//! [`ConstrainedStencil`] built from [`Constraint`]s and [`ConstraintOptions`].
//! Every computation takes an [`Execution`] to run serially or on the Rayon
//! pool.
//!
//! ```ignore
//! use mannrs::{Execution, Stencil, StencilConfig};
//!
//! let config = StencilConfig {
//!     length_scale: 30.0,
//!     gamma: 3.9,
//!     box_lengths: [256.0, 64.0, 64.0],
//!     grid_shape: [64, 16, 16],
//!     aperiodic_axes: [false, true, true],
//! };
//! let stencil = Stencil::try_new(config, 0.0, Execution::Parallel)?;
//! let (u, v, w) = stencil.generate_turbulence(0.05, 1, Execution::Parallel);
//! ```
//!
//! The Python bindings are behind the `python` feature, which is off by
//! default. `ndarray` is re-exported so that its version need not be matched.
mod constraint_system;
mod constraints;
mod diagnostics;
mod fft;
mod generation;
mod numerics;
#[cfg(feature = "python")]
mod python_interface;
mod spectral_impulse;
mod spectral_support;
mod stencil;
pub mod tensors;
mod tests;

use ndarray::prelude::*;
use std::f32::consts::PI;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub(crate) use web_time::Instant;

pub use ndarray;

pub use self::constraints::{ConstrainedStencil, Constraint, ConstraintOptions};
pub use self::diagnostics::{
    BuildDiagnostics, BuildTimings, ConstraintBuildDiagnostics, ConstraintTurbulenceDiagnostics,
    TurbulenceDiagnostics, TurbulenceTimings,
};
pub use self::fft::Execution;
use self::numerics::trapezoidal_integral_2d;
pub use self::spectral_impulse::SpectralImpulseResponse;
pub use self::stencil::{Stencil, StencilConfig};
use self::tensors::{MannTensor, SpectralTensor};

/// Mann spectra `(uu, vv, ww, uw)` at the longitudinal wave numbers `kx`,
/// integrated over the lateral wave numbers.
///
/// `ae` is $\alpha\epsilon^{2/3}$, `l` the length scale $L$ and `gamma` the
/// lifetime parameter $\Gamma$.
pub fn mann_spectra(
    kx: &Array1<f32>,
    ae: f32,
    l: f32,
    gamma: f32,
) -> (Array1<f32>, Array1<f32>, Array1<f32>, Array1<f32>) {
    let tensor_gen = MannTensor::new(ae, l, gamma);
    let nr = 150;
    let ntheta = 30;

    let rs = Array1::linspace(-4.0, 7.0, nr).mapv(|x| 10f32.powf(x));
    let thetas = Array1::linspace(0.0, 2.0 * PI, ntheta);

    let mut uu_vals = Array1::zeros(kx.len());
    let mut vv_vals = Array1::zeros(kx.len());
    let mut ww_vals = Array1::zeros(kx.len());
    let mut uw_vals = Array1::zeros(kx.len());

    for (idx, &kx_val) in kx.iter().enumerate() {
        let mut uu_grid = Array::zeros((nr, ntheta));
        let mut vv_grid = Array::zeros((nr, ntheta));
        let mut ww_grid = Array::zeros((nr, ntheta));
        let mut uw_grid = Array::zeros((nr, ntheta));

        for (i, &r) in rs.iter().enumerate() {
            for (j, &theta) in thetas.iter().enumerate() {
                let ky = r * theta.cos();
                let kz = r * theta.sin();
                let tensor = tensor_gen.tensor(&[kx_val, ky, kz]);
                uu_grid[[i, j]] = r * tensor[[0, 0]];
                vv_grid[[i, j]] = r * tensor[[1, 1]];
                ww_grid[[i, j]] = r * tensor[[2, 2]];
                uw_grid[[i, j]] = r * tensor[[0, 2]];
            }
        }

        uu_vals[idx] = trapezoidal_integral_2d(&uu_grid, &rs, &thetas);
        vv_vals[idx] = trapezoidal_integral_2d(&vv_grid, &rs, &thetas);
        ww_vals[idx] = trapezoidal_integral_2d(&ww_grid, &rs, &thetas);
        uw_vals[idx] = trapezoidal_integral_2d(&uw_grid, &rs, &thetas);
    }

    (uu_vals, vv_vals, ww_vals, uw_vals)
}
