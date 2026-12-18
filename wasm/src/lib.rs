use js_sys::Float32Array;
use mannrs::ndarray::{Array1, Array3};
use mannrs::{
    mann_spectra, ConstrainedStencil, Constraint, ConstraintOptions, Execution, Stencil,
    StencilConfig,
};
use ndrustfft::{ndfft_r2c, R2cFftHandler};
use num::complex::Complex32;
use std::f32::consts::PI;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

enum BoxKind {
    Unconstrained(Stencil),
    Constrained(ConstrainedStencil),
}

#[wasm_bindgen]
pub struct TurbulenceField {
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f32,
    ly: f32,
    lz: f32,
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
    build_ms: f64,
    factorization_ms: f64,
    generate_ms: f64,
    constraint_count: usize,
    max_constraint_error: f64,
    spec_k: Vec<f32>,
    spec_uu: Vec<f32>,
    spec_vv: Vec<f32>,
    spec_ww: Vec<f32>,
    spec_uw: Vec<f32>,
    theory_k: Vec<f32>,
    theory_uu: Vec<f32>,
    theory_vv: Vec<f32>,
    theory_ww: Vec<f32>,
    theory_uw: Vec<f32>,
}

#[wasm_bindgen]
impl TurbulenceField {
    #[wasm_bindgen(getter)]
    pub fn nx(&self) -> usize {
        self.nx
    }
    #[wasm_bindgen(getter)]
    pub fn ny(&self) -> usize {
        self.ny
    }
    #[wasm_bindgen(getter)]
    pub fn nz(&self) -> usize {
        self.nz
    }
    #[wasm_bindgen(getter)]
    pub fn lx(&self) -> f32 {
        self.lx
    }
    #[wasm_bindgen(getter)]
    pub fn ly(&self) -> f32 {
        self.ly
    }
    #[wasm_bindgen(getter)]
    pub fn lz(&self) -> f32 {
        self.lz
    }
    #[wasm_bindgen(getter)]
    pub fn build_ms(&self) -> f64 {
        self.build_ms
    }
    #[wasm_bindgen(getter)]
    pub fn factorization_ms(&self) -> f64 {
        self.factorization_ms
    }
    #[wasm_bindgen(getter)]
    pub fn generate_ms(&self) -> f64 {
        self.generate_ms
    }
    #[wasm_bindgen(getter)]
    pub fn constraint_count(&self) -> usize {
        self.constraint_count
    }
    #[wasm_bindgen(getter)]
    pub fn max_constraint_error(&self) -> f64 {
        self.max_constraint_error
    }

    pub fn u(&self) -> Float32Array {
        Float32Array::from(self.u.as_slice())
    }
    pub fn v(&self) -> Float32Array {
        Float32Array::from(self.v.as_slice())
    }
    pub fn w(&self) -> Float32Array {
        Float32Array::from(self.w.as_slice())
    }
    pub fn spec_k(&self) -> Float32Array {
        Float32Array::from(self.spec_k.as_slice())
    }
    pub fn spec_uu(&self) -> Float32Array {
        Float32Array::from(self.spec_uu.as_slice())
    }
    pub fn spec_vv(&self) -> Float32Array {
        Float32Array::from(self.spec_vv.as_slice())
    }
    pub fn spec_ww(&self) -> Float32Array {
        Float32Array::from(self.spec_ww.as_slice())
    }
    pub fn spec_uw(&self) -> Float32Array {
        Float32Array::from(self.spec_uw.as_slice())
    }
    pub fn theory_k(&self) -> Float32Array {
        Float32Array::from(self.theory_k.as_slice())
    }
    pub fn theory_uu(&self) -> Float32Array {
        Float32Array::from(self.theory_uu.as_slice())
    }
    pub fn theory_vv(&self) -> Float32Array {
        Float32Array::from(self.theory_vv.as_slice())
    }
    pub fn theory_ww(&self) -> Float32Array {
        Float32Array::from(self.theory_ww.as_slice())
    }
    pub fn theory_uw(&self) -> Float32Array {
        Float32Array::from(self.theory_uw.as_slice())
    }
}

/// Computes the 1D streamwise box auto- and cross-spectra `(k1, Suu, Svv, Sww, Suw)`
/// averaged over all `(y, z)` lines, excluding the DC (`k1 = 0`) bin.
/// Matches `examples/advanced/a02_box_spectra_validation.py`.
fn compute_box_spectra(
    u: &Array3<f32>,
    v: &Array3<f32>,
    w: &Array3<f32>,
    lx: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nx, ny, nz) = u.dim();
    let n_freq = nx / 2 + 1;
    let handler: R2cFftHandler<f32> = R2cFftHandler::new(nx);

    let mut u_fft = Array3::<Complex32>::zeros((n_freq, ny, nz));
    let mut v_fft = Array3::<Complex32>::zeros((n_freq, ny, nz));
    let mut w_fft = Array3::<Complex32>::zeros((n_freq, ny, nz));

    ndfft_r2c(u, &mut u_fft, &handler, 0);
    ndfft_r2c(v, &mut v_fft, &handler, 0);
    ndfft_r2c(w, &mut w_fft, &handler, 0);

    let sampling_freq = 2.0 * PI / (lx / nx as f32);
    let normalization = (sampling_freq as f64) * (nx as f64) * ((ny * nz) as f64);
    let dk = 2.0 * PI / lx;

    let count = n_freq.saturating_sub(1);
    let mut k_vec = Vec::with_capacity(count);
    let mut suu = Vec::with_capacity(count);
    let mut svv = Vec::with_capacity(count);
    let mut sww = Vec::with_capacity(count);
    let mut suw = Vec::with_capacity(count);

    for ik in 1..n_freq {
        let mut sum_uu = 0.0_f64;
        let mut sum_vv = 0.0_f64;
        let mut sum_ww = 0.0_f64;
        let mut sum_uw = 0.0_f64;
        for iy in 0..ny {
            for iz in 0..nz {
                let uf = u_fft[[ik, iy, iz]];
                let vf = v_fft[[ik, iy, iz]];
                let wf = w_fft[[ik, iy, iz]];
                sum_uu += (uf.re as f64) * (uf.re as f64) + (uf.im as f64) * (uf.im as f64);
                sum_vv += (vf.re as f64) * (vf.re as f64) + (vf.im as f64) * (vf.im as f64);
                sum_ww += (wf.re as f64) * (wf.re as f64) + (wf.im as f64) * (wf.im as f64);
                sum_uw += (uf.re as f64) * (wf.re as f64) + (uf.im as f64) * (wf.im as f64);
            }
        }
        k_vec.push(ik as f32 * dk);
        suu.push((sum_uu / normalization) as f32);
        svv.push((sum_vv / normalization) as f32);
        sww.push((sum_ww / normalization) as f32);
        suw.push((sum_uw / normalization) as f32);
    }

    (k_vec, suu, svv, sww, suw)
}

fn compute_theoretical_spectra(
    k_min: f32,
    k_max: f32,
    ae: f32,
    length_scale: f32,
    gamma: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_pts = 56;
    let lo = k_min.max(1e-6).log10();
    let hi = k_max.max(k_min * 1.01).log10();
    let kx = Array1::linspace(lo, hi, n_pts).mapv(|x| 10.0_f32.powf(x));
    let (uu, vv, ww, uw) = mann_spectra(&kx, ae, length_scale, gamma);
    (
        kx.to_vec(),
        uu.to_vec(),
        vv.to_vec(),
        ww.to_vec(),
        uw.to_vec(),
    )
}

#[wasm_bindgen]
pub struct WasmBox {
    kind: BoxKind,
    build_ms: f64,
    factorization_ms: f64,
    constraint_count: usize,
}

#[allow(clippy::too_many_arguments)]
fn make_config(
    length_scale: f32,
    gamma: f32,
    lx: f32,
    ly: f32,
    lz: f32,
    nx: usize,
    ny: usize,
    nz: usize,
    aperiodic_x: bool,
    aperiodic_y: bool,
    aperiodic_z: bool,
) -> StencilConfig {
    StencilConfig {
        length_scale,
        gamma,
        box_lengths: [lx, ly, lz],
        grid_shape: [nx, ny, nz],
        aperiodic_axes: [aperiodic_x, aperiodic_y, aperiodic_z],
    }
}

#[wasm_bindgen]
impl WasmBox {
    #[allow(clippy::too_many_arguments)]
    pub fn new_unconstrained(
        length_scale: f32,
        gamma: f32,
        lx: f32,
        ly: f32,
        lz: f32,
        nx: usize,
        ny: usize,
        nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        sinc_threshold: f32,
    ) -> Result<WasmBox, JsValue> {
        let config = make_config(
            length_scale,
            gamma,
            lx,
            ly,
            lz,
            nx,
            ny,
            nz,
            aperiodic_x,
            aperiodic_y,
            aperiodic_z,
        );
        let (stencil, diag) =
            Stencil::try_new_with_diagnostics(config, sinc_threshold, Execution::Serial)
                .map_err(|e| JsValue::from_str(&e))?;
        Ok(WasmBox {
            kind: BoxKind::Unconstrained(stencil),
            build_ms: diag.timings.total_s * 1000.0,
            factorization_ms: 0.0,
            constraint_count: 0,
        })
    }

    /// `constraints_flat` packs 7 f32s per constraint:
    /// `[x, y, z, dir_x, dir_y, dir_z, value, ...]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_constrained_points(
        length_scale: f32,
        gamma: f32,
        lx: f32,
        ly: f32,
        lz: f32,
        nx: usize,
        ny: usize,
        nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        sinc_threshold: f32,
        constraints_flat: &[f32],
        spectral_compression_target: f64,
        refinement_iterations: usize,
    ) -> Result<WasmBox, JsValue> {
        if constraints_flat.len() % 7 != 0 {
            return Err(JsValue::from_str(
                "constraints_flat length must be a multiple of 7",
            ));
        }
        let mut constraints = Vec::with_capacity(constraints_flat.len() / 7);
        for chunk in constraints_flat.chunks_exact(7) {
            let c = Constraint::new(
                [chunk[0], chunk[1], chunk[2]],
                [chunk[3], chunk[4], chunk[5]],
                chunk[6],
            )
            .map_err(|e| JsValue::from_str(&e))?;
            constraints.push(c);
        }
        let constraint_count = constraints.len();
        let config = make_config(
            length_scale,
            gamma,
            lx,
            ly,
            lz,
            nx,
            ny,
            nz,
            aperiodic_x,
            aperiodic_y,
            aperiodic_z,
        );
        let stencil = Stencil::try_new(config, sinc_threshold, Execution::Serial)
            .map_err(|e| JsValue::from_str(&e))?;
        let options = ConstraintOptions {
            spectral_compression_target,
            refinement_iterations,
        };
        let (constrained, diag) = ConstrainedStencil::try_new_with_diagnostics(
            stencil,
            constraints,
            options,
            Execution::Serial,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        Ok(WasmBox {
            kind: BoxKind::Constrained(constrained),
            build_ms: diag.timings.total_s * 1000.0,
            factorization_ms: diag.timings.factorization_s.unwrap_or(0.0) * 1000.0,
            constraint_count,
        })
    }

    /// Constrains one y-z plane at `plane_x` using `ny * nz` grayscale pixel values
    /// ordered top-to-bottom (`row = 0..nz`), left-to-right (`col = 0..ny`),
    /// normalized to zero mean and standard deviation `intensity`.
    /// `component`: `0 = U`, `1 = V`, `2 = W`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_constrained_image(
        length_scale: f32,
        gamma: f32,
        lx: f32,
        ly: f32,
        lz: f32,
        nx: usize,
        ny: usize,
        nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        sinc_threshold: f32,
        plane_x: f32,
        grey_values: &[f32],
        intensity: f32,
        component: u8,
        spectral_compression_target: f64,
    ) -> Result<WasmBox, JsValue> {
        if grey_values.len() != ny * nz {
            return Err(JsValue::from_str(&format!(
                "expected {} grey values (ny * nz), got {}",
                ny * nz,
                grey_values.len()
            )));
        }
        let dir = match component {
            0 => [1.0, 0.0, 0.0],
            1 => [0.0, 1.0, 0.0],
            2 => [0.0, 0.0, 1.0],
            _ => return Err(JsValue::from_str("component must be 0 (U), 1 (V), or 2 (W)")),
        };

        let n = grey_values.len() as f64;
        let mean = grey_values.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = grey_values
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let std = var.sqrt();
        let scale = if std > 1e-12 {
            intensity as f64 / std
        } else {
            0.0
        };

        let dy = ly / ny as f32;
        let dz = lz / nz as f32;
        let mut constraints = Vec::with_capacity(ny * nz);
        for row in 0..nz {
            let z = (nz - 1 - row) as f32 * dz;
            for col in 0..ny {
                let y = col as f32 * dy;
                let raw = grey_values[row * ny + col] as f64;
                let val = ((raw - mean) * scale) as f32;
                let c = Constraint::new([plane_x, y, z], dir, val)
                    .map_err(|e| JsValue::from_str(&e))?;
                constraints.push(c);
            }
        }
        let constraint_count = constraints.len();

        let config = make_config(
            length_scale,
            gamma,
            lx,
            ly,
            lz,
            nx,
            ny,
            nz,
            aperiodic_x,
            aperiodic_y,
            aperiodic_z,
        );
        let stencil = Stencil::try_new(config, sinc_threshold, Execution::Serial)
            .map_err(|e| JsValue::from_str(&e))?;
        let options = ConstraintOptions {
            spectral_compression_target,
            refinement_iterations: 0,
        };
        let (constrained, diag) = ConstrainedStencil::try_new_with_diagnostics(
            stencil,
            constraints,
            options,
            Execution::Serial,
        )
        .map_err(|e| JsValue::from_str(&e))?;

        Ok(WasmBox {
            kind: BoxKind::Constrained(constrained),
            build_ms: diag.timings.total_s * 1000.0,
            factorization_ms: diag.timings.factorization_s.unwrap_or(0.0) * 1000.0,
            constraint_count,
        })
    }

    pub fn generate(&self, ae: f32, seed: u32) -> TurbulenceField {
        let ((u, v, w), config, generate_ms, constraint_count, max_constraint_error) =
            match &self.kind {
                BoxKind::Unconstrained(stencil) => {
                    let (fields, diag) = stencil.generate_turbulence_with_diagnostics(
                        ae,
                        seed as u64,
                        Execution::Serial,
                    );
                    (
                        fields,
                        stencil.config(),
                        diag.timings.total_s * 1000.0,
                        0,
                        0.0,
                    )
                }
                BoxKind::Constrained(constrained) => {
                    let (fields, diag) = constrained.generate_turbulence_with_diagnostics(
                        ae,
                        seed as u64,
                        Execution::Serial,
                    );
                    let max_err = diag
                        .constraints
                        .as_ref()
                        .map(|c| c.max_abs_error)
                        .unwrap_or(0.0);
                    (
                        fields,
                        constrained.stencil.config(),
                        diag.timings.total_s * 1000.0,
                        self.constraint_count,
                        max_err,
                    )
                }
            };

        let [nx, ny, nz] = config.grid_shape;
        let [lx, ly, lz] = config.box_lengths;
        let (spec_k, spec_uu, spec_vv, spec_ww, spec_uw) = compute_box_spectra(&u, &v, &w, lx);
        let k_min = spec_k.first().copied().unwrap_or(1e-3);
        let k_max = spec_k.last().copied().unwrap_or(1.0);
        let (theory_k, theory_uu, theory_vv, theory_ww, theory_uw) =
            compute_theoretical_spectra(k_min, k_max, ae, config.length_scale, config.gamma);

        TurbulenceField {
            nx,
            ny,
            nz,
            lx,
            ly,
            lz,
            u: u.into_raw_vec_and_offset().0,
            v: v.into_raw_vec_and_offset().0,
            w: w.into_raw_vec_and_offset().0,
            build_ms: self.build_ms,
            factorization_ms: self.factorization_ms,
            generate_ms,
            constraint_count,
            max_constraint_error,
            spec_k,
            spec_uu,
            spec_vv,
            spec_ww,
            spec_uw,
            theory_k,
            theory_uu,
            theory_vv,
            theory_ww,
            theory_uw,
        }
    }
}
