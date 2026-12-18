use crate::constraint_system::{
    fourier_observation_grid_with_execution, observations, Factorization, Observation,
    ObservationPhases, PairEvaluator,
};
use crate::diagnostics::{
    BuildDiagnostics, BuildTimings, ConstraintBuildDiagnostics, ConstraintTurbulenceDiagnostics,
    TurbulenceDiagnostics, TurbulenceTimings,
};
use crate::fft::Execution;
use crate::spectral_support::{build_retained_spectrum, kernel_index, RetainedSpectrum};
use crate::stencil::{Stencil, VelocityComponents};

use ndarray::prelude::*;
use num::complex::{Complex32, Complex64};
use rayon::prelude::*;
use std::time::Instant;

/// The scalar projection `direction . u(position) = value` of the velocity
/// field at a point.
#[derive(Clone, Debug)]
pub struct Constraint {
    pub position: [f32; 3],
    /// A unit vector.
    pub direction: [f32; 3],
    pub value: f32,
}

impl Constraint {
    /// Builds the constraint `direction . u(position) = value`, rescaling so
    /// that `direction` is a unit vector (`value` is scaled with it, which
    /// leaves the constraint unchanged).
    pub fn new(position: [f32; 3], direction: [f32; 3], value: f32) -> Result<Self, String> {
        let norm = direction.iter().map(|c| c * c).sum::<f32>().sqrt();
        if !position
            .iter()
            .chain(&direction)
            .chain(&[value])
            .all(|v| v.is_finite())
        {
            return Err("constraint coordinates, direction and value must be finite".to_string());
        }
        if norm == 0.0 {
            return Err("constraint direction must be nonzero".to_string());
        }
        Ok(Constraint {
            position,
            direction: direction.map(|c| c / norm),
            value: value / norm,
        })
    }

    /// Streamwise velocity `u(position) = value`.
    pub fn u(position: [f32; 3], value: f32) -> Result<Self, String> {
        Self::new(position, [1.0, 0.0, 0.0], value)
    }

    /// Lateral velocity `v(position) = value`.
    pub fn v(position: [f32; 3], value: f32) -> Result<Self, String> {
        Self::new(position, [0.0, 1.0, 0.0], value)
    }

    /// Vertical velocity `w(position) = value`.
    pub fn w(position: [f32; 3], value: f32) -> Result<Self, String> {
        Self::new(position, [0.0, 0.0, 1.0], value)
    }

    /// Line-of-sight projection `n . u(position) = value` of a beam pointing
    /// outward from the lidar, with azimuth measured from `+x` toward `+y` and
    /// elevation above horizontal, both in radians. A radial velocity that is
    /// positive toward the instrument must be negated by the caller.
    pub fn los_az_el(
        position: [f32; 3],
        azimuth_rad: f32,
        elevation_rad: f32,
        value: f32,
    ) -> Result<Self, String> {
        let (sin_az, cos_az) = azimuth_rad.sin_cos();
        let (sin_el, cos_el) = elevation_rad.sin_cos();
        Self::new(position, [cos_el * cos_az, cos_el * sin_az, sin_el], value)
    }
}

/// How the constraint system is solved and applied.
#[derive(Clone, Debug)]
pub struct ConstraintOptions {
    /// `0` solves the dense system. A positive value drops matrix entries
    /// `|A_ij| <= correlation_threshold` for a sparse solve, which is rarely
    /// cheaper for correlated turbulence and leaves a residual.
    pub correlation_threshold: f32,
    /// Fraction of the spectral support to discard, in `[0, 1)`.
    pub spectral_compression_target: f64,
    /// Refinement passes per realization for constraints off the grid nodes.
    pub refinement_iterations: usize,
}

/// Constrains a Mann turbulence field to prescribed velocity projections.
///
/// The correction is the superposition of the retained spectral correlation
/// kernels `C^f(k)` shifted to the constraint positions `x_c,i`:
/// `u^f(k) = u_cont^f(k) + sum_i exp(-2 pi i k.x_c,i) C^f(k) n_i s_i`, with the
/// scalar weights `s_i` solving `A s = d - n^T u_cont(x_c)`.
///
/// `A` is exact for constraints on grid nodes. For the others its entries are
/// interpolated from a lag table, which is cheap but approximate, so each
/// realization refines the weights `refinement_iterations` times against the
/// exact response of the correction (zero passes is plain interpolation).
pub struct ConstrainedStencil {
    pub stencil: Stencil,
    pub constraints: Vec<Constraint>,
    observations: Vec<Observation>,
    spectrum: RetainedSpectrum,
    system: Factorization,
    /// Constraints summed spectrally, with their phases.
    direct: Vec<usize>,
    phases: Vec<Option<ObservationPhases>>,
    /// Constraints on grid nodes, transformed together with one FFT.
    fft: Vec<usize>,
    /// Refinement passes per realization for constraints off the grid nodes.
    pub refinement_iterations: usize,
    /// Fraction of dropped entries of the constraint matrix.
    pub sparsity: f64,
    /// Fraction of the spectral support that was discarded.
    pub spectral_compression: f64,
    build_diagnostics: BuildDiagnostics,
}

struct SolveReport {
    errors: Vec<f64>,
    error_history: Vec<f64>,
    refinement_iterations_used: usize,
    stopped_early: bool,
}

impl ConstrainedStencil {
    /// Builds the constraint system with serial or parallel matrix assembly
    /// and factorization.
    pub fn try_new(
        stencil: Stencil,
        constraints: Vec<Constraint>,
        options: ConstraintOptions,
        execution: Execution,
    ) -> Result<Self, String> {
        Self::build(stencil, constraints, options, None, execution).map(|(cs, _)| cs)
    }

    /// Builds the constraint system and returns build diagnostics alongside it.
    pub fn try_new_with_diagnostics(
        stencil: Stencil,
        constraints: Vec<Constraint>,
        options: ConstraintOptions,
        execution: Execution,
    ) -> Result<(Self, BuildDiagnostics), String> {
        Self::build(stencil, constraints, options, None, execution)
    }

    pub fn build_diagnostics(&self) -> &BuildDiagnostics {
        &self.build_diagnostics
    }

    /// `use_fft` overrides the choice between transforming the grid-aligned
    /// constraints with an FFT and summing them directly.
    fn build(
        stencil: Stencil,
        constraints: Vec<Constraint>,
        options: ConstraintOptions,
        use_fft: Option<bool>,
        execution: Execution,
    ) -> Result<(Self, BuildDiagnostics), String> {
        let t_constraint_build = Instant::now();
        let ConstraintOptions {
            correlation_threshold,
            spectral_compression_target,
            refinement_iterations,
        } = options;
        if constraints.is_empty() {
            return Err("at least one wind constraint is required".to_string());
        }
        if !correlation_threshold.is_finite() || correlation_threshold < 0.0 {
            return Err("corr_thres must be finite and non-negative".to_string());
        }
        if !(0.0..1.0).contains(&spectral_compression_target) {
            return Err("spectral_compression_target must be in [0, 1)".to_string());
        }
        let observations = observations(stencil.config(), &constraints)?;

        let t_retained = Instant::now();
        let (spectrum, spectral_compression) =
            build_retained_spectrum(&stencil, spectral_compression_target)?;
        let retained_spectrum_s = t_retained.elapsed().as_secs_f64();

        let n_observations = observations.len();
        let n_on_grid = observations.iter().filter(|o| o.aligned.is_some()).count();
        let n_off_grid = n_observations - n_on_grid;
        let n_snapped = observations
            .iter()
            .filter(|o| o.aligned.is_some() && o.snap_distance_grid > 0.0)
            .count();
        let max_snap_distance_grid = observations
            .iter()
            .filter(|o| o.aligned.is_some())
            .map(|o| o.snap_distance_grid)
            .fold(0.0_f64, f64::max);

        let n_ext = spectrum.shape.iter().product::<usize>() as f64;
        let (nx, ny, nz) = spectrum.dim();
        let direct_cost = n_on_grid as f64 * (nx * ny * nz) as f64 * 14.0;
        let fft_cost = 3.0 * 2.5 * n_ext * n_ext.log2();
        let use_fft = use_fft.unwrap_or(fft_cost < direct_cost);

        let is_direct: Vec<bool> = observations
            .iter()
            .map(|o| o.aligned.is_none() || !use_fft)
            .collect();

        let t_phases = Instant::now();
        let phase = |(o, &direct): (&Observation, &bool)| {
            direct.then(|| ObservationPhases::new(&spectrum, o.grid_position))
        };
        let phases: Vec<Option<ObservationPhases>> = match execution {
            Execution::Serial => observations.iter().zip(&is_direct).map(phase).collect(),
            Execution::Parallel => observations.par_iter().zip(&is_direct).map(phase).collect(),
        };
        let phases_s = t_phases.elapsed().as_secs_f64();

        let t_lag = Instant::now();
        let evaluator = PairEvaluator::new(&spectrum, &observations);
        let lag_tables_s = t_lag.elapsed().as_secs_f64();

        let (system, factor_stats) =
            Factorization::new(&evaluator, correlation_threshold, execution)?;
        let sparsity = factor_stats.sparsity;

        let indices = |wanted: bool| -> Vec<usize> {
            (0..observations.len())
                .filter(|&i| is_direct[i] == wanted)
                .collect()
        };
        let direct = indices(true);
        let fft = indices(false);

        let base = stencil.build_diagnostics().clone();
        let constraint_elapsed_s = t_constraint_build.elapsed().as_secs_f64();
        let diagnostics = BuildDiagnostics {
            length_scale: base.length_scale,
            gamma: base.gamma,
            sinc_threshold: base.sinc_threshold,
            grid_shape: base.grid_shape,
            extended_shape: base.extended_shape,
            box_lengths: base.box_lengths,
            spacing: base.spacing,
            aperiodic_axes: base.aperiodic_axes,
            parallel: matches!(execution, Execution::Parallel),
            constrained: true,
            total_spectral_modes: base.total_spectral_modes,
            sinc_corrected_modes: base.sinc_corrected_modes,
            timings: BuildTimings {
                total_s: base.timings.total_s + constraint_elapsed_s,
                spectral_stencil_s: base.timings.spectral_stencil_s,
                retained_spectrum_s: Some(retained_spectrum_s),
                phases_s: Some(phases_s),
                lag_tables_s: Some(lag_tables_s),
                matrix_assembly_s: Some(factor_stats.matrix_assembly_s),
                factorization_s: Some(factor_stats.factorization_s),
            },
            constraints: Some(ConstraintBuildDiagnostics {
                n_observations,
                n_on_grid,
                n_off_grid,
                n_snapped,
                max_snap_distance_grid,
                n_direct: direct.len(),
                n_fft: fft.len(),
                use_fft,
                retained_spectrum_shape: [nx, ny, nz],
                spectral_compression_target,
                spectral_compression,
                solver: factor_stats.solver,
                correlation_threshold,
                sparsity,
                refinement_iterations,
            }),
        };

        let cs = ConstrainedStencil {
            direct,
            fft,
            stencil,
            constraints,
            observations,
            spectrum,
            system,
            phases,
            refinement_iterations,
            sparsity,
            spectral_compression,
            build_diagnostics: diagnostics.clone(),
        };
        Ok((cs, diagnostics))
    }

    /// `d_i - n_i^T u_cont(x_c,i)`: grid-aligned constraints read the generated
    /// field, the others evaluate the Fourier series of the extended spectrum.
    fn residual(
        &self,
        fields: Option<&[Array3<f32>; 3]>,
        spectra: &[Array3<Complex32>; 3],
        execution: Execution,
    ) -> Vec<f64> {
        let observe = |o: &Observation| {
            let observed = match (o.aligned, fields) {
                (Some(g), Some(fields)) => {
                    (0..3).map(|c| o.direction[c] * fields[c][g] as f64).sum()
                }
                _ => fourier_observation_grid_with_execution(
                    [&spectra[0], &spectra[1], &spectra[2]],
                    o.grid_position,
                    o.direction,
                    execution,
                ),
            };
            o.value - observed
        };
        match execution {
            Execution::Serial => self.observations.iter().map(observe).collect(),
            Execution::Parallel => self.observations.par_iter().map(observe).collect(),
        }
    }

    /// The correction spectrum `C^f(k) sum_i exp(-2 pi i k.x_c,i) n_i s_i` on
    /// the retained support, with shape `(nx, ny, nz, 3)`.
    fn correction(&self, weights: &[f64], execution: Execution) -> Array4<Complex32> {
        let (nx, ny, nz) = self.spectrum.dim();
        let mut g = Array4::<Complex32>::zeros((nx, ny, nz, 3));

        if !self.direct.is_empty() {
            let terms: Vec<(&ObservationPhases, [f64; 3])> = self
                .direct
                .iter()
                .map(|&j| {
                    let o = &self.observations[j];
                    (
                        self.phases[j].as_ref().unwrap(),
                        o.direction.map(|d| d * weights[j]),
                    )
                })
                .collect();
            let fill = |(ix, mut slab): (usize, ArrayViewMut3<'_, Complex32>)| {
                let data = slab.as_slice_mut().unwrap();
                for (phase, amplitude) in &terms {
                    let px = phase.x[ix].conj();
                    for iy in 0..ny {
                        let pxy = px * phase.y[iy].conj();
                        for iz in 0..nz {
                            let p = pxy * phase.z[iz].conj();
                            for c in 0..3 {
                                let v = &mut data[((iy * nz) + iz) * 3 + c];
                                v.re += (p.re * amplitude[c]) as f32;
                                v.im += (p.im * amplitude[c]) as f32;
                            }
                        }
                    }
                }
            };
            match execution {
                Execution::Serial => g.outer_iter_mut().enumerate().for_each(fill),
                Execution::Parallel => g
                    .outer_iter_mut()
                    .into_par_iter()
                    .enumerate()
                    .for_each(fill),
            }
        }

        for c in 0..3 {
            if self
                .fft
                .iter()
                .all(|&j| self.observations[j].direction[c] == 0.0)
            {
                continue;
            }
            let mut grid = Array3::<f32>::zeros(self.spectrum.shape);
            for &j in &self.fft {
                let o = &self.observations[j];
                grid[o.aligned.unwrap()] += (o.direction[c] * weights[j]) as f32;
            }
            let transformed = execution.rfft3d(&mut grid);
            for ((ix, iy, iz), value) in g.slice_mut(s![.., .., .., c]).indexed_iter_mut() {
                *value += transformed[[
                    self.spectrum.x[ix].index,
                    self.spectrum.y[iy].index,
                    self.spectrum.z[iz].index,
                ]];
            }
        }

        let kernels: Vec<&[f32]> = self
            .spectrum
            .kernels
            .iter()
            .map(|k| k.as_slice().unwrap())
            .collect();
        let apply = |(ix, mut slab): (usize, ArrayViewMut3<'_, Complex32>)| {
            let data = slab.as_slice_mut().unwrap();
            for k in 0..ny * nz {
                let base = ix * ny * nz + k;
                let v = [data[3 * k], data[3 * k + 1], data[3 * k + 2]];
                for a in 0..3 {
                    data[3 * k + a] = (0..3)
                        .map(|b| v[b] * kernels[kernel_index(a, b)][base])
                        .sum();
                }
            }
        };
        match execution {
            Execution::Serial => g.outer_iter_mut().enumerate().for_each(apply),
            Execution::Parallel => g
                .outer_iter_mut()
                .into_par_iter()
                .enumerate()
                .for_each(apply),
        }
        g
    }

    /// `n_i^T u_corr(x_c,i)` of the correction spectrum: the exact response that
    /// the matrix `A` approximates. Grid-aligned constraints read the inverse
    /// transform, the others sum the retained spectrum.
    fn observe(&self, correction: &Array4<Complex32>, execution: Execution) -> Vec<f64> {
        let mut observed = vec![0.0; self.observations.len()];
        if !self.fft.is_empty() {
            let fields: [Array3<f32>; 3] = std::array::from_fn(|c| {
                let mut spectrum = self.spectrum.embed(&correction.index_axis(Axis(3), c));
                execution.irfft3d(&mut spectrum)
            });
            for &j in &self.fft {
                let o = &self.observations[j];
                let g = o.aligned.unwrap();
                observed[j] = (0..3).map(|c| o.direction[c] * fields[c][g] as f64).sum();
            }
        }

        let (nx, ny, nz) = self.spectrum.dim();
        let data = correction.as_slice().unwrap();
        let n_ext = self.spectrum.shape.iter().product::<usize>() as f64;
        let observe_direct = |&j: &usize| {
            let (o, phase) = (&self.observations[j], self.phases[j].as_ref().unwrap());
            let pz: Vec<Complex64> = (0..nz)
                .map(|k| phase.z[k] * self.spectrum.z_weight(k))
                .collect();
            let mut total = Complex64::new(0.0, 0.0);
            for ix in 0..nx {
                for iy in 0..ny {
                    let mut row = Complex64::new(0.0, 0.0);
                    let base = (ix * ny + iy) * nz * 3;
                    for (iz, p) in pz.iter().enumerate() {
                        let v = &data[base + 3 * iz..base + 3 * iz + 3];
                        let re: f64 = (0..3).map(|c| o.direction[c] * v[c].re as f64).sum();
                        let im: f64 = (0..3).map(|c| o.direction[c] * v[c].im as f64).sum();
                        row += p * Complex64::new(re, im);
                    }
                    total += row * phase.x[ix] * phase.y[iy];
                }
            }
            (j, total.re / n_ext)
        };
        let direct: Vec<(usize, f64)> = match execution {
            Execution::Serial => self.direct.iter().map(observe_direct).collect(),
            Execution::Parallel => self.direct.par_iter().map(observe_direct).collect(),
        };
        for (j, value) in direct {
            observed[j] = value;
        }
        observed
    }

    /// Solves `A s = residual` and returns the correction spectrum of the
    /// weights. If any constraint is off the grid nodes, `A` is approximate:
    /// each refinement pass solves again for the exact remaining error, and
    /// stops early if the error grows. With `report`, also returns the
    /// remaining error `d - n^T u(x_c)` of every constraint and refinement
    /// convergence details.
    fn solve(
        &self,
        residual: &[f64],
        execution: Execution,
        report: bool,
    ) -> (Array4<Complex32>, Option<SolveReport>) {
        let mut weights = self.system.solve(residual, execution);
        let mut correction = self.correction(&weights, execution);
        let steps = if self.observations.iter().any(|o| o.aligned.is_none()) {
            self.refinement_iterations
        } else {
            0
        };

        let mut previous: Option<(Array4<Complex32>, Vec<f64>, f64)> = None;
        let mut error_history = Vec::new();
        let mut errors = None;
        let mut refinement_iterations_used = 0;
        let mut stopped_early = false;

        for step in 0..=steps {
            if step == steps && !report {
                break;
            }
            let observed = self.observe(&correction, execution);
            let error: Vec<f64> = residual.iter().zip(&observed).map(|(r, o)| r - o).collect();
            let norm = error.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
            if let Some((c, e, n)) = previous.take() {
                if norm > n {
                    correction = c;
                    errors = Some(e);
                    stopped_early = true;
                    break;
                }
            }
            error_history.push(norm);
            refinement_iterations_used = step;
            if step == steps {
                errors = Some(error);
                break;
            }
            let delta = self.system.solve(&error, execution);
            weights = weights.iter().zip(&delta).map(|(w, d)| w + d).collect();
            let next = self.correction(&weights, execution);
            previous = Some((std::mem::replace(&mut correction, next), error, norm));
        }

        let solve_report = errors.map(|errors| SolveReport {
            errors,
            error_history,
            refinement_iterations_used,
            stopped_early,
        });
        (correction, solve_report)
    }

    fn generate(
        &self,
        ae: f32,
        seed: u64,
        execution: Execution,
        report: bool,
    ) -> (VelocityComponents<f32>, Option<TurbulenceDiagnostics>) {
        let t_total = Instant::now();
        let [nx, ny, nz] = self.stencil.config().grid_shape;
        let inverse = |spectrum: &mut Array3<Complex32>| {
            let field = execution.irfft3d(spectrum);
            field.slice(s![..nx, ..ny, ..nz]).to_owned()
        };

        let t_spec = Instant::now();
        let (u_f, v_f, w_f) = self.stencil.generate_velocity_spectra(ae, seed, execution);
        let spectral_generation_s = t_spec.elapsed().as_secs_f64();

        let mut spectra = [u_f, v_f, w_f];
        let has_aligned = self.observations.iter().any(|o| o.aligned.is_some());
        let t_fft1 = Instant::now();
        let fields: Option<[Array3<f32>; 3]> =
            has_aligned.then(|| std::array::from_fn(|c| inverse(&mut spectra[c])));
        let mut inverse_fft_s = t_fft1.elapsed().as_secs_f64();

        let t_res = Instant::now();
        let residual = self.residual(fields.as_ref(), &spectra, execution);
        let residual_s = t_res.elapsed().as_secs_f64();

        let t_solve = Instant::now();
        let (correction, solve_report) = self.solve(&residual, execution, report);
        let solve_s = t_solve.elapsed().as_secs_f64();

        let t_fft2 = Instant::now();
        let [u, v, w]: [Array3<f32>; 3] = std::array::from_fn(|c| {
            let mut spectrum = self.spectrum.embed(&correction.index_axis(Axis(3), c));
            match &fields {
                Some(fields) => &fields[c] + &inverse(&mut spectrum),
                None => {
                    spectrum += &spectra[c];
                    inverse(&mut spectrum)
                }
            }
        });
        inverse_fft_s += t_fft2.elapsed().as_secs_f64();
        let total_s = t_total.elapsed().as_secs_f64();

        let diagnostics = solve_report.map(|sr| {
            let initial_max_abs_error = residual.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
            let max_abs_error = sr.errors.iter().fold(0.0_f64, |m, e| m.max(e.abs()));
            let rmse = if sr.errors.is_empty() {
                0.0
            } else {
                (sr.errors.iter().map(|e| e * e).sum::<f64>() / sr.errors.len() as f64).sqrt()
            };
            TurbulenceDiagnostics {
                ae,
                seed,
                parallel: matches!(execution, Execution::Parallel),
                constrained: true,
                timings: TurbulenceTimings {
                    total_s,
                    spectral_generation_s,
                    residual_s: Some(residual_s),
                    solve_s: Some(solve_s),
                    inverse_fft_s,
                },
                constraints: Some(ConstraintTurbulenceDiagnostics {
                    refinement_iterations_used: sr.refinement_iterations_used,
                    stopped_early: sr.stopped_early,
                    initial_max_abs_error,
                    max_abs_error,
                    rmse,
                    error_history: sr.error_history,
                    errors: sr.errors,
                }),
            }
        });

        ((u, v, w), diagnostics)
    }

    /// Generates the constrained velocity components on the box grid.
    pub fn generate_turbulence(
        &self,
        ae: f32,
        seed: u64,
        execution: Execution,
    ) -> VelocityComponents<f32> {
        self.generate(ae, seed, execution, false).0
    }

    /// Generates the constrained velocity components on the box grid alongside
    /// generation diagnostics (including remaining constraint errors).
    pub fn generate_turbulence_with_diagnostics(
        &self,
        ae: f32,
        seed: u64,
        execution: Execution,
    ) -> (VelocityComponents<f32>, TurbulenceDiagnostics) {
        let (fields, diagnostics) = self.generate(ae, seed, execution, true);
        (fields, diagnostics.unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraint_system::fourier_observation_grid;
    use crate::fft::irfft3d;
    use crate::stencil::StencilConfig;

    fn stencil(aperiodic: bool) -> Stencil {
        Stencil::try_new(
            StencilConfig {
                length_scale: 1.0,
                gamma: 1.0,
                box_lengths: [8.0, 6.0, 6.0],
                grid_shape: [8, 6, 6],
                aperiodic_axes: [aperiodic; 3],
            },
            0.0,
            Execution::Serial,
        )
        .unwrap()
    }

    /// A length scale of several grid spacings concentrates the spectrum on the
    /// low modes, so that compression has something to discard.
    fn smooth_stencil(aperiodic: bool) -> Stencil {
        Stencil::try_new(
            StencilConfig {
                length_scale: 6.0,
                gamma: 1.0,
                box_lengths: [16.0, 12.0, 12.0],
                grid_shape: [16, 12, 12],
                aperiodic_axes: [aperiodic; 3],
            },
            0.0,
            Execution::Serial,
        )
        .unwrap()
    }

    fn constraint(position: [f32; 3], direction: [f32; 3], value: f32) -> Constraint {
        Constraint::new(position, direction, value).unwrap()
    }

    fn options(
        correlation_threshold: f32,
        spectral_compression_target: f64,
        refinement_iterations: usize,
    ) -> ConstraintOptions {
        ConstraintOptions {
            correlation_threshold,
            spectral_compression_target,
            refinement_iterations,
        }
    }

    /// Builds with parallel assembly and factorization.
    fn constrain(
        stencil: Stencil,
        constraints: Vec<Constraint>,
        correlation_threshold: f32,
        spectral_compression_target: f64,
        refinement_iterations: usize,
    ) -> Result<ConstrainedStencil, String> {
        ConstrainedStencil::try_new(
            stencil,
            constraints,
            options(
                correlation_threshold,
                spectral_compression_target,
                refinement_iterations,
            ),
            Execution::Parallel,
        )
    }

    /// On-grid and off-grid constraints with U, V, W and tilted LOS directions.
    fn mixed_constraints() -> Vec<Constraint> {
        vec![
            constraint([1.0, 2.0, 1.0], [1.0, 0.0, 0.0], 1.5),
            constraint([3.0, 2.0, 2.0], [0.0, 1.0, 0.0], -0.7),
            constraint([2.0, 4.0, 3.0], [0.0, 0.0, 1.0], 0.4),
            constraint([4.5, 1.2, 3.3], [0.5, -0.4, 0.3], 0.9),
            constraint([6.2, 3.1, 0.5], [0.8, 0.1, 0.5], -1.1),
            constraint([5.0, 3.0, 4.0], [-0.3, 0.6, 0.7], 0.2),
        ]
    }

    /// Fourier observation of the corrected extended spectrum at each
    /// constraint minus its target.
    fn observation_errors(cs: &ConstrainedStencil, ae: f32, seed: u64) -> Vec<f64> {
        let (u, v, w) = cs
            .stencil
            .generate_velocity_spectra(ae, seed, Execution::Serial);
        let mut spectra = [u, v, w];
        let fields: [Array3<f32>; 3] = std::array::from_fn(|c| irfft3d(&mut spectra[c]));
        let residual = cs.residual(Some(&fields), &spectra, Execution::Serial);
        let (correction, _) = cs.solve(&residual, Execution::Serial, false);
        let corrected: [Array3<Complex32>; 3] = std::array::from_fn(|c| {
            &spectra[c] + &cs.spectrum.embed(&correction.index_axis(Axis(3), c))
        });
        cs.observations
            .iter()
            .map(|o| {
                fourier_observation_grid(
                    [&corrected[0], &corrected[1], &corrected[2]],
                    o.grid_position,
                    o.direction,
                ) - o.value
            })
            .collect()
    }

    #[test]
    fn constraint_normalizes_direction_and_rejects_zero() {
        let c = Constraint::new([0.0; 3], [0.0, 3.0, 4.0], 10.0).unwrap();
        assert!((c.direction[1] - 0.6).abs() < 1e-6 && (c.direction[2] - 0.8).abs() < 1e-6);
        assert!((c.value - 2.0).abs() < 1e-6);
        assert!(Constraint::new([0.0; 3], [0.0; 3], 1.0).is_err());
        assert!(Constraint::new([f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0).is_err());
    }

    #[test]
    fn component_and_los_constructors_build_unit_directions() {
        let at = [1.0, 2.0, 3.0];
        assert_eq!(Constraint::u(at, 4.0).unwrap().direction, [1.0, 0.0, 0.0]);
        assert_eq!(Constraint::v(at, 4.0).unwrap().direction, [0.0, 1.0, 0.0]);
        assert_eq!(Constraint::w(at, 4.0).unwrap().direction, [0.0, 0.0, 1.0]);

        // Azimuth runs from +x toward +y and elevation up from horizontal.
        let los = Constraint::los_az_el(at, 90f32.to_radians(), 30f32.to_radians(), 5.0).unwrap();
        let expected = [0.0, 0.866_025_4, 0.5];
        assert!(los
            .direction
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-6));
        assert_eq!(los.value, 5.0);
        assert!(Constraint::los_az_el(at, f32::NAN, 0.0, 1.0).is_err());
        assert!(Constraint::u(at, f32::INFINITY).is_err());
    }

    #[test]
    fn odd_periodic_nz_is_rejected_not_a_panic() {
        let config = |box_lengths: [f32; 3], nz, aperiodic_z| StencilConfig {
            length_scale: 1.0,
            gamma: 1.0,
            box_lengths,
            grid_shape: [8, 6, nz],
            aperiodic_axes: [false, false, aperiodic_z],
        };
        let params = |aperiodic_z, nz| {
            Stencil::try_new(
                config([8.0, 6.0, 7.0], nz, aperiodic_z),
                0.0,
                Execution::Serial,
            )
        };
        assert!(params(false, 7).err().unwrap().contains("Nz must be even"));
        assert!(params(true, 7).is_ok());
        assert!(params(false, 0).is_err());
        let invalid_length =
            Stencil::try_new(config([-8.0, 6.0, 6.0], 6, false), 0.0, Execution::Serial);
        assert!(invalid_length.is_err());
    }

    #[test]
    fn constraints_outside_grid_domain_are_rejected() {
        let error = constrain(
            stencil(false),
            vec![constraint([8.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0)],
            0.0,
            0.0,
            0,
        )
        .err()
        .unwrap();
        assert!(error.contains("outside the grid domain"), "{}", error);
    }

    #[test]
    fn domain_ends_at_the_last_grid_node() {
        // Nx = 8 and dx = 1, so the observation domain is [0, 7] on both
        // periodic and aperiodic axes, and the gap up to the period is excluded.
        for aperiodic in [false, true] {
            let build = |x| {
                constrain(
                    stencil(aperiodic),
                    vec![constraint([x, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0)],
                    0.0,
                    0.0,
                    0,
                )
            };
            assert!(build(7.0).is_ok());
            assert!(build(7.01).is_err());
            assert!(build(-0.01).is_err());
        }
    }

    fn embedded_correction(cs: &ConstrainedStencil, weights: &[f64]) -> [Array3<Complex32>; 3] {
        let correction = cs.correction(weights, Execution::Serial);
        std::array::from_fn(|c| cs.spectrum.embed(&correction.index_axis(Axis(3), c)))
    }

    #[test]
    fn constrained_serial_and_parallel_build_and_generation_agree() {
        for threshold in [0.0, 0.2] {
            for use_fft in [false, true] {
                let build = |execution| {
                    ConstrainedStencil::build(
                        stencil(false),
                        mixed_constraints(),
                        options(threshold, 0.0, 3),
                        Some(use_fft),
                        execution,
                    )
                    .unwrap()
                    .0
                };
                let serial = build(Execution::Serial);
                let parallel = build(Execution::Parallel);
                if threshold > 0.0 {
                    assert!(serial.sparsity > 0.0);
                }
                let (serial_fields, serial_diag) =
                    serial.generate_turbulence_with_diagnostics(0.5, 3, Execution::Serial);
                let (parallel_fields, parallel_diag) =
                    parallel.generate_turbulence_with_diagnostics(0.5, 3, Execution::Parallel);
                for (a, b) in [
                    (&serial_fields.0, &parallel_fields.0),
                    (&serial_fields.1, &parallel_fields.1),
                    (&serial_fields.2, &parallel_fields.2),
                ] {
                    for (&x, &y) in a.iter().zip(b) {
                        assert!((x - y).abs() < 1e-4, "{} vs {}", x, y);
                    }
                }
                let serial_errors = serial_diag.constraints.unwrap().errors;
                let parallel_errors = parallel_diag.constraints.unwrap().errors;
                for (a, b) in serial_errors.iter().zip(&parallel_errors) {
                    assert!((a - b).abs() < 1e-4, "{} vs {}", a, b);
                }
            }
        }
    }

    #[test]
    fn matrix_entries_match_applied_correction() {
        // A_ij is the observation at constraint i of the correction of
        // constraint j: exact between grid nodes, interpolated otherwise.
        for (aperiodic, target) in [(false, 0.0), (true, 0.5)] {
            let cs = ConstrainedStencil::build(
                stencil(aperiodic),
                mixed_constraints(),
                options(0.0, target, 0),
                None,
                Execution::Serial,
            )
            .unwrap()
            .0;
            let evaluator = PairEvaluator::new(&cs.spectrum, &cs.observations);
            let n = cs.observations.len();
            for j in 0..n {
                let mut unit = vec![0.0; n];
                unit[j] = 1.0;
                let spectra = embedded_correction(&cs, &unit);
                for i in 0..=j {
                    let o = &cs.observations[i];
                    let exact = fourier_observation_grid(
                        [&spectra[0], &spectra[1], &spectra[2]],
                        o.grid_position,
                        o.direction,
                    );
                    let entry = evaluator.entry(i, j);
                    let on_grid = o.aligned.is_some() && cs.observations[j].aligned.is_some();
                    let tolerance = if on_grid { 1e-4 } else { 0.1 };
                    assert!(
                        (entry - exact).abs() < tolerance,
                        "A[{},{}] = {} vs {} (aperiodic {})",
                        i,
                        j,
                        entry,
                        exact,
                        aperiodic
                    );
                }
            }
        }
    }

    #[test]
    fn observe_matches_fourier_observation() {
        let weights = [0.7, -1.2, 0.4, 0.9, -0.3, 0.5];
        for use_fft in [false, true] {
            let cs = ConstrainedStencil::build(
                stencil(true),
                mixed_constraints(),
                options(0.0, 0.4, 0),
                Some(use_fft),
                Execution::Serial,
            )
            .unwrap()
            .0;
            assert_eq!(cs.fft.is_empty(), !use_fft);
            let observed = cs.observe(
                &cs.correction(&weights, Execution::Serial),
                Execution::from(use_fft),
            );
            let spectra = embedded_correction(&cs, &weights);
            for (o, value) in cs.observations.iter().zip(observed) {
                let exact = fourier_observation_grid(
                    [&spectra[0], &spectra[1], &spectra[2]],
                    o.grid_position,
                    o.direction,
                );
                assert!((value - exact).abs() < 1e-4, "{} vs {}", value, exact);
            }
        }
    }

    #[test]
    fn refinement_recovers_exact_constraints_off_grid() {
        for (aperiodic, target) in [(false, 0.0), (true, 0.0), (true, 0.5)] {
            let worst = |iterations| {
                let cs = constrain(
                    stencil(aperiodic),
                    mixed_constraints(),
                    0.0,
                    target,
                    iterations,
                )
                .unwrap();
                [(0.2, 1), (1.0, 7)]
                    .iter()
                    .fold(0.0, |m: f64, &(ae, seed)| {
                        let errors = observation_errors(&cs, ae, seed);
                        // The reported errors agree with the independent evaluation.
                        let (_, diag) =
                            cs.generate_turbulence_with_diagnostics(ae, seed, Execution::Serial);
                        let reported = diag.constraints.unwrap().errors;
                        for (a, b) in errors.iter().zip(&reported) {
                            assert!((a + b).abs() < 1e-4, "{} vs {}", a, b);
                        }
                        errors.into_iter().fold(m, |m, e| m.max(e.abs()))
                    })
            };
            let (plain, refined) = (worst(0), worst(12));
            assert!(
                refined < 1e-4,
                "aperiodic {}, target {}: {}",
                aperiodic,
                target,
                refined
            );
            assert!(plain > 10.0 * refined, "{} vs {}", plain, refined);
        }
    }

    #[test]
    fn fft_and_direct_superposition_agree() {
        let constraints = vec![
            constraint([1.0, 2.0, 1.0], [1.0, 0.0, 0.0], 1.0),
            constraint([3.0, 2.0, 2.0], [0.2, 0.9, -0.3], -0.5),
            constraint([6.0, 4.0, 4.0], [0.0, 0.3, 1.0], 0.5),
        ];
        let build = |use_fft| {
            ConstrainedStencil::build(
                stencil(true),
                constraints.clone(),
                options(0.0, 0.3, 0),
                Some(use_fft),
                Execution::Serial,
            )
            .unwrap()
            .0
        };
        let (direct, fft) = (build(false), build(true));
        assert_eq!((direct.fft.len(), fft.fft.len()), (0, 3));
        let weights = [0.7, -1.2, 0.4];
        let (a, b) = (
            direct.correction(&weights, Execution::Serial),
            fft.correction(&weights, Execution::Parallel),
        );
        let scale = a.iter().map(|v| v.norm()).fold(0.0, f32::max);
        let worst = (&a - &b).iter().map(|v| v.norm()).fold(0.0, f32::max);
        assert!(worst < 1e-5 * scale, "{} vs {}", worst, scale);

        let (u_direct, ..) = direct.generate_turbulence(0.5, 3, Execution::Serial);
        let (u_fft, ..) = fft.generate_turbulence(0.5, 3, Execution::Parallel);
        assert!(u_direct
            .iter()
            .zip(&u_fft)
            .all(|(a, b)| (a - b).abs() < 1e-4));
    }

    #[test]
    fn orthogonal_los_triplet_matches_vector_constraint() {
        let position = [2.0, 2.0, 2.0];
        let target = [0.8_f32, -0.5, 0.3];
        let axes = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let components = axes
            .iter()
            .zip(target)
            .map(|(&n, d)| constraint(position, n, d))
            .collect::<Vec<_>>();

        // Rotated orthonormal triplet observing the same velocity vector.
        let (c, s) = (0.6_f32, 0.8_f32);
        let rotated = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
        let los = rotated
            .iter()
            .map(|&n| {
                constraint(
                    position,
                    n,
                    n[0] * target[0] + n[1] * target[1] + n[2] * target[2],
                )
            })
            .collect::<Vec<_>>();

        let field = |constraints| {
            constrain(stencil(false), constraints, 0.0, 0.0, 0)
                .unwrap()
                .generate_turbulence(0.5, 11, Execution::Serial)
        };
        let (a, b) = (field(components), field(los));
        assert!(a.0.iter().zip(&b.0).all(|(x, y)| (x - y).abs() < 1e-3));
        assert!(a.1.iter().zip(&b.1).all(|(x, y)| (x - y).abs() < 1e-3));
        assert!(a.2.iter().zip(&b.2).all(|(x, y)| (x - y).abs() < 1e-3));
        assert!((a.0[[2, 2, 2]] - target[0]).abs() < 1e-4);
    }

    #[test]
    fn scaled_directions_give_the_same_field() {
        let unit = constraint([2.0, 2.0, 2.0], [1.0, 0.0, 0.0], 1.0);
        let scaled = Constraint {
            direction: [3.0, 0.0, 0.0],
            value: 3.0,
            ..unit.clone()
        };
        let field = |c| {
            constrain(stencil(false), vec![c], 0.0, 0.0, 0)
                .unwrap()
                .generate_turbulence(0.5, 5, Execution::Serial)
                .0
        };
        let (a, b) = (field(unit), field(scaled));
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5));
    }

    #[test]
    fn duplicate_constraints_are_reported_as_singular() {
        let c = constraint([2.0, 2.0, 2.0], [1.0, 0.0, 0.0], 1.0);
        let error = constrain(stencil(false), vec![c.clone(), c], 0.0, 0.0, 0)
            .err()
            .unwrap();
        assert!(error.contains("singular"), "{}", error);
    }

    #[test]
    fn zero_compression_retains_the_full_spectrum() {
        let cs = constrain(stencil(true), mixed_constraints(), 0.0, 0.0, 0).unwrap();
        assert_eq!(cs.spectrum.dim(), (15, 11, 7));
        assert_eq!(cs.spectral_compression, 0.0);
    }

    #[test]
    fn reported_compression_matches_the_stored_support() {
        let full = 31 * 23 * 13;
        for target in [0.0, 0.5, 0.8] {
            let cs = constrain(smooth_stencil(true), mixed_constraints(), 0.0, target, 0).unwrap();
            let (nx, ny, nz) = cs.spectrum.dim();
            let stored = 1.0 - (nx * ny * nz) as f64 / full as f64;
            assert!(
                (cs.spectral_compression - stored).abs() < 1e-12,
                "target {}: reported {}, stored {}",
                target,
                cs.spectral_compression,
                stored
            );
            // Discrete support sizes make the achieved ratio only approximate.
            // The support sizes are discrete, so the target is a lower bound
            // that is overshot by at most a few slices.
            assert!(cs.spectral_compression >= target);
            assert!(
                cs.spectral_compression < target + 0.1,
                "{}",
                cs.spectral_compression
            );
        }
    }

    #[test]
    fn compressed_system_still_meets_grid_constraints() {
        // The matrix and the correction share the retained support, so the
        // constraints hold exactly at any compression level.
        let constraints: Vec<Constraint> = (0..8)
            .map(|i| constraint([2.0 * i as f32, 2.0, 3.0], [1.0, 0.0, 0.0], 0.3 * i as f32))
            .collect();
        let cs = constrain(smooth_stencil(false), constraints, 0.0, 0.6, 0).unwrap();
        assert!(
            cs.spectral_compression >= 0.6,
            "{}",
            cs.spectral_compression
        );
        let (u, ..) = cs.generate_turbulence(0.5, 2, Execution::Serial);
        for i in 0..8 {
            assert!((u[[2 * i, 2, 3]] - 0.3 * i as f32).abs() < 1e-4);
        }
    }

    #[test]
    fn thresholded_system_is_sparse_and_inexact() {
        let constraints: Vec<Constraint> = (0..8)
            .map(|i| constraint([i as f32, 2.0, 3.0], [1.0, 0.0, 0.0], 0.3 * i as f32))
            .collect();
        let fit_error = |threshold| {
            let cs = constrain(stencil(false), constraints.clone(), threshold, 0.0, 0).unwrap();
            let (u, ..) = cs.generate_turbulence(0.5, 2, Execution::Serial);
            let error = (0..8)
                .map(|i| (u[[i, 2, 3]] - 0.3 * i as f32).abs())
                .fold(0.0, f32::max);
            (cs.sparsity, error)
        };
        let (exact_sparsity, exact_error) = fit_error(0.0);
        let (sparsity, error) = fit_error(0.2);
        assert_eq!(exact_sparsity, 0.0);
        assert!(exact_error < 1e-4);
        assert!(sparsity > 0.0);
        assert!(error.is_finite() && error < 1.0, "{}", error);
    }
}
