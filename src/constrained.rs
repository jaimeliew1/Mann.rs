use crate::spectral_impulse::{
    spectral_superposition_linear, CompressedSpectralImpulseResponse, CompressionIndices,
    GridObservationNode, ObservationFootprint, SpectralImpulseResponse,
};
use crate::unconstrained::{Stencil, StencilParams};
use crate::utilities::irfft3d;

use ninterp::prelude::*;

use faer::prelude::*;
use faer::sparse::linalg::solvers::Lu;
use faer::sparse::*;

use numpy::Complex32;

use ndarray::prelude::*;
use std::iter::FromIterator;

#[derive(Debug)]
pub struct Constraint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub u: f32,
}

#[derive(Clone, Debug)]
pub struct WindConstraint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub coefficients: [f32; 3],
    pub value: f32,
}

impl WindConstraint {
    /// Builds the constraint `direction . u(position) = value`, rescaling so
    /// that `coefficients` is a unit vector (`value` is scaled with it, which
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
        Ok(WindConstraint {
            x: position[0],
            y: position[1],
            z: position[2],
            coefficients: direction.map(|c| c / norm),
            value: value / norm,
        })
    }
}

pub struct ConstrainedStencil {
    pub stencil: Stencil,
    pub constraints: Vec<WindConstraint>,
    observation_footprints: Vec<ObservationFootprint>,
    A_factorized: Lu<usize, f32>,
    impulses: Vec<CompressedSpectralImpulseResponse>,
    pub sparsity: f64,
    pub spectral_compression: f64,
}

fn interpolation_weights(
    axis: &Array1<f32>,
    coordinate: f32,
    axis_name: &str,
) -> Result<Vec<(usize, f32)>, String> {
    if !coordinate.is_finite() || axis.is_empty() {
        return Err(format!(
            "constraint {axis_name} coordinate must be finite and the grid non-empty"
        ));
    }

    let min = axis[0];
    let max = axis[axis.len() - 1];
    if coordinate < min || coordinate > max {
        return Err(format!(
            "constraint {axis_name} coordinate {coordinate} is outside the interpolation domain [{min}, {max}]"
        ));
    }
    if coordinate == max {
        return Ok(vec![(axis.len() - 1, 1.0)]);
    }

    let upper = axis
        .iter()
        .position(|&grid_coordinate| grid_coordinate >= coordinate)
        .ok_or_else(|| format!("could not locate constraint {axis_name} coordinate"))?;
    if axis[upper] == coordinate {
        return Ok(vec![(upper, 1.0)]);
    }

    let lower = upper - 1;
    let fraction = (coordinate - axis[lower]) / (axis[upper] - axis[lower]);
    Ok(vec![(lower, 1.0 - fraction), (upper, fraction)])
}

fn observation_footprints(
    params: &StencilParams,
    constraints: &[WindConstraint],
) -> Result<Vec<ObservationFootprint>, String> {
    let (x_axis, y_axis, z_axis) = params.get_axes();
    constraints
        .iter()
        .enumerate()
        .map(|(index, constraint)| {
            if !constraint.value.is_finite()
                || !constraint
                    .coefficients
                    .iter()
                    .all(|value| value.is_finite())
                || constraint.coefficients.iter().all(|&value| value == 0.0)
            {
                return Err(format!(
                    "constraint {index} must have finite values and a nonzero coefficient"
                ));
            }

            let x_weights = interpolation_weights(&x_axis, constraint.x, "x")
                .map_err(|error| format!("constraint {index}: {error}"))?;
            let y_weights = interpolation_weights(&y_axis, constraint.y, "y")
                .map_err(|error| format!("constraint {index}: {error}"))?;
            let z_weights = interpolation_weights(&z_axis, constraint.z, "z")
                .map_err(|error| format!("constraint {index}: {error}"))?;

            let mut footprint = Vec::with_capacity(8);
            for &(ix, wx) in &x_weights {
                for &(iy, wy) in &y_weights {
                    for &(iz, wz) in &z_weights {
                        let weight = wx * wy * wz;
                        if weight != 0.0 {
                            footprint.push(GridObservationNode {
                                indices: [ix, iy, iz],
                                position: [x_axis[ix], y_axis[iy], z_axis[iz]],
                                weight,
                            });
                        }
                    }
                }
            }
            Ok(footprint)
        })
        .collect()
}

fn constraint_correlation_matrix<F>(
    constraints: &[WindConstraint],
    footprints: &[ObservationFootprint],
    corr_thres: f32,
    mut covariance_grid: F,
) -> Array2<f32>
where
    F: FnMut(usize, usize) -> Array3<f32>,
{
    let mut matrix = Array2::<f32>::zeros((constraints.len(), constraints.len()));

    for component_a in 0..3 {
        for component_b in 0..3 {
            let correlation = covariance_grid(component_a, component_b);
            let (grid_nx, grid_ny, grid_nz) = correlation.dim();

            for (i, first) in constraints.iter().enumerate() {
                for (j, second) in constraints.iter().enumerate() {
                    let mut covariance = 0.0;
                    for first_node in &footprints[i] {
                        for second_node in &footprints[j] {
                            let lag = [
                                (first_node.indices[0] as isize - second_node.indices[0] as isize)
                                    .rem_euclid(grid_nx as isize)
                                    as usize,
                                (first_node.indices[1] as isize - second_node.indices[1] as isize)
                                    .rem_euclid(grid_ny as isize)
                                    as usize,
                                (first_node.indices[2] as isize - second_node.indices[2] as isize)
                                    .rem_euclid(grid_nz as isize)
                                    as usize,
                            ];
                            covariance += first_node.weight * second_node.weight * correlation[lag];
                        }
                    }
                    matrix[[i, j]] += first.coefficients[component_a]
                        * second.coefficients[component_b]
                        * covariance;
                }
            }
        }
    }

    matrix.mapv_inplace(|value| if value.abs() > corr_thres { value } else { 0.0 });
    matrix
}

impl ConstrainedStencil {
    pub fn new(
        stencil: Stencil,
        constraints: Vec<Constraint>,
        corr_thres: f32,
        spectral_compression_target: f64,
    ) -> Self {
        let observations = constraints
            .into_iter()
            .map(|constraint| WindConstraint {
                x: constraint.x,
                y: constraint.y,
                z: constraint.z,
                coefficients: [1.0, 0.0, 0.0],
                value: constraint.u,
            })
            .collect();
        Self::try_new_with_observations(
            stencil,
            observations,
            corr_thres,
            spectral_compression_target,
        )
        .expect("invalid constrained stencil")
    }

    pub fn try_new_with_observations(
        stencil: Stencil,
        constraints: Vec<WindConstraint>,
        corr_thres: f32,
        spectral_compression_target: f64,
    ) -> Result<Self, String> {
        if constraints.is_empty() {
            return Err("at least one wind constraint is required".to_string());
        }
        let p: &StencilParams = &stencil.p;
        let observation_footprints = observation_footprints(p, &constraints)?;
        let mut reference_covariance = stencil
            .spectral_covariance_grid(0, 0)
            .mapv(|value| Complex32::new(value, 0.0));
        let covariance_scale = irfft3d(&mut reference_covariance)[[0, 0, 0]];

        let correlation = constraint_correlation_matrix(
            &constraints,
            &observation_footprints,
            corr_thres,
            |a, b| {
                let mut covariance_f = stencil
                    .spectral_covariance_grid(a, b)
                    .mapv(|value| Complex32::new(value / covariance_scale, 0.0));
                irfft3d(&mut covariance_f)
            },
        );

        let triplets: Vec<Triplet<usize, usize, f32>> = correlation
            .indexed_iter()
            .filter(|(_, &value)| value != 0.0)
            .map(|((i, j), value)| Triplet::new(i, j, *value))
            .collect();
        let sparsity = 1.0 - (triplets.len() as f64) / (constraints.len() as f64).powi(2);
        let matrix = SparseColMat::<usize, f32>::try_new_from_triplets(
            constraints.len(),
            constraints.len(),
            &triplets,
        )
        .unwrap();
        let factorized = matrix
            .sp_lu()
            .map_err(|_| "constraint covariance matrix is singular".to_string())?;

        let (kx, ky, kz) = p.aperiodic_linear_wave_numbers();
        let reference_impulse = SpectralImpulseResponse::new(
            stencil
                .spectral_covariance_grid(0, 0)
                .mapv(|value| value / covariance_scale),
            kx.clone(),
            ky.clone(),
            kz.clone(),
        );
        let impulse_threshold =
            reference_impulse.get_thres_from_compression_ratio(spectral_compression_target);
        let mut compression_indices = reference_impulse.get_compression_indices(impulse_threshold);
        drop(reference_impulse);

        let mut covariance_spectra = Vec::with_capacity(9);
        for component_a in 0..3 {
            for component_b in 0..3 {
                covariance_spectra.push(
                    stencil
                        .spectral_covariance_grid(component_a, component_b)
                        .mapv(|value| value / covariance_scale),
                );
            }
        }

        for spectrum in covariance_spectra.iter().skip(1) {
            let impulse =
                SpectralImpulseResponse::new(spectrum.clone(), kx.clone(), ky.clone(), kz.clone());
            if impulse.impulse.iter().any(|value| value.norm() > 0.0) {
                compression_indices = CompressionIndices::combine_all(vec![
                    compression_indices,
                    impulse.get_compression_indices(impulse_threshold),
                ])
                .unwrap();
            }
        }

        let spectral_compression = compression_indices.total_compression_ratio();
        let impulses = covariance_spectra
            .into_iter()
            .map(|spectrum| {
                SpectralImpulseResponse::new(spectrum, kx.clone(), ky.clone(), kz.clone())
                    .compress(compression_indices.clone())
            })
            .collect();

        Ok(ConstrainedStencil {
            stencil,
            constraints,
            observation_footprints,
            A_factorized: factorized,
            impulses,
            sparsity,
            spectral_compression,
        })
    }

    pub fn turbulate(
        &self,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> (Array3<f32>, Array3<f32>, Array3<f32>) {
        let (u, v, w) = self.stencil.turbulate(ae, seed, parallel);
        let fields = [u, v, w];
        let (x, y, z) = self.stencil.p.get_axes();
        let mut observed = vec![0.0; self.constraints.len()];

        for (component, field) in fields.iter().enumerate() {
            let interpolator = Interp3DOwned::new(
                x.clone(),
                y.clone(),
                z.clone(),
                field.clone(),
                strategy::Linear,
                Extrapolate::Error,
            )
            .unwrap();
            for (i, constraint) in self.constraints.iter().enumerate() {
                observed[i] += constraint.coefficients[component]
                    * interpolator
                        .interpolate(&[constraint.x, constraint.y, constraint.z])
                        .unwrap();
            }
        }

        let residual = faer::col::Col::from_iter(
            observed
                .iter()
                .zip(&self.constraints)
                .map(|(&value, constraint)| constraint.value - value),
        );
        let weights: Vec<f32> = self
            .A_factorized
            .solve(&residual)
            .iter()
            .map(|&value| value)
            .collect();

        let output_slice = s![
            ..self.stencil.p.Nx,
            ..self.stencil.p.Ny,
            ..self.stencil.p.Nz
        ];
        let mut corrected = Vec::with_capacity(3);
        for component in 0..3 {
            let impulse = spectral_superposition_linear(
                &self.constraints,
                &self.observation_footprints,
                &self.impulses,
                component,
                &weights,
                parallel,
            );
            let mut expanded = impulse.zero_pad_and_unroll_impulse();
            let correction = irfft3d(&mut expanded).slice(output_slice).to_owned();
            corrected.push(fields[component].clone() + correction);
        }

        (
            corrected.remove(0),
            corrected.remove(0),
            corrected.remove(0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_params() -> StencilParams {
        StencilParams {
            L: 1.0,
            gamma: 1.0,
            Lx: 4.0,
            Ly: 4.0,
            Lz: 4.0,
            Nx: 4,
            Ny: 4,
            Nz: 4,
            aperiodic_x: false,
            aperiodic_y: false,
            aperiodic_z: false,
        }
    }

    fn x_constraints() -> Vec<WindConstraint> {
        vec![
            WindConstraint {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                coefficients: [1.0, 0.0, 0.0],
                value: 0.0,
            },
            WindConstraint {
                x: 2.0,
                y: 0.0,
                z: 0.0,
                coefficients: [1.0, 0.0, 0.0],
                value: 0.0,
            },
        ]
    }

    #[test]
    fn correlation_matrix_uses_signed_periodic_lags() {
        let correlation = Array3::from_shape_fn((4, 4, 4), |(i, _, _)| match i {
            1 => -0.75,
            3 => 0.25,
            _ => 0.0,
        });
        let constraints = x_constraints();
        let footprints = observation_footprints(&test_params(), &constraints).unwrap();
        let matrix = constraint_correlation_matrix(&constraints, &footprints, 0.0, |_, _| {
            correlation.clone()
        });

        assert!((matrix[[0, 1]] - 0.25).abs() < 1e-6);
        assert!((matrix[[1, 0]] + 0.75).abs() < 1e-6);
    }

    #[test]
    fn correlation_matrix_thresholds_by_absolute_value() {
        let correlation = Array3::from_shape_fn((4, 4, 4), |(i, _, _)| match i {
            0 => -0.5,
            1 => -0.5,
            3 => -0.05,
            _ => 0.0,
        });
        let constraints = x_constraints();
        let footprints = observation_footprints(&test_params(), &constraints).unwrap();
        let matrix = constraint_correlation_matrix(&constraints, &footprints, 0.1, |_, _| {
            correlation.clone()
        });

        assert!((matrix[[0, 0]] + 0.5).abs() < 1e-6);
        assert_eq!(matrix[[0, 1]], 0.0);
    }

    #[test]
    fn correlation_matrix_combines_all_velocity_components() {
        let constraints = [WindConstraint {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            coefficients: [1.0, 1.0, 0.0],
            value: 0.0,
        }];
        let footprints = observation_footprints(&test_params(), &constraints).unwrap();
        let matrix = constraint_correlation_matrix(&constraints, &footprints, 0.0, |a, b| {
            Array3::from_elem(
                (4, 4, 4),
                match (a, b) {
                    (0, 0) => 1.0,
                    (1, 1) => 4.0,
                    (0, 1) => 0.5,
                    _ => 0.0,
                },
            )
        });

        assert!((matrix[[0, 0]] - 5.5).abs() < 1e-6);
    }

    #[test]
    fn correlation_matrix_supports_aperiodic_grid_shapes() {
        let mut params = test_params();
        params.aperiodic_x = true;
        params.aperiodic_y = true;
        params.aperiodic_z = true;
        let constraints = x_constraints();
        let footprints = observation_footprints(&params, &constraints).unwrap();
        let matrix = constraint_correlation_matrix(&constraints, &footprints, 0.0, |_, _| {
            Array3::zeros((7, 7, 4))
        });
        assert_eq!(matrix.dim(), (2, 2));
    }

    #[test]
    fn shifted_covariance_response_matches_zero_lag_at_grid_node() {
        let params = test_params();
        let stencil = Stencil::from_params(
            params.L,
            params.gamma,
            params.Lx,
            params.Ly,
            params.Lz,
            params.Nx,
            params.Ny,
            params.Nz,
            params.aperiodic_x,
            params.aperiodic_y,
            params.aperiodic_z,
            0.0,
            false,
        );
        let mut reference = stencil
            .spectral_covariance_grid(0, 0)
            .mapv(|value| Complex32::new(value, 0.0));
        let scale = irfft3d(&mut reference)[[0, 0, 0]];
        let (kx, ky, kz) = params.aperiodic_linear_wave_numbers();
        let base = SpectralImpulseResponse::new(
            stencil
                .spectral_covariance_grid(0, 0)
                .mapv(|value| value / scale),
            kx.clone(),
            ky.clone(),
            kz.clone(),
        );
        let indices = base.get_compression_indices(0.0);
        let mut impulses = Vec::with_capacity(3);
        for component in 0..3 {
            impulses.push(
                SpectralImpulseResponse::new(
                    stencil
                        .spectral_covariance_grid(0, component)
                        .mapv(|value| value / scale),
                    kx.clone(),
                    ky.clone(),
                    kz.clone(),
                )
                .compress(indices.clone()),
            );
        }
        let constraint = WindConstraint {
            x: params.Lx / params.Nx as f32,
            y: 0.0,
            z: 0.0,
            coefficients: [1.0, 0.0, 0.0],
            value: 0.0,
        };
        let footprints = observation_footprints(&params, &[constraint.clone()]).unwrap();
        let shifted =
            spectral_superposition_linear(&[constraint], &footprints, &impulses, 0, &[1.0], false);
        let mut shifted_spectrum = shifted.zero_pad_and_unroll_impulse();
        let shifted_covariance = irfft3d(&mut shifted_spectrum);

        assert!((shifted_covariance[[1, 0, 0]] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn off_grid_constraints_use_trilinear_observation_weights() {
        let params = test_params();
        let constraints = [WindConstraint {
            x: 0.5,
            y: 1.25,
            z: 2.5,
            coefficients: [1.0, 0.0, 0.0],
            value: 0.0,
        }];
        let footprints = observation_footprints(&params, &constraints).unwrap();
        let covariance = Array3::from_shape_fn((4, 4, 4), |(i, _, _)| match i {
            0 => 1.0,
            1 | 3 => 0.5,
            _ => 0.0,
        });
        let matrix = constraint_correlation_matrix(&constraints, &footprints, 0.0, |_, _| {
            covariance.clone()
        });

        assert!((matrix[[0, 0]] - 0.75).abs() < 1e-6);
        assert_eq!(footprints[0].len(), 8);
    }

    #[test]
    fn off_grid_constrained_turbulence_matches_interpolated_observation() {
        let params = test_params();
        let stencil = Stencil::from_params(
            params.L,
            params.gamma,
            params.Lx,
            params.Ly,
            params.Lz,
            params.Nx,
            params.Ny,
            params.Nz,
            params.aperiodic_x,
            params.aperiodic_y,
            params.aperiodic_z,
            0.0,
            false,
        );
        let constraint = WindConstraint {
            x: 1.25,
            y: 0.5,
            z: 2.5,
            coefficients: [1.0, 0.0, 0.0],
            value: 0.7,
        };
        let constrained = ConstrainedStencil::try_new_with_observations(
            stencil,
            vec![constraint.clone()],
            0.0,
            0.0,
        )
        .unwrap();
        let (u, _, _) = constrained.turbulate(0.2, 1234, false);
        let (x, y, z) = params.get_axes();
        let interpolator =
            Interp3DOwned::new(x, y, z, u, strategy::Linear, Extrapolate::Error).unwrap();
        let observed = interpolator
            .interpolate(&[constraint.x, constraint.y, constraint.z])
            .unwrap();

        assert!((observed - constraint.value).abs() < 1e-4);
    }

    #[test]
    fn wind_constraint_normalizes_direction_and_rejects_zero() {
        let c = WindConstraint::new([0.0; 3], [0.0, 3.0, 4.0], 10.0).unwrap();
        assert!((c.coefficients[1] - 0.6).abs() < 1e-6 && (c.coefficients[2] - 0.8).abs() < 1e-6);
        assert!((c.value - 2.0).abs() < 1e-6);
        assert!(WindConstraint::new([0.0; 3], [0.0; 3], 1.0).is_err());
        assert!(WindConstraint::new([f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0).is_err());
    }

    #[test]
    fn constraints_outside_interpolation_domain_are_rejected() {
        let mut constraint = x_constraints()[0].clone();
        constraint.x = 4.0;
        let error = observation_footprints(&test_params(), &[constraint]).unwrap_err();
        assert!(error.contains("outside the interpolation domain"));
    }
}
