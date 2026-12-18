//! Diagnostics returned by stencil construction and turbulence generation.

/// Solver used for the constraint linear system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintSolver {
    DenseCholesky,
    SparseLu,
}

impl ConstraintSolver {
    pub fn as_str(&self) -> &'static str {
        match self {
            ConstraintSolver::DenseCholesky => "dense_cholesky",
            ConstraintSolver::SparseLu => "sparse_lu",
        }
    }
}

/// Timings (in seconds) for the phases of building a stencil.
#[derive(Debug, Clone)]
pub struct BuildTimings {
    pub total_s: f64,
    pub spectral_stencil_s: f64,
    pub retained_spectrum_s: Option<f64>,
    pub phases_s: Option<f64>,
    pub lag_tables_s: Option<f64>,
    pub matrix_assembly_s: Option<f64>,
    pub factorization_s: Option<f64>,
}

/// Constraint-specific diagnostics collected while building a constrained stencil.
#[derive(Debug, Clone)]
pub struct ConstraintBuildDiagnostics {
    /// Number of scalar observations (after expanding multi-component velocity constraints).
    pub n_observations: usize,
    /// Observations aligned with (or snapped to) a grid node.
    pub n_on_grid: usize,
    /// Observations located between grid nodes.
    pub n_off_grid: usize,
    /// On-grid observations whose coordinates were non-zero distance from the node and snapped within tolerance.
    pub n_snapped: usize,
    /// Maximum Euclidean snap distance (in grid spacings) among snapped on-grid observations.
    pub max_snap_distance_grid: f64,
    /// Observations summed directly in spectral space.
    pub n_direct: usize,
    /// Observations transformed together via FFT.
    pub n_fft: usize,
    /// Whether the FFT path was selected for grid-aligned observations.
    pub use_fft: bool,
    /// Retained spectral support shape `(nx, ny, nz)`.
    pub retained_spectrum_shape: [usize; 3],
    pub spectral_compression_target: f64,
    pub spectral_compression: f64,
    pub solver: ConstraintSolver,
    pub correlation_threshold: f32,
    pub sparsity: f64,
    pub refinement_iterations: usize,
}

/// Diagnostics produced when building a [`crate::Stencil`] or
/// [`crate::ConstrainedStencil`].
#[derive(Debug, Clone)]
pub struct BuildDiagnostics {
    pub length_scale: f32,
    pub gamma: f32,
    pub sinc_threshold: f32,
    pub grid_shape: [usize; 3],
    pub extended_shape: [usize; 3],
    pub box_lengths: [f32; 3],
    pub spacing: [f32; 3],
    pub aperiodic_axes: [bool; 3],
    pub parallel: bool,
    pub constrained: bool,
    pub total_spectral_modes: usize,
    pub sinc_corrected_modes: usize,
    pub timings: BuildTimings,
    pub constraints: Option<ConstraintBuildDiagnostics>,
}

/// Timings (in seconds) for the phases of generating one turbulence realization.
#[derive(Debug, Clone)]
pub struct TurbulenceTimings {
    pub total_s: f64,
    pub spectral_generation_s: f64,
    pub residual_s: Option<f64>,
    pub solve_s: Option<f64>,
    pub inverse_fft_s: f64,
}

/// Constraint-specific diagnostics collected while generating a constrained
/// turbulence realization.
#[derive(Debug, Clone)]
pub struct ConstraintTurbulenceDiagnostics {
    /// Refinement passes actually executed (0 for all-on-grid constraints).
    pub refinement_iterations_used: usize,
    /// True if refinement stopped early because the error norm grew.
    pub stopped_early: bool,
    /// Maximum absolute constraint residual of the unconstrained field.
    pub initial_max_abs_error: f64,
    /// Maximum absolute remaining error after the final correction.
    pub max_abs_error: f64,
    /// Root-mean-square remaining error across all scalar observations.
    pub rmse: f64,
    /// Maximum absolute remaining error recorded at each evaluated refinement pass.
    pub error_history: Vec<f64>,
    /// Remaining error `value - observed` for every scalar observation.
    pub errors: Vec<f64>,
}

/// Diagnostics produced when generating one turbulence realization.
#[derive(Debug, Clone)]
pub struct TurbulenceDiagnostics {
    pub ae: f32,
    pub seed: u64,
    pub parallel: bool,
    pub constrained: bool,
    pub timings: TurbulenceTimings,
    pub constraints: Option<ConstraintTurbulenceDiagnostics>,
}
