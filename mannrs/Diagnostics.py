from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, field_serializer


class BuildTimings(BaseModel):
    """Per-step timings (in seconds) for building a stencil."""

    total_s: float
    spectral_stencil_s: float
    retained_spectrum_s: Optional[float] = None
    phases_s: Optional[float] = None
    lag_tables_s: Optional[float] = None
    matrix_assembly_s: Optional[float] = None
    factorization_s: Optional[float] = None


class ConstraintBuildDiagnostics(BaseModel):
    """Constraint-system diagnostics collected while building a constrained stencil."""

    n_observations: int
    n_on_grid: int
    n_off_grid: int
    n_snapped: int
    max_snap_distance_grid: float
    n_direct: int
    n_fft: int
    use_fft: bool
    retained_spectrum_shape: tuple[int, int, int]
    spectral_compression_target: float
    spectral_compression: float
    solver: Literal["dense_cholesky", "sparse_lu"]
    corr_thres: float
    sparsity: float
    refinement_iterations: int


class BuildDiagnostics(BaseModel):
    """Diagnostics returned by `Stencil.build_with_diagnostics`."""

    L: float
    gamma: float
    sinc_thres: float
    grid_shape: tuple[int, int, int]
    extended_shape: tuple[int, int, int]
    box_lengths: tuple[float, float, float]
    spacing: tuple[float, float, float]
    aperiodic_axes: tuple[bool, bool, bool]
    parallel: bool
    constrained: bool
    total_spectral_modes: int
    sinc_corrected_modes: int
    timings: BuildTimings
    constraints: Optional[ConstraintBuildDiagnostics] = None


class TurbulenceTimings(BaseModel):
    """Per-step timings (in seconds) for generating a turbulence realization."""

    total_s: float
    spectral_generation_s: float
    residual_s: Optional[float] = None
    solve_s: Optional[float] = None
    inverse_fft_s: float


class ConstraintTurbulenceDiagnostics(BaseModel):
    """Constraint fit and refinement diagnostics for a generated turbulence realization."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    refinement_iterations_used: int
    stopped_early: bool
    initial_max_abs_error: float
    max_abs_error: float
    rmse: float
    error_history: list[float]
    errors: np.ndarray

    @field_serializer("errors", when_used="json")
    def _serialize_errors(self, value: np.ndarray) -> list[float]:
        return value.tolist()


class TurbulenceDiagnostics(BaseModel):
    """Diagnostics returned by `StencilInstance.turbulence_with_diagnostics`."""

    ae: float
    seed: int
    parallel: bool
    constrained: bool
    timings: TurbulenceTimings
    constraints: Optional[ConstraintTurbulenceDiagnostics] = None
