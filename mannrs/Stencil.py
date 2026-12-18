from __future__ import annotations

from pathlib import Path
from time import perf_counter
from math import cos, hypot, isclose, radians, sin
from typing import Annotated, Literal, Optional, Union

import numpy as np
import toml
from pydantic import (
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

from .Diagnostics import BuildDiagnostics, TurbulenceDiagnostics
from .mannrs import RustConstrainedStencil, RustStencil
from .Windfield import Windfield


Finite = Annotated[float, Field(allow_inf_nan=False)]

Vector3 = tuple[Finite, Finite, Finite]


class Stencil(BaseModel, extra="allow"):
    """
    Main entry point for defining a turbulence stencil, constraints, and turbulence field generation specs.
    """

    stencil_spec: StencilSpec
    """Parameters for the turbulence stencil."""
    constraint_spec: Optional[ConstraintSpec] = None
    """Optional velocity constraints applied to the stencil."""
    turbulence_boxes: Optional[list[TurbulenceSpec]] = None
    """Optional list of TurbulenceSpec objects for wind field generation."""

    def __init__(self, **kwargs) -> None:
        try:
            super().__init__(stencil_spec=StencilSpec(**kwargs))
        except ValidationError:
            super().__init__(**kwargs)

    def constrain(
        self,
        constraints: list[Constraint],
        spectral_compression_target: float = 0.5,
        corr_thres: float = 0.0,
        refinement_iterations: int = 5,
    ) -> Stencil:
        """
        Apply constraints to the stencil.
        Returns a new `Stencil` that includes the constraints; call `build()` on it.

        Constraint values are velocity fluctuations (zero mean), at any position
        inside the box. With the default `corr_thres=0.0` the constraints are met
        exactly. Singular constraint sets (duplicates, linearly dependent or too many
        for the retained spectrum) raise a ValueError when the stencil is built.
        Check the fit of a generated box with `StencilInstance.turbulence_with_diagnostics`.
        """
        return Stencil(
            stencil_spec=self.stencil_spec,
            constraint_spec=ConstraintSpec(
                constraints=constraints,
                spectral_compression_target=spectral_compression_target,
                corr_thres=corr_thres,
                refinement_iterations=refinement_iterations,
            ),
        )

    @classmethod
    def from_toml(cls, filepath: Union[str, Path]) -> Stencil:
        """
        Load stencil parameters (and optional constraints) from a TOML file.
        """
        with open(filepath, "r") as f:
            data = toml.load(f)
        sim = Stencil(**data)
        return sim

    @property
    def constrained(self) -> bool:
        return (
            self.constraint_spec is not None
            and len(self.constraint_spec.constraints) > 0
        )

    def build(self, parallel: bool = True) -> StencilInstance:
        """
        Materialize the Mann turbulence stencil in memory.
        """
        instance, _ = self.build_with_diagnostics(parallel=parallel)
        return instance

    def build_with_diagnostics(
        self, parallel: bool = True
    ) -> tuple[StencilInstance, BuildDiagnostics]:
        """
        Materialize the Mann turbulence stencil in memory and return build diagnostics.
        """
        benchmark = {}
        tstart = perf_counter()
        if self.constrained:
            _constraints = np.array(
                [
                    row
                    for constraint in self.constraint_spec.constraints
                    for row in constraint.to_observation_rows()
                ],
                dtype=np.float32,
            )
            stencil = RustConstrainedStencil(
                self.stencil_spec.L,
                self.stencil_spec.gamma,
                self.stencil_spec.Lx,
                self.stencil_spec.Ly,
                self.stencil_spec.Lz,
                self.stencil_spec.Nx,
                self.stencil_spec.Ny,
                self.stencil_spec.Nz,
                self.stencil_spec.aperiodic_x,
                self.stencil_spec.aperiodic_y,
                self.stencil_spec.aperiodic_z,
                _constraints,
                parallel,
                corr_thres=self.constraint_spec.corr_thres,
                spectral_compression_target=self.constraint_spec.spectral_compression_target,
                refinement_iterations=self.constraint_spec.refinement_iterations,
                sinc_thres=self.stencil_spec.sinc_thres,
            )
            benchmark["sparsity"] = stencil.sparsity()
            benchmark["spectral_compression"] = stencil.spectral_compression()
        else:
            stencil = RustStencil(
                self.stencil_spec.L,
                self.stencil_spec.gamma,
                self.stencil_spec.Lx,
                self.stencil_spec.Ly,
                self.stencil_spec.Lz,
                self.stencil_spec.Nx,
                self.stencil_spec.Ny,
                self.stencil_spec.Nz,
                self.stencil_spec.aperiodic_x,
                self.stencil_spec.aperiodic_y,
                self.stencil_spec.aperiodic_z,
                parallel,
                self.stencil_spec.sinc_thres,
            )

        benchmark["stencil_time"] = perf_counter() - tstart
        diagnostics = BuildDiagnostics.model_validate(stencil.build_diagnostics())

        return StencilInstance(stencil, benchmark, self), diagnostics

    def turbulence(self, *_, **__):
        raise RuntimeError(
            "Cannot call `.turbulence()` on a Stencil object. "
            "Call `.build()` first to get a StencilInstance, then call `.turbulence()` on that."
        )


class StencilInstance:
    """
    Built stencil, ready to generate turbulence fields.
    """

    def __init__(
        self,
        stencil: Union[RustStencil, RustConstrainedStencil],
        benchmark: dict,
        params: Stencil,
    ):
        self.stencil: Union[RustStencil, RustConstrainedStencil] = stencil
        self.params: Stencil = params
        self.benchmark: dict = benchmark
        self.sparsity: Union[float, None] = benchmark.get("sparsity")
        self.spectral_compression: Union[float, None] = benchmark.get(
            "spectral_compression"
        )
        self.stencil_time: Union[float, None] = benchmark.get("stencil_time")

    def get_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the spatial grid axes corresponding to the generated field.

        Returns
        -------
        tuple of np.ndarray
            (x, y, z) coordinate arrays of lengths Nx, Ny, Nz respectively.
        """
        return self.stencil.get_axes()

    def turbulence(self, ae: float, seed: int, parallel: bool = True) -> Windfield:
        """
        Generate a 3D Mann turbulence field realization. If the stencil was built
        with constraints, the field matches them.

        Parameters
        ----------
        ae : float
            Turbulence intensity scaling factor (α·ε^{2/3}).
        seed : int
            Random seed for reproducibility.
        parallel : bool, optional
            Whether to use parallel computation during synthesis (default: True).

        Returns
        -------
        Windfield
            Resultant turbulent velocity field, with zero mean (fluctuations only).
        """
        U, V, W = self.stencil.turbulence(float(ae), int(seed), parallel)
        x, y, z = self.get_axes()

        return Windfield(U, V, W, x, y, z)

    def turbulence_with_diagnostics(
        self, ae: float, seed: int, parallel: bool = True
    ) -> tuple[Windfield, TurbulenceDiagnostics]:
        """
        Generate a 3D Mann turbulence field realization alongside generation
        diagnostics (step timings and, for constrained stencils, remaining
        constraint errors and refinement convergence history).
        """
        (U, V, W), raw_diag = self.stencil.turbulence_with_diagnostics(
            float(ae), int(seed), parallel
        )
        x, y, z = self.get_axes()
        diagnostics = TurbulenceDiagnostics.model_validate(raw_diag)

        return Windfield(U, V, W, x, y, z), diagnostics


class StencilSpec(BaseModel, extra="allow"):
    """
    Base stencil template. Can be constrained via `constrain`.
    """

    L: PositiveFloat
    """Length scale (m), characterizes the size of energy-containing eddies"""
    gamma: PositiveFloat
    """Anisotropy parameter [-]"""
    Lx: PositiveFloat
    """Domain length in x-direction (m)"""
    Ly: PositiveFloat
    """Domain length in y-direction (m)"""
    Lz: PositiveFloat
    """Domain length in z-direction (m)"""
    Nx: PositiveInt
    """Number of grid points in x-direction"""
    Ny: PositiveInt
    """Number of grid points in y-direction"""
    Nz: PositiveInt
    """Number of grid points in z-direction"""
    aperiodic_x: bool = False
    """sets aperiodicity in the x-direction. Turning off aperiodicity (false) can reduce computational cost by approximately half."""
    aperiodic_y: bool = True
    """sets aperiodicity in the y-direction. Turning off aperiodicity (false) can reduce computational cost by approximately half."""
    aperiodic_z: bool = True
    """sets aperiodicity in the z-direction. Turning off aperiodicity (false) can reduce computational cost by approximately half."""
    sinc_thres: PositiveFloat = 3.0
    """Threshold for applying the Mann sinc correction to low-frequency modes."""


class ConstraintSpec(BaseModel, extra="allow"):
    """
    Specification for velocity constraints and related parameters.
    """

    constraints: list[Constraint] = Field(..., repr=False)
    """List of velocity constraints at certain positions in 3D space."""
    spectral_compression_target: float = Field(0.5, ge=0, lt=1)
    """Requested compression ratio for the constraint impulse response, in [0, 1).
    The fraction of the spectrum actually discarded is at least the target, and
    exceeds it by a few slices at most (see `StencilInstance.spectral_compression`).
    Too high a target leaves too few modes for many constraints and raises a
    singular-system error."""
    corr_thres: float = Field(0.0, ge=0)
    """Constraint matrix entries with an absolute value at or below this threshold
    are dropped to solve a sparse, inexact system. The default of 0 solves the exact
    dense system, which is usually faster for correlated turbulence."""
    refinement_iterations: NonNegativeInt = 5
    """Refinement passes per turbulence box for constraints that are not on grid nodes.
    The constraint matrix of such constraints is interpolated, which is cheap but
    approximate. Each pass measures the remaining constraint error exactly and solves
    for it, which reduces the error at a cost of one correction per pass. 0 is plain
    interpolation. Constraints on grid nodes are exact and ignore this setting. Dense
    sets of constraints between grid nodes (spacing below the length scale) converge
    slowly or not at all; check `StencilInstance.turbulence_with_diagnostics`."""


class Constraint(BaseModel, extra="forbid"):
    """
    A velocity or line-of-sight constraint at a specific point in space.

    Use `Constraint.velocity` for one or more velocity components, or
    `Constraint.los` for the velocity projected along a unit direction.
    Direct construction without a type defaults to a velocity constraint.
    """

    type: Literal["velocity", "los"] = "velocity"
    x: Finite
    """X-coordinate of the constraint point (m)."""
    y: Finite
    """Y-coordinate of the constraint point (m)."""
    z: Finite
    """Z-coordinate of the constraint point (m)."""
    u: Optional[Finite] = None
    """Desired streamwise velocity (m/s)."""
    v: Optional[Finite] = None
    """Desired lateral velocity (m/s)."""
    w: Optional[Finite] = None
    """Desired vertical velocity (m/s)."""
    direction: Optional[Vector3] = None
    """Unit direction `n` of the observed velocity projection `n . (u, v, w)`."""
    value: Optional[Finite] = None
    """Desired velocity along `direction` (m/s)."""

    def __init__(self, *args, **kwargs):
        if args:
            if len(args) != 3 or {"x", "y", "z"} & kwargs.keys():
                raise TypeError(
                    "only the position can be positional: Constraint(x, y, z, u=...); "
                    "pass u, v, w, direction and value as keywords"
                )
            kwargs = {**dict(zip(("x", "y", "z"), args)), **kwargs}
        super().__init__(**kwargs)

    @classmethod
    def velocity(
        cls, x: float, y: float, z: float, *,
        u: Optional[float] = None,
        v: Optional[float] = None,
        w: Optional[float] = None,
    ) -> Constraint:
        """Constrain any supplied velocity components at a point."""
        return cls(x=x, y=y, z=z, type="velocity", u=u, v=v, w=w)

    @staticmethod
    def los_direction(azimuth_deg: float, elevation_deg: float) -> Vector3:
        """
        Unit vector of a beam pointing outward from the lidar. The azimuth is
        measured from +x toward +y and the elevation above the horizontal.
        """
        azimuth, elevation = radians(azimuth_deg), radians(elevation_deg)
        return (
            cos(elevation) * cos(azimuth),
            cos(elevation) * sin(azimuth),
            sin(elevation),
        )

    @classmethod
    def los(
        cls,
        x: float,
        y: float,
        z: float,
        *,
        direction: Vector3,
        value: float,
    ) -> Constraint:
        """
        Constrain the velocity along a unit line-of-sight direction.

        For a beam pointing outward from the lidar, `value` is positive away
        from the instrument and has the mean wind already subtracted.
        """
        return cls(x=x, y=y, z=z, type="los", direction=direction, value=value)

    @model_validator(mode="after")
    def validate_observation(self) -> Constraint:
        component_values = (self.u, self.v, self.w)
        has_component_values = any(value is not None for value in component_values)
        if self.type == "los":
            if has_component_values:
                raise ValueError("LOS constraints cannot include velocity components")
            if self.direction is None or self.value is None:
                raise ValueError("LOS constraints require direction and value")
            if not isclose(hypot(*self.direction), 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("LOS direction must be a unit vector")
        else:
            if self.direction is not None or self.value is not None:
                raise ValueError("velocity constraints cannot include direction or value")
            if not has_component_values:
                raise ValueError("provide at least one of u, v, or w")

        return self

    def to_observation_rows(
        self,
    ) -> list[tuple[float, float, float, float, float, float, float]]:
        if self.type == "los":
            assert self.direction is not None
            assert self.value is not None
            return [(self.x, self.y, self.z, *self.direction, self.value)]

        rows = []
        if self.u is not None:
            rows.append((self.x, self.y, self.z, 1.0, 0.0, 0.0, self.u))
        if self.v is not None:
            rows.append((self.x, self.y, self.z, 0.0, 1.0, 0.0, self.v))
        if self.w is not None:
            rows.append((self.x, self.y, self.z, 0.0, 0.0, 1.0, self.w))
        return rows


class TurbulenceSpec(BaseModel, extra="allow"):
    """
    Parameters for generating and saving a turbulence wind field realization.
    """

    ae: float
    """Turbulence intensity scaling factor."""
    seed: int
    """Random seed for reproducibility."""
    output: Path
    """Output file path for saving the wind field."""
    format: Literal["npz", "netCDF", "HAWC2"] = "npz"
    """Output file format."""
    u_offset: float = 0.0
    """Velocity offset added to the u velocity component."""
    y_offset: float = 0.0
    """Spatial offset added to the y axis (e.g. to center the box at zero.)"""
    z_offset: float = 0.0
    """Spatial offset added to the z axis."""

    def generate_and_save(
        self, stencil: StencilInstance, parallel: bool = True
    ) -> None:
        wf = (
            stencil.turbulence(self.ae, self.seed, parallel=parallel)
            .translate(self.y_offset, self.z_offset)
            .velocity_offset(self.u_offset)
        )
        wf.write(self.output, format=self.format)

    def generate_and_save_with_diagnostics(
        self, stencil: StencilInstance, parallel: bool = True
    ) -> TurbulenceDiagnostics:
        wf, diagnostics = stencil.turbulence_with_diagnostics(
            self.ae, self.seed, parallel=parallel
        )
        wf.translate(self.y_offset, self.z_offset).velocity_offset(self.u_offset).write(
            self.output, format=self.format
        )
        return diagnostics
