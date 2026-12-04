from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Literal, Optional, Union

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

from .mannrs import RustConstrainedStencil, RustStencil
from .Windfield import Windfield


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
        spectral_compression_target: float = 0.8,
        corr_thres: float = 0.0,
        refinement_iterations: int = 5,
    ) -> Stencil:
        """
        Apply constraints to the stencil.
        Returns a ConstrainedStencil object.

        With the default `corr_thres=0.0` the constraints are met exactly. Singular
        constraint sets (duplicates, linearly dependent or too many for the retained
        spectrum) raise a ValueError when the stencil is built.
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

        return StencilInstance(stencil, benchmark, self)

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

    def constraint_errors(
        self, ae: float, seed: int, parallel: bool = True
    ) -> np.ndarray:
        """
        Remaining error `value - observed` of every constraint (one per observation,
        in the order of the constraints, with the observation direction normalized to
        a unit vector) in the field that `turbulence(ae, seed)` returns. Observations are
        evaluated on the Fourier series of the extended field, so they also cover
        constraints between grid nodes. Use it to study `refinement_iterations`.
        """
        if not self.params.constrained:
            raise RuntimeError("Only a constrained stencil has constraint errors.")
        return self.stencil.constraint_errors(float(ae), int(seed), parallel)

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
        Generate a constrained 3D Mann turbulence field realization.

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
            Resultant turbulent velocity field.
        """
        U, V, W = self.stencil.turbulence(float(ae), int(seed), parallel)
        x, y, z = self.get_axes()

        return Windfield(U, V, W, x, y, z)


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
    spectral_compression_target: float = 0.8
    """Desired compression ratio for the constraint impulse response."""
    corr_thres: float = 0.0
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
    slowly or not at all; check `StencilInstance.constraint_errors`."""


class Constraint(BaseModel, extra="allow"):
    """
    One or more linear velocity constraints at a specific point in space.
    """

    x: float
    """X-coordinate of the constraint point (m)."""
    y: float
    """Y-coordinate of the constraint point (m)."""
    z: float
    """Z-coordinate of the constraint point (m)."""
    u: Optional[float] = None
    """Desired streamwise velocity (m/s)."""
    v: Optional[float] = None
    """Desired lateral velocity (m/s)."""
    w: Optional[float] = None
    """Desired vertical velocity (m/s)."""
    coefficients: Optional[tuple[float, float, float]] = None
    """Weights for a linear observation of (u, v, w)."""
    value: Optional[float] = None
    """Desired value of the weighted velocity observation (m/s)."""

    def __init__(self, *args, **kwargs):
        if args:
            if len(args) != 4 or kwargs:
                raise TypeError("positional constraints require exactly x, y, z, and u")
            kwargs = dict(zip(("x", "y", "z", "u"), args))
        super().__init__(**kwargs)

    @model_validator(mode="after")
    def validate_observation(self) -> Constraint:
        component_values = (self.u, self.v, self.w)
        has_component_values = any(value is not None for value in component_values)
        has_linear_value = self.value is not None

        if self.coefficients is not None or has_linear_value:
            if self.coefficients is None or not has_linear_value:
                raise ValueError("coefficients and value must be provided together")
            if has_component_values:
                raise ValueError("use either component values or a linear observation")
            if not any(self.coefficients):
                raise ValueError("linear observation coefficients cannot all be zero")
        elif not has_component_values:
            raise ValueError("provide at least one of u, v, w, or a linear observation")

        return self

    def to_observation_rows(
        self,
    ) -> list[tuple[float, float, float, float, float, float, float]]:
        if self.coefficients is not None:
            assert self.value is not None
            coefficient_u, coefficient_v, coefficient_w = self.coefficients
            return [
                (
                    self.x,
                    self.y,
                    self.z,
                    coefficient_u,
                    coefficient_v,
                    coefficient_w,
                    self.value,
                )
            ]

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
