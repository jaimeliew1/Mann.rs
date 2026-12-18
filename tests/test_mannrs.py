import os
import subprocess
import sys

from mannrs import Constraint, Stencil
from click.testing import CliRunner
from mannrs.CLI import CLI  
import toml
import pytest
import numpy as np


# Test parameters
ae = 0.05
seed = 1234
params = {
    "L": 10.0,
    "gamma": 3.2,
    "Lx": 200,
    "Ly": 200,
    "Lz": 200,
    "Nx": 16,
    "Ny": 16,
    "Nz": 16,
}

constraints = [
    Constraint(x=50, y=100, z=100, u=0.5),
    Constraint(x=100, y=100, z=100, u=0.0),
    Constraint(x=150, y=100, z=100, u=-0.5),
]


# ===== Fixtures =====


@pytest.fixture
def unconstrained_stencil():
    """Fixture providing an unconstrained stencil."""
    return Stencil(**params, parallel=False).build()


@pytest.fixture
def constrained_stencil():
    """Fixture providing a constrained stencil."""
    return Stencil(**params, aperiodic_x=True, parallel=False).constrain(constraints).build()


@pytest.fixture
def unconstrained_wind_field(unconstrained_stencil):
    """Fixture providing an unconstrained wind field."""
    return unconstrained_stencil.turbulence(ae, seed)


@pytest.fixture
def constrained_wind_field(constrained_stencil):
    """Fixture providing a constrained wind field."""
    return constrained_stencil.turbulence(ae, seed)


# ===== Stencil Construction Tests =====


def test_stencil_construction():
    """Test that stencil can be constructed with valid parameters."""
    stencil = Stencil(**params, parallel=False).build()
    assert stencil is not None


def test_stencil_with_various_parameters():
    """Test stencil construction with different parameter sets."""
    # Small grid
    small_params = params.copy()
    small_params.update({"Nx": 8, "Ny": 8, "Nz": 8})
    stencil = Stencil(**small_params, parallel=False).build()
    assert stencil is not None
    
    # Different aspect ratio
    aspect_params = params.copy()
    aspect_params.update({"Lx": 1000, "Ly": 100, "Lz": 50})
    stencil = Stencil(**aspect_params, parallel=False).build()
    assert stencil is not None
    
    # Different Mann parameters
    mann_params = params.copy()
    mann_params.update({"L": 50.0, "gamma": 4.0})
    stencil = Stencil(**mann_params, parallel=False).build()
    assert stencil is not None


def test_stencil_aperiodic_options():
    """Test stencil construction and turbulence generation with aperiodic boundary conditions."""
    expected_shape = (params["Nx"], params["Ny"], params["Nz"])
    
    # Test aperiodic_x
    stencil = Stencil(**params, aperiodic_x=True, parallel=False).build()
    assert stencil is not None
    wf = stencil.turbulence(ae, seed)
    assert wf.U.shape == expected_shape
    assert wf.V.shape == expected_shape
    assert wf.W.shape == expected_shape
    
    # Test aperiodic_y
    stencil = Stencil(**params, aperiodic_y=True, parallel=False).build()
    assert stencil is not None
    wf = stencil.turbulence(ae, seed)
    assert wf.U.shape == expected_shape
    assert wf.V.shape == expected_shape
    assert wf.W.shape == expected_shape
    
    # Test aperiodic_z
    stencil = Stencil(**params, aperiodic_z=True, parallel=False).build()
    assert stencil is not None
    wf = stencil.turbulence(ae, seed)
    assert wf.U.shape == expected_shape
    assert wf.V.shape == expected_shape
    assert wf.W.shape == expected_shape
    
    # Test all aperiodic
    stencil = Stencil(
        **params, 
        aperiodic_x=True, 
        aperiodic_y=True, 
        aperiodic_z=True,
        parallel=False
    ).build()
    assert stencil is not None
    wf = stencil.turbulence(ae, seed)
    assert wf.U.shape == expected_shape
    assert wf.V.shape == expected_shape
    assert wf.W.shape == expected_shape


def test_invalid_params():
    """Test that invalid parameters raise appropriate errors."""
    # Negative grid size
    bad_params = params.copy()
    bad_params["Nx"] = -1
    with pytest.raises(Exception):
        Stencil(**bad_params).build()
    
    # Zero grid size
    bad_params = params.copy()
    bad_params["Ny"] = 0
    with pytest.raises(Exception):
        Stencil(**bad_params).build()
    
    # Negative length scale
    bad_params = params.copy()
    bad_params["L"] = -10.0
    with pytest.raises(Exception):
        Stencil(**bad_params).build()
    
    # Negative domain size
    bad_params = params.copy()
    bad_params["Lx"] = -100
    with pytest.raises(Exception):
        Stencil(**bad_params).build()


# ===== Unconstrained Turbulence Tests =====


def test_unconstrained_shape(unconstrained_wind_field):
    """Test that unconstrained wind field has correct shape."""
    assert unconstrained_wind_field.U.shape == (params["Nx"], params["Ny"], params["Nz"])
    assert unconstrained_wind_field.V.shape == (params["Nx"], params["Ny"], params["Nz"])
    assert unconstrained_wind_field.W.shape == (params["Nx"], params["Ny"], params["Nz"])
    assert unconstrained_wind_field.x.shape == (params["Nx"],)
    assert unconstrained_wind_field.y.shape == (params["Ny"],)
    assert unconstrained_wind_field.z.shape == (params["Nz"],)


def test_unconstrained_types(unconstrained_wind_field):
    """Test that unconstrained wind field components are numpy arrays."""
    assert isinstance(unconstrained_wind_field.U, np.ndarray)
    assert isinstance(unconstrained_wind_field.V, np.ndarray)
    assert isinstance(unconstrained_wind_field.W, np.ndarray)
    assert isinstance(unconstrained_wind_field.x, np.ndarray)
    assert isinstance(unconstrained_wind_field.y, np.ndarray)
    assert isinstance(unconstrained_wind_field.z, np.ndarray)


def test_unconstrained_reproducibility(unconstrained_stencil):
    """Test that unconstrained turbulence generation is reproducible with same seed."""
    wf1 = unconstrained_stencil.turbulence(ae, seed)
    wf2 = unconstrained_stencil.turbulence(ae, seed)
    
    assert np.allclose(wf1.U, wf2.U)
    assert np.allclose(wf1.V, wf2.V)
    assert np.allclose(wf1.W, wf2.W)


def test_unconstrained_different_seeds(unconstrained_stencil):
    """Test that different seeds produce different turbulence."""
    wf1 = unconstrained_stencil.turbulence(ae, seed)
    wf2 = unconstrained_stencil.turbulence(ae, seed + 1)
    
    # Fields should be different
    assert not np.allclose(wf1.U, wf2.U)
    assert not np.allclose(wf1.V, wf2.V)
    assert not np.allclose(wf1.W, wf2.W)
    
    # But should have similar statistics
    assert np.abs(np.mean(wf1.U) - np.mean(wf2.U)) < 0.5
    assert np.abs(np.std(wf1.U) - np.std(wf2.U)) < 0.5


def test_unconstrained_zero_mean(unconstrained_stencil):
    """Test that unconstrained turbulence has approximately zero mean across multiple boxes."""
    
    # Generate multiple boxes with different seeds
    num_boxes = 5
    u_means = []
    v_means = []
    w_means = []
    
    for i in range(num_boxes):
        wf = unconstrained_stencil.turbulence(ae, seed + i * 100)
        u_means.append(np.mean(wf.U))
        v_means.append(np.mean(wf.V))
        w_means.append(np.mean(wf.W))
    

    # Average across all boxes should be close to zero
    assert np.abs(np.mean(u_means)) < 0.1
    assert np.abs(np.mean(v_means)) < 0.1
    assert np.abs(np.mean(w_means)) < 0.1


def test_unconstrained_coordinates(unconstrained_wind_field):
    """Test that coordinate arrays are properly constructed."""
    # Coordinates should be monotonically increasing
    assert np.all(np.diff(unconstrained_wind_field.x) > 0)
    assert np.all(np.diff(unconstrained_wind_field.y) > 0)
    assert np.all(np.diff(unconstrained_wind_field.z) > 0)
    
    # FFT grid coordinates cover the half-open domain [0, L).
    assert np.isclose(unconstrained_wind_field.x[0], 0.0)
    assert np.isclose(unconstrained_wind_field.x[-1], params["Lx"] * (params["Nx"] - 1) / params["Nx"])
    assert np.isclose(unconstrained_wind_field.y[0], 0.0)
    assert np.isclose(unconstrained_wind_field.y[-1], params["Ly"] * (params["Ny"] - 1) / params["Ny"])
    assert np.isclose(unconstrained_wind_field.z[0], 0.0)
    assert np.isclose(unconstrained_wind_field.z[-1], params["Lz"] * (params["Nz"] - 1) / params["Nz"])


# ===== Constrained Turbulence Tests =====


def test_constrained_shape(constrained_wind_field):
    """Test that constrained wind field has correct shape."""
    assert constrained_wind_field.U.shape == (params["Nx"], params["Ny"], params["Nz"])
    assert constrained_wind_field.V.shape == (params["Nx"], params["Ny"], params["Nz"])
    assert constrained_wind_field.W.shape == (params["Nx"], params["Ny"], params["Nz"])
    assert constrained_wind_field.x.shape == (params["Nx"],)
    assert constrained_wind_field.y.shape == (params["Ny"],)
    assert constrained_wind_field.z.shape == (params["Nz"],)


def test_constrained_types(constrained_wind_field):
    """Test that constrained wind field components are numpy arrays."""
    assert isinstance(constrained_wind_field.U, np.ndarray)
    assert isinstance(constrained_wind_field.V, np.ndarray)
    assert isinstance(constrained_wind_field.W, np.ndarray)


def test_constrained_reproducibility(constrained_stencil):
    """Test that constrained turbulence generation is reproducible with same seed."""
    wf1 = constrained_stencil.turbulence(ae, seed)
    wf2 = constrained_stencil.turbulence(ae, seed)
    
    assert np.allclose(wf1.U, wf2.U, atol=1e-5)
    assert np.allclose(wf1.V, wf2.V, atol=1e-5)
    assert np.allclose(wf1.W, wf2.W, atol=1e-5)


def test_constrained_stencil_properties(constrained_stencil):
    """Test properties of constrained stencil."""
    # Test sparsity measurement
    sparsity = constrained_stencil.sparsity
    assert isinstance(sparsity, float)
    assert 0.0 <= sparsity <= 1.0
    
    # Test spectral compression
    compression = constrained_stencil.spectral_compression
    assert isinstance(compression, float)
    assert 0.0 <= compression <= 1.0


def test_single_constraint():
    """Test with a single constraint."""
    single_constraint = [Constraint(x=100, y=100, z=100, u=1.0)]
    stencil = Stencil(**params, parallel=False).constrain(single_constraint).build()
    wf = stencil.turbulence(ae, seed)
    
    assert wf.U.shape == (params["Nx"], params["Ny"], params["Nz"])


def test_multiple_constraints_along_line():
    """Test multiple constraints along a line."""
    line_constraints = [
        Constraint(x=10, y=100, z=100, u=0.0),
        Constraint(x=20, y=100, z=100, u=0.5),
        Constraint(x=30, y=100, z=100, u=1.0),
        Constraint(x=40, y=100, z=100, u=0.5),
        Constraint(x=50, y=100, z=100, u=0.0),
    ]
    stencil = Stencil(**params, parallel=False).constrain(line_constraints).build()
    wf = stencil.turbulence(ae, seed)
    
    assert wf.U.shape == (params["Nx"], params["Ny"], params["Nz"])


def test_vector_and_linear_constraints():
    x_step = params["Lx"] / params["Nx"]
    y_step = params["Ly"] / params["Ny"]
    z_step = params["Lz"] / params["Nz"]
    constraints = [
        Constraint(
            x=x_step,
            y=y_step,
            z=z_step,
            u=0.5,
            v=-0.25,
            w=0.1,
        ),
        Constraint.los(
            x=2 * x_step,
            y=y_step,
            z=z_step,
            direction=(0.8, 0.6, 0.0),
            value=0.2,
        ),
    ]
    stencil = (
        Stencil(**params, parallel=False)
        .constrain(
            constraints,
            spectral_compression_target=0.0,
            corr_thres=0.0,
        )
        .build()
    )
    wind = stencil.turbulence(ae, seed, parallel=False)

    first = (
        np.argmin(np.abs(wind.x - x_step)),
        np.argmin(np.abs(wind.y - y_step)),
        np.argmin(np.abs(wind.z - z_step)),
    )
    second = (
        np.argmin(np.abs(wind.x - 2 * x_step)),
        first[1],
        first[2],
    )
    assert np.isclose(wind.U[first], 0.5, atol=2e-3)
    assert np.isclose(wind.V[first], -0.25, atol=2e-3)
    assert np.isclose(wind.W[first], 0.1, atol=2e-3)
    assert np.isclose(0.8 * wind.U[second] + 0.6 * wind.V[second], 0.2, atol=2e-3)


def test_constraint_requires_valid_observation():
    with pytest.raises(ValueError):
        Constraint(x=0.0, y=0.0, z=0.0)
    with pytest.raises(ValueError):
        Constraint.los(
            x=0.0,
            y=0.0,
            z=0.0,
            direction=(0.0, 0.0, 0.0),
            value=1.0,
        )


def test_only_the_position_may_be_positional():
    assert Constraint(1.0, 2.0, 3.0, v=0.5).to_observation_rows() == [
        (1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.5)
    ]
    with pytest.raises(TypeError, match="keywords"):
        Constraint(1.0, 2.0, 3.0, 0.5)
    with pytest.raises(TypeError, match="keywords"):
        Constraint(1.0, 2.0, x=3.0)


def test_constraint_forms_map_to_observation_rows():
    at = dict(x=1.0, y=2.0, z=3.0)
    assert Constraint.velocity(**at, u=1.0, w=3.0).to_observation_rows() == [
        (1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 1.0),
        (1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 3.0),
    ]
    direction = Constraint.los_direction(90.0, 30.0)
    los = Constraint.los(**at, direction=direction, value=5.0)
    (row,) = los.to_observation_rows()
    assert np.allclose(row[3:6], (0.0, np.cos(np.radians(30)), 0.5), atol=1e-12)
    assert row[6] == 5.0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(x=np.nan, y=0.0, z=0.0, u=1.0),
        dict(x=0.0, y=0.0, z=0.0, u=np.inf),
        dict(type="los", x=0.0, y=0.0, z=0.0, direction=(np.nan, 0.0, 1.0), value=1.0),
        dict(type="los", x=0.0, y=0.0, z=0.0, direction=(0.0, 0.0, 0.0), value=1.0),
        dict(type="los", x=0.0, y=0.0, z=0.0, direction=(0.0, 3.0, 4.0), value=1.0),
        dict(type="los", x=0.0, y=0.0, z=0.0, direction=(1.0, 0.0, 0.0)),
        dict(type="los", x=0.0, y=0.0, z=0.0, u=1.0, direction=(1.0, 0.0, 0.0), value=1.0),
        dict(x=0.0, y=0.0, z=0.0, direction=(1.0, 0.0, 0.0), value=1.0),
        dict(type="unknown", x=0.0, y=0.0, z=0.0, u=1.0),
        dict(type="los", x=0.0, y=0.0, z=0.0, coefficients=(1.0, 0.0, 0.0), value=1.0),
    ],
)
def test_invalid_constraints_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Constraint(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(corr_thres=-1.0),
        dict(corr_thres=float("nan")),
        dict(spectral_compression_target=1.0),
        dict(spectral_compression_target=-0.1),
    ],
)
def test_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Stencil(**params).constrain(constraints, **kwargs)


def test_constraint_types_in_toml(tmp_path):
    data = {
        "stencil_spec": params,
        "constraint_spec": {
            "constraints": [
                dict(x=25.0, y=25.0, z=25.0, u=0.5),
                dict(type="velocity", x=50.0, y=25.0, z=25.0, v=-0.2),
                dict(type="los", x=75.0, y=25.0, z=25.0, direction=[0.8, 0.6, 0.0], value=0.3),
            ]
        },
    }
    path = tmp_path / "constraints.toml"
    path.write_text(toml.dumps(data))
    stencil = Stencil.from_toml(path)
    assert [c.type for c in stencil.constraint_spec.constraints] == ["velocity", "velocity", "los"]
    built = stencil.build(parallel=False)
    _, diag = built.turbulence_with_diagnostics(ae, seed, parallel=False)
    assert diag.constraints.max_abs_error < 1e-4

    for constraint_type in ("typo", None):
        los = data["constraint_spec"]["constraints"][2]
        if constraint_type is None:
            del los["type"]
        else:
            los["type"] = constraint_type
        path.write_text(toml.dumps(data))
        with pytest.raises(ValueError):
            Stencil.from_toml(path)


def test_los_constraint_is_met_on_the_grid():
    dx = params["Lx"] / params["Nx"]
    constraint = Constraint.los(
        4 * dx, 5 * dx, 6 * dx,
        direction=Constraint.los_direction(120.0, 25.0),
        value=-1.5,
    )
    wind = (
        Stencil(**params, parallel=False)
        .constrain([constraint], spectral_compression_target=0.0)
        .build()
        .turbulence(ae, seed, parallel=False)
    )
    (row,) = constraint.to_observation_rows()
    n = np.array(row[3:6])
    at = (4, 5, 6)
    assert np.isclose(n @ [wind.U[at], wind.V[at], wind.W[at]], -1.5, atol=1e-4)


def test_domain_ends_at_last_grid_node():
    dx = params["Lx"] / params["Nx"]
    stencil = Stencil(**params, parallel=False)
    stencil.constrain([Constraint(x=(params["Nx"] - 1) * dx, y=0.0, z=0.0, u=1.0)]).build()
    with pytest.raises(ValueError, match="outside the grid domain"):
        stencil.constrain([Constraint(x=params["Nx"] * dx, y=0.0, z=0.0, u=1.0)]).build()


def test_odd_periodic_nz_is_rejected():
    odd = {**params, "Nz": 15, "aperiodic_z": False}
    with pytest.raises(ValueError, match="Nz must be even"):
        Stencil(**odd).build()
    with pytest.raises(ValueError, match="Nz must be even"):
        Stencil(**odd).constrain(constraints).build()
    assert Stencil(**{**odd, "aperiodic_z": True}).build()


def fourier_evaluate(field, spacing, point):
    """Evaluates the Fourier series of a periodic real field at an arbitrary
    point. The Nyquist mode of an even-length axis is split as a cosine."""
    coefficients = np.fft.fftn(field)
    factors = []
    for n, dx, x in zip(field.shape, spacing, point):
        mode = np.fft.fftfreq(n, 1 / n)
        angle = 2 * np.pi * mode * x / (n * dx)
        phase = np.exp(1j * angle)
        if n % 2 == 0:
            phase[n // 2] = np.cos(angle[n // 2])
        factors.append(phase)
    series = np.einsum("ijk,i,j,k->", coefficients, *factors)
    return series.real / field.size


def test_off_grid_constraint_observation_is_preserved():
    spacing = (params["Lx"] / params["Nx"], params["Ly"] / params["Ny"], params["Lz"] / params["Nz"])
    point = (106.25, 106.25, 106.25)
    coefficients = (0.8, 0.48, 0.36)
    target = 0.7
    stencil = (
        Stencil(**params, aperiodic_y=False, aperiodic_z=False)
        .constrain(
            [
                Constraint.los(
                    x=point[0],
                    y=point[1],
                    z=point[2],
                    direction=coefficients,
                    value=target,
                )
            ],
            spectral_compression_target=0.0,
            corr_thres=0.0,
        )
        .build()
    )
    wind = stencil.turbulence(ae, seed)
    observed = sum(
        coefficient * fourier_evaluate(component, spacing, point)
        for coefficient, component in zip(coefficients, (wind.U, wind.V, wind.W))
    )

    assert observed == pytest.approx(target, abs=1e-4)


def test_duplicate_constraints_raise_value_error():
    duplicate = Constraint(x=50, y=100, z=100, u=0.5)
    with pytest.raises(ValueError, match="singular"):
        Stencil(**params).constrain([duplicate, duplicate]).build()


def test_default_solve_is_exact_for_many_grid_constraints():
    step = params["Lx"] / params["Nx"]
    rng = np.random.default_rng(3)
    nodes = rng.choice(params["Nx"] ** 3, size=300, replace=False)
    index = np.unravel_index(nodes, (params["Nx"],) * 3)
    values = rng.normal(0, 1.0, size=300)
    constraints = [
        Constraint(x=i * step, y=j * step, z=k * step, u=float(value))
        for i, j, k, value in zip(*index, values)
    ]
    wind = Stencil(**params).constrain(constraints).build().turbulence(ae, seed)

    assert np.allclose(wind.U[index], values, atol=1e-4)
    for component in (wind.U, wind.V, wind.W):
        assert np.isfinite(component).all()
        assert np.abs(component).max() < 10 * max(component.std(), 1.0)


def test_off_grid_los_scan_is_met_by_the_fourier_observation():
    """Lidar gates between grid nodes are evaluated with the Fourier series of
    the field (not a trilinear sample), with the default settings."""
    spacing = (params["Lx"] / params["Nx"], params["Ly"] / params["Ny"], params["Lz"] / params["Nz"])
    lidar = np.array([100.0, 100.0, 100.0])
    gates = [
        (azimuth, elevation, distance, value)
        for azimuth, elevation, value in [(10, 5, 1.2), (60, 12, -0.8), (130, 8, 0.4)]
        for distance, elevation in [(30, elevation), (70, elevation + 10)]
    ]
    constraints, beams = [], []
    for azimuth, elevation, distance, value in gates:
        beam = np.array(Constraint.los_direction(azimuth, elevation))
        x, y, z = lidar + distance * beam
        constraints.append(Constraint.los(x, y, z, direction=beam, value=value))
        beams.append(beam)

    stencil = (
        Stencil(**params, aperiodic_y=False, aperiodic_z=False)
        .constrain(constraints)
        .build()
    )
    wind, diag = stencil.turbulence_with_diagnostics(ae, seed)
    fields = (wind.U, wind.V, wind.W)
    for constraint, beam, (*_, value) in zip(constraints, beams, gates):
        point = (constraint.x, constraint.y, constraint.z)
        observed = sum(
            n * fourier_evaluate(field, spacing, point) for n, field in zip(beam, fields)
        )
        assert observed == pytest.approx(value, abs=2e-3)
    assert diag.constraints.max_abs_error < 2e-3


def test_refinement_reduces_errors_of_constraints_between_grid_nodes():
    lengths = {"L": 30.0, "gamma": 3.9, "Lx": 1000, "Ly": 1000, "Lz": 1000}
    shape = {"Nx": 128, "Ny": 64, "Nz": 64}
    side = np.linspace(0, 1000, 20, endpoint=False) * 0.97
    rng = np.random.default_rng(1)
    constraints = [
        Constraint(x=500, y=y, z=z, u=float(rng.normal(0, 2)))
        for y in side
        for z in side
    ]

    def worst_error(iterations):
        instance = (
            Stencil(**lengths, **shape)
            .constrain(constraints, refinement_iterations=iterations)
            .build()
        )
        _, diag = instance.turbulence_with_diagnostics(0.05, 1)
        return diag.constraints.max_abs_error

    plain, refined = worst_error(0), worst_error(5)
    assert plain > 1e-2
    assert refined < 1e-3


def test_unconstrained_diagnostics():
    instance, build_diag = Stencil(**params).build_with_diagnostics(parallel=False)
    assert build_diag.constrained is False
    assert build_diag.parallel is False
    assert build_diag.grid_shape == (16, 16, 16)
    assert build_diag.extended_shape == (16, 31, 32)
    assert build_diag.spacing == pytest.approx((12.5, 12.5, 12.5))
    assert build_diag.total_spectral_modes == 16 * 31 * 17
    assert 0 <= build_diag.sinc_corrected_modes <= build_diag.total_spectral_modes
    assert build_diag.constraints is None
    assert build_diag.timings.total_s >= build_diag.timings.spectral_stencil_s >= 0.0
    assert build_diag.timings.factorization_s is None

    wf_plain = instance.turbulence(ae, seed, parallel=False)
    wf_diag, turb_diag = instance.turbulence_with_diagnostics(ae, seed, parallel=False)
    np.testing.assert_array_equal(wf_plain.U, wf_diag.U)
    np.testing.assert_array_equal(wf_plain.V, wf_diag.V)
    np.testing.assert_array_equal(wf_plain.W, wf_diag.W)

    assert turb_diag.ae == pytest.approx(ae)
    assert turb_diag.seed == seed
    assert turb_diag.constrained is False
    assert turb_diag.constraints is None
    assert turb_diag.timings.total_s >= 0.0
    assert turb_diag.timings.spectral_generation_s >= 0.0
    assert turb_diag.timings.inverse_fft_s >= 0.0
    assert turb_diag.timings.residual_s is None
    assert turb_diag.timings.solve_s is None


def test_constrained_diagnostics_mixed_grid_and_offgrid():
    # dx = dy = dz = 200 / 16 = 12.5 m
    mixed = [
        Constraint.velocity(x=25.0, y=25.0, z=25.0, u=0.5, v=-0.2),  # 2 exact on-grid obs
        Constraint.velocity(x=50.0 + 1e-4, y=25.0, z=25.0, u=0.1),  # 1 snapped on-grid obs (delta = 8e-6 grid)
        Constraint.velocity(x=55.0, y=31.0, z=43.0, u=-0.4),  # 1 off-grid obs
    ]
    instance, build_diag = (
        Stencil(**params)
        .constrain(mixed, spectral_compression_target=0.2, refinement_iterations=4)
        .build_with_diagnostics(parallel=False)
    )
    assert build_diag.constrained is True
    assert build_diag.constraints is not None
    c = build_diag.constraints
    assert c.n_observations == 4
    assert c.n_on_grid == 3
    assert c.n_off_grid == 1
    assert c.n_snapped == 1
    assert 0.0 < c.max_snap_distance_grid < 1e-4
    assert c.n_direct + c.n_fft == 4
    assert c.solver == "dense_cholesky"
    assert c.sparsity == 0.0
    assert c.spectral_compression >= 0.2
    assert c.refinement_iterations == 4
    assert build_diag.timings.retained_spectrum_s is not None
    assert build_diag.timings.phases_s is not None
    assert build_diag.timings.lag_tables_s is not None
    assert build_diag.timings.matrix_assembly_s is not None
    assert build_diag.timings.factorization_s is not None

    wf_plain = instance.turbulence(ae, seed, parallel=False)
    wf_diag, turb_diag = instance.turbulence_with_diagnostics(ae, seed, parallel=False)
    np.testing.assert_array_equal(wf_plain.U, wf_diag.U)
    np.testing.assert_array_equal(wf_plain.V, wf_diag.V)
    np.testing.assert_array_equal(wf_plain.W, wf_diag.W)

    assert turb_diag.constrained is True
    assert turb_diag.constraints is not None
    tc = turb_diag.constraints
    assert tc.errors.shape == (4,)
    assert tc.max_abs_error == pytest.approx(np.max(np.abs(tc.errors)))
    assert tc.rmse == pytest.approx(np.sqrt(np.mean(tc.errors**2)))
    assert tc.max_abs_error < 1e-3
    assert len(tc.error_history) == tc.refinement_iterations_used + 1
    assert tc.error_history[-1] == pytest.approx(tc.max_abs_error)
    assert turb_diag.timings.residual_s is not None
    assert turb_diag.timings.solve_s is not None

    # Sparse solver path
    _, sparse_diag = (
        Stencil(**params)
        .constrain(mixed, corr_thres=0.1)
        .build_with_diagnostics(parallel=False)
    )
    assert sparse_diag.constraints.solver == "sparse_lu"
    assert sparse_diag.constraints.sparsity > 0.0


def test_cli_benchmark_outputs_diagnostics(tmp_path):
    runner = CliRunner()
    input_file = tmp_path / "input.toml"
    output_file = tmp_path / "wf.npz"
    bench_file = tmp_path / "bench.toml"

    toml_dict = {
        "stencil_spec": params,
        "constraint_spec": {
            "constraints": [
                {"x": 50.0, "y": 100.0, "z": 100.0, "u": 0.5},
                {"x": 105.0, "y": 100.0, "z": 100.0, "u": -0.5},
            ]
        },
        "turbulence_boxes": [
            {"ae": ae, "seed": seed, "output": str(output_file)}
        ],
    }
    input_file.write_text(toml.dumps(toml_dict))

    result = runner.invoke(
        CLI, ["--serial", "--benchmark", str(bench_file), str(input_file)]
    )
    assert result.exit_code == 0, result.output
    assert bench_file.exists()
    bench = toml.loads(bench_file.read_text())
    assert bench["build"]["constrained"] is True
    assert bench["build"]["constraints"]["n_on_grid"] == 1
    assert bench["build"]["constraints"]["n_off_grid"] == 1
    assert "factorization_s" in bench["build"]["timings"]
    assert len(bench["turbulence"]) == 1
    assert bench["turbulence"][0]["constraints"]["max_abs_error"] < 1e-3
    assert len(bench["turbulence"][0]["constraints"]["errors"]) == 2


# ===== Constraint Class Tests =====


def test_constraint_creation():
    """Test creating Constraint objects."""
    c = Constraint(x=100, y=100, z=100, u=0.5)
    assert c.x == 100
    assert c.y == 100
    assert c.z == 100
    assert c.u == 0.5


def test_constraint_with_different_values():
    """Test constraints with various values."""
    # Positive constraint
    c1 = Constraint(x=100, y=100, z=100, u=2.0)
    assert c1.u == 2.0
    
    # Negative constraint
    c2 = Constraint(x=100, y=100, z=100, u=-1.5)
    assert c2.u == -1.5
    
    # Zero constraint
    c3 = Constraint(x=100, y=100, z=100, u=0.0)
    assert c3.u == 0.0


# ===== Parallel Execution Tests =====


# ===== Parallel Execution Tests =====


def test_parallel_vs_serial_unconstrained(unconstrained_stencil):
    """Test that parallel and serial execution produce identical results for unconstrained."""
    wf_serial = unconstrained_stencil.turbulence(ae, seed, parallel=False)
    wf_parallel = unconstrained_stencil.turbulence(ae, seed, parallel=True)
    
    assert np.allclose(wf_serial.U, wf_parallel.U)
    assert np.allclose(wf_serial.V, wf_parallel.V)
    assert np.allclose(wf_serial.W, wf_parallel.W)


def test_parallel_vs_serial_constrained(constrained_stencil):
    """Test that parallel and serial execution produce identical results for constrained."""
    wf_serial = constrained_stencil.turbulence(ae, seed, parallel=False)
    wf_parallel = constrained_stencil.turbulence(ae, seed, parallel=True)
    
    # May have small numerical differences in constrained case
    assert np.allclose(wf_serial.U, wf_parallel.U, rtol=1e-5, atol=1e-6)
    assert np.allclose(wf_serial.V, wf_parallel.V, rtol=1e-5, atol=1e-6)
    assert np.allclose(wf_serial.W, wf_parallel.W, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux thread counts")
def test_serial_execution_does_not_start_rayon_workers():
    code = """
from pathlib import Path
import numpy as np
from mannrs import Constraint, Stencil

def threads():
    return len(list(Path("/proc/self/task").iterdir()))

params = dict(L=2.0, gamma=1.0, Lx=8, Ly=8, Lz=8, Nx=8, Ny=8, Nz=8,
              aperiodic_x=False, aperiodic_y=False, aperiodic_z=False)
constraints = [Constraint(x=x, y=y, z=1, u=0.1) for x in range(3) for y in range(4)]
constraints.append(Constraint(x=2.3, y=2.4, z=2.5, v=0.2))
initial = threads()
base = Stencil(**params).build(parallel=False)
components = base.stencil.spectral_component_grids()
correlations = base.stencil.correlation_grids()
impulses = base.stencil.spectral_impulses()
rows = np.array([[1.2, 1.4, 1.5, 0.1]], dtype=np.float32)
direct = base.stencil.constrain(rows, 0.0, 0.0, 1)
direct.turbulence(0.5, 3, False)
for threshold in (0.0, 0.2):
    stencil = (Stencil(**params)
               .constrain(constraints, corr_thres=threshold, spectral_compression_target=0.0)
               .build(parallel=False))
    stencil.turbulence(0.5, 3, parallel=False)
    stencil.turbulence_with_diagnostics(0.5, 3, parallel=False)
assert threads() == initial, (initial, threads())
parallel = Stencil(**params).build(parallel=True)
assert threads() > initial, (initial, threads())
for before, after in zip(components, parallel.stencil.spectral_component_grids()):
    np.testing.assert_allclose(before, after)
for before, after in zip(correlations, parallel.stencil.correlation_grids()):
    np.testing.assert_allclose(before, after)
for before, after in zip(impulses, parallel.stencil.spectral_impulses()):
    np.testing.assert_allclose(before, after)
"""
    env = os.environ.copy()
    env.update(RAYON_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_parallel_stencil_build():
    """Test building stencil with parallel option."""
    stencil = Stencil(**params, parallel=True).build()
    wf = stencil.turbulence(ae, seed, parallel=True)
    
    assert wf.U.shape == (params["Nx"], params["Ny"], params["Nz"])


# ===== Different ae Values Tests =====


def test_different_ae_values(unconstrained_stencil):
    """Test turbulence generation with different ae (eddy lifetime) values."""
    ae_values = [0.1, 0.2, 0.5, 1.0]
    
    wind_fields = []
    for ae_val in ae_values:
        wf = unconstrained_stencil.turbulence(ae_val, seed)
        wind_fields.append(wf)
        assert wf.U.shape == (params["Nx"], params["Ny"], params["Nz"])
    
    # Different ae values should produce different fields
    for i in range(len(wind_fields) - 1):
        assert not np.allclose(wind_fields[i].U, wind_fields[i + 1].U)
        # But statistics should correlate with ae
        std_i = np.std(wind_fields[i].U)
        std_i_plus_1 = np.std(wind_fields[i + 1].U)
        assert std_i > 0 and std_i_plus_1 > 0


# ===== CLI Tests =====


def test_cli_unconstrained(tmp_path):
    """Test CLI with unconstrained turbulence."""
    runner = CliRunner()
    
    input_file = tmp_path / "input_unconstrained.toml"
    output_file = tmp_path / "wf_unconstrained.npz"
    
    toml_dict = {
        "stencil_spec": params,
        "turbulence_boxes": [
            {"ae": ae, "seed": seed, "output": str(output_file)}
        ],
    }
    with open(input_file, "w") as f:
        toml.dump(toml_dict, f)
    
    result = runner.invoke(CLI, ["--serial", str(input_file)])
    assert result.exit_code == 0, result.output
    assert output_file.exists()


def test_cli_constrained(tmp_path):
    """Test CLI with constrained turbulence."""
    runner = CliRunner()
    
    input_file = tmp_path / "input_constrained.toml"
    output_file = tmp_path / "wf_constrained.npz"
    
    # Convert constraints to dict format for TOML
    constraints_dict = [
        {"x": c.x, "y": c.y, "z": c.z, "u": c.u}
        for c in constraints
    ]
    
    toml_dict = {
        "stencil_spec": params,
        "constraints": constraints_dict,
        "turbulence_boxes": [
            {"ae": ae, "seed": seed, "output": str(output_file)}
        ],
    }
    with open(input_file, "w") as f:
        toml.dump(toml_dict, f)
    
    result = runner.invoke(CLI, ["--serial", str(input_file)])
    assert result.exit_code == 0, result.output
    assert output_file.exists()


def test_cli_parallel_serial_comparison(tmp_path):
    """Test that CLI produces same results with --serial and --parallel."""
    runner = CliRunner()
    
    input_file = tmp_path / "input.toml"
    output_serial = tmp_path / "wf_serial.npz"
    output_parallel = tmp_path / "wf_parallel.npz"
    
    # Create input file for serial run
    toml_dict_serial = {
        "stencil_spec": params,
        "turbulence_boxes": [
            {"ae": ae, "seed": seed, "output": str(output_serial)}
        ],
    }
    with open(input_file, "w") as f:
        toml.dump(toml_dict_serial, f)
    
    # Run CLI with --serial
    result_serial = runner.invoke(CLI, ["--serial", str(input_file)])
    assert result_serial.exit_code == 0, result_serial.output
    
    # Update for parallel run
    toml_dict_parallel = {
        "stencil_spec": params,
        "turbulence_boxes": [
            {"ae": ae, "seed": seed, "output": str(output_parallel)}
        ],
    }
    with open(input_file, "w") as f:
        toml.dump(toml_dict_parallel, f)
    
    # Run CLI with --parallel
    result_parallel = runner.invoke(CLI, ["--parallel", str(input_file)])
    assert result_parallel.exit_code == 0, result_parallel.output
    
    # Compare outputs
    data_serial = np.load(output_serial)
    data_parallel = np.load(output_parallel)
    
    assert np.allclose(data_serial["u"], data_parallel["u"], rtol=1e-5)
    assert np.allclose(data_serial["v"], data_parallel["v"], rtol=1e-5)
    assert np.allclose(data_serial["w"], data_parallel["w"], rtol=1e-5)


def test_cli_multiple_boxes(tmp_path):
    """Test CLI with multiple turbulence boxes."""
    runner = CliRunner()
    
    input_file = tmp_path / "input_multi.toml"
    output_1 = tmp_path / "wf_1.npz"
    output_2 = tmp_path / "wf_2.npz"
    output_3 = tmp_path / "wf_3.npz"
    
    toml_dict = {
        "stencil_spec": params,
        "turbulence_boxes": [
            {"ae": 0.1, "seed": 1111, "output": str(output_1)},
            {"ae": 0.2, "seed": 2222, "output": str(output_2)},
            {"ae": 0.3, "seed": 3333, "output": str(output_3)},
        ],
    }
    with open(input_file, "w") as f:
        toml.dump(toml_dict, f)
    
    result = runner.invoke(CLI, ["--serial", str(input_file)])
    assert result.exit_code == 0, result.output
    
    # All outputs should exist
    assert output_1.exists()
    assert output_2.exists()
    assert output_3.exists()
    
    # They should all have the correct shape
    for output_file in [output_1, output_2, output_3]:
        data = np.load(output_file)
        assert data["u"].shape == (params["Nx"], params["Ny"], params["Nz"])


def test_cli_invalid_input(tmp_path):
    """Test CLI with invalid input file."""
    runner = CliRunner()
    
    # Non-existent file
    result = runner.invoke(CLI, ["--serial", str(tmp_path / "nonexistent.toml")])
    assert result.exit_code != 0
    
    # Empty file
    empty_file = tmp_path / "empty.toml"
    empty_file.write_text("")
    result = runner.invoke(CLI, ["--serial", str(empty_file)])
    assert result.exit_code != 0


# ===== Statistical Properties Tests =====





def test_isotropy_ratio(unconstrained_wind_field):
    """Test that variance ratios are reasonable for Mann turbulence."""
    # Use larger grid for better statistics

    wf = unconstrained_wind_field
    
    var_u = np.var(wf.U)
    var_v = np.var(wf.V)
    var_w = np.var(wf.W)
    
    # Mann model produces anisotropic turbulence
    # U variance should typically be larger than V and W
    assert var_u > 0
    assert var_v > 0
    assert var_w > 0
    
    # Check that ratios are within reasonable bounds (not isotropic, but not extreme)
    assert 0.1 < var_v / var_u < 10.0
    assert 0.1 < var_w / var_u < 10.0
