"""
Generate a Mann turbulence field constrained by LiDAR line-of-sight data.

Run from any directory:
    python examples/example_06_lidar_los_constraints.py

Use another CSV with the columns range_m, azimuth_deg, elevation_deg, los_mps:
    python examples/example_06_lidar_los_constraints.py --csv scan.csv

Azimuth is measured from +x toward +y; elevation is above the horizontal.
The sample CSV contains one synthetic scan with gate locations on grid nodes.
Real LiDAR data should be quality-filtered and averaged before being treated as
hard constraints.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from mannrs import Constraint, Stencil


# Flip this sign if the LiDAR uses the opposite positive radial-velocity convention.
LOS_SIGN = 1.0
LIDAR_POSITION = np.array([500.0, 500.0, 50.0])
MEAN_WIND = np.array([10.0, 0.5, 0.1])
AE = 0.2
SEED = 1234

STENCIL_PARAMS = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 2000.0,
    "Ly": 1000.0,
    "Lz": 400.0,
    "Nx": 40,
    "Ny": 20,
    "Nz": 16,
    "aperiodic_x": True,
    "aperiodic_y": False,
    "aperiodic_z": False,
}


def load_lidar_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one scan from the documented four-column CSV format."""
    data = np.genfromtxt(
        path, delimiter=",", names=True, dtype=np.float64, encoding="utf-8"
    )
    required = {"range_m", "azimuth_deg", "elevation_deg", "los_mps"}
    names = set(data.dtype.names or ())
    missing = required - names
    if missing:
        raise ValueError(f"{path} is missing CSV columns: {', '.join(sorted(missing))}")

    data = np.atleast_1d(data)
    ranges = np.asarray(data["range_m"], dtype=np.float64)
    azimuth_deg = np.asarray(data["azimuth_deg"], dtype=np.float64)
    elevation_deg = np.asarray(data["elevation_deg"], dtype=np.float64)
    los_velocity = np.asarray(data["los_mps"], dtype=np.float64)
    values = np.column_stack((ranges, azimuth_deg, elevation_deg, los_velocity))
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{path} must contain finite LiDAR measurements")
    if np.any(ranges <= 0):
        raise ValueError("LiDAR range values must be positive")
    return ranges, azimuth_deg, elevation_deg, los_velocity


def beam_vectors(azimuth_deg: np.ndarray, elevation_deg: np.ndarray) -> np.ndarray:
    azimuth = np.deg2rad(azimuth_deg)
    elevation = np.deg2rad(elevation_deg)
    return np.column_stack(
        (
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).with_name("lidar_los_sample.csv"),
        help="LiDAR CSV (defaults to the sample CSV next to this script)",
    )
    args = parser.parse_args()

    ranges, azimuth_deg, elevation_deg, los_velocity = load_lidar_csv(args.csv)
    beams = LOS_SIGN * beam_vectors(azimuth_deg, elevation_deg)
    positions = LIDAR_POSITION + ranges[:, None] * beam_vectors(
        azimuth_deg, elevation_deg
    )

    # Mannrs generates zero-mean turbulent fluctuations, so remove the mean flow
    # contribution from the measured radial velocities before constraining the field.
    los_fluctuations = los_velocity - beams @ MEAN_WIND
    constraints = [
        Constraint(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
            coefficients=tuple(float(value) for value in coefficients),
            value=float(value),
        )
        for position, coefficients, value in zip(
            positions, beams, los_fluctuations
        )
    ]

    print(f"Building constrained stencil for {len(constraints)} LOS gates...")
    stencil = (
        Stencil(**STENCIL_PARAMS)
        .constrain(
            constraints,
            spectral_compression_target=0.0,
            corr_thres=0.0,
        )
        .build()
    )
    wind = stencil.turbulence(AE, SEED)

    interpolators = [
        RegularGridInterpolator(
            (wind.x, wind.y, wind.z),
            component,
            bounds_error=True,
        )
        for component in (wind.U, wind.V, wind.W)
    ]
    sampled_components = np.column_stack(
        [interpolator(positions) for interpolator in interpolators]
    )
    predicted_los = np.einsum(
        "ij,ij->i", beams, MEAN_WIND + sampled_components
    )
    rmse = float(np.sqrt(np.mean((predicted_los - los_velocity) ** 2)))
    print(f"LOS fit RMSE at gate locations: {rmse:.5f} m/s")

    z_index = int(np.argmin(np.abs(wind.z - np.median(positions[:, 2]))))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    image = axes[0].imshow(
        wind.U[:, :, z_index].T,
        origin="lower",
        extent=(wind.x[0], wind.x[-1], wind.y[0], wind.y[-1]),
        aspect="auto",
        cmap="RdBu_r",
    )
    axes[0].scatter(
        positions[:, 0],
        positions[:, 1],
        c=los_velocity,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.4,
        label="LiDAR gates",
    )
    axes[0].set(
        title="U fluctuation and LiDAR gate locations",
        xlabel="x [m]",
        ylabel="y [m]",
    )
    fig.colorbar(image, ax=axes[0], label="U fluctuation [m/s]")

    axes[1].scatter(los_velocity, predicted_los, s=28)
    limits = np.array(
        [
            min(float(los_velocity.min()), float(predicted_los.min())),
            max(float(los_velocity.max()), float(predicted_los.max())),
        ]
    )
    axes[1].plot(limits, limits, "k--", label="perfect fit")
    axes[1].set(
        title=f"LOS constraint fit (RMSE {rmse:.4f} m/s)",
        xlabel="Measured LOS velocity [m/s]",
        ylabel="Simulated LOS velocity [m/s]",
    )
    axes[1].axis("equal")
    axes[1].legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
