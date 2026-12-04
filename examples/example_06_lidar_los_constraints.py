"""
Turbulence constrained by LiDAR line-of-sight (LOS) measurements.

Each range gate of a scanning lidar measures one velocity component: the
projection of the wind on the beam, `n . (U_mean + u)`. `Constraint.los` turns a
gate into such a constraint. The generated box matches every gate, while the
velocity components that the beams do not see stay turbulent.

Conventions
  * Azimuth is measured from +x toward +y and elevation above the horizontal.
  * The beam points outward from the lidar and the sample velocities are
    positive away from it. If your instrument reports positive velocity toward
    the lidar, negate the measurements before using them.
  * Mannrs generates zero-mean fluctuations, so the projected mean wind is
    subtracted from each measurement.

The sample CSV (columns range_m, azimuth_deg, elevation_deg, los_mps) is a
synthetic scan whose gates lie on grid nodes of the box below, so the
constraints are exact and the box can be sampled directly. Real lidar data
should be quality-filtered and averaged before it is used as hard constraints.

Run:
    python examples/example_06_lidar_los_constraints.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mannrs import Constraint, Stencil

CSV_FILE = Path(__file__).with_name("lidar_los_sample.csv")
LIDAR_POSITION = np.array([500.0, 500.0, 50.0])  # lidar location in the box [m]
MEAN_WIND = np.array([10.0, 0.5, 0.1])  # mean wind (U, V, W) [m/s]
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


if __name__ == "__main__":
    scan = np.genfromtxt(CSV_FILE, delimiter=",", names=True)
    ranges, azimuth, elevation, los = (
        scan[name] for name in ("range_m", "azimuth_deg", "elevation_deg", "los_mps")
    )

    beams = np.array(
        [Constraint.los_direction(a, e) for a, e in zip(azimuth, elevation)]
    )
    positions = LIDAR_POSITION + ranges[:, None] * beams
    fluctuations = los - beams @ MEAN_WIND

    constraints = [
        Constraint.los(*position, a, e, value)
        for position, a, e, value in zip(positions, azimuth, elevation, fluctuations)
    ]

    print(f"Building the constrained stencil for {len(constraints)} LOS gates...")
    stencil = Stencil(**STENCIL_PARAMS).constrain(constraints).build()
    wind = stencil.turbulence(AE, SEED)

    # The gates are on grid nodes, so the fit can be read from the box directly.
    spacing = np.array([wind.x[1], wind.y[1], wind.z[1]])
    nodes = np.rint(positions / spacing).astype(int)
    assert np.allclose(nodes * spacing, positions), "gates are not on grid nodes"
    fluctuation_at_gates = np.stack([wind.U, wind.V, wind.W], axis=-1)[tuple(nodes.T)]
    simulated = np.einsum("ij,ij->i", beams, MEAN_WIND + fluctuation_at_gates)
    rmse = np.sqrt(np.mean((simulated - los) ** 2))
    print(f"LOS fit at the gates: RMSE {rmse:.1e} m/s")

    # The solver reports the same quantity on the Fourier series of the field,
    # which also covers gates between grid nodes.
    errors = stencil.constraint_errors(AE, SEED)
    print(f"Largest constraint error from the solver: {np.abs(errors).max():.1e} m/s")

    print("Plotting...")
    iz = int(np.rint(np.median(positions[:, 2]) / spacing[2]))
    fig, (ax_map, ax_fit) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    image = ax_map.imshow(
        wind.U[:, :, iz].T,
        origin="lower",
        extent=(wind.x[0], wind.x[-1], wind.y[0], wind.y[-1]),
        aspect="auto",
        cmap="RdBu_r",
    )
    ax_map.scatter(
        *positions[:, :2].T, c=los, cmap="viridis", edgecolors="k", linewidths=0.4
    )
    ax_map.plot(*LIDAR_POSITION[:2], "k^", ms=10, label="lidar")
    ax_map.set(
        title=f"U fluctuation at z = {wind.z[iz]:.0f} m and the gates",
        xlabel="x [m]",
        ylabel="y [m]",
    )
    ax_map.legend()
    fig.colorbar(image, ax=ax_map, label="U fluctuation [m/s]")

    ax_fit.plot(los, simulated, ".")
    limits = [los.min(), los.max()]
    ax_fit.plot(limits, limits, "k--", label="perfect fit")
    ax_fit.set(
        title=f"LOS constraint fit (RMSE {rmse:.1e} m/s)",
        xlabel="Measured LOS velocity [m/s]",
        ylabel="Simulated LOS velocity [m/s]",
        aspect="equal",
    )
    ax_fit.legend()
    plt.show()
