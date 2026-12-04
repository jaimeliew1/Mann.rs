"""
Constrained turbulence along a line.

A sinusoidal streamwise velocity is imposed along the x axis at the centre of the
box. Every realization of the constrained stencil follows it exactly at the
constraint points, while the rest of the box stays turbulent and differs
between seeds.

Constraints on grid nodes are met exactly and are cheap to apply; see
docs/usage/stencil.md for constraints between grid nodes.

Run:
    python examples/example_04_constrained_turbulence.py
"""

import matplotlib.pyplot as plt
import numpy as np

from mannrs import Constraint, Stencil

AE = 0.2
Lx, Ly, Lz = 1000.0, 200.0, 200.0
Nx, Ny, Nz = 300, 32, 32
N_PERIODS = 3
N_BOXES = 10
CONSTRAINT_STEP = 2  # constrain every second grid node along the line


if __name__ == "__main__":
    # The line sits on grid nodes (iy = iz = 16), so the constraints are exact.
    iy = iz = 16
    ix = np.arange(0, Nx, CONSTRAINT_STEP)
    x = ix * Lx / Nx
    u = 10 * np.sin(N_PERIODS * np.pi * x / Lx) + 5 * np.sin(
        5.2 * N_PERIODS * np.pi * x / Lx
    )
    y, z = iy * Ly / Ny, iz * Lz / Nz
    constraints = [Constraint(x=xi, y=y, z=z, u=ui) for xi, ui in zip(x, u)]

    print(f"Building the stencil with {len(constraints)} constraints...")
    stencil = (
        Stencil(
            L=30.0,
            gamma=3.2,
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            Nx=Nx,
            Ny=Ny,
            Nz=Nz,
            sinc_thres=12.0,
            aperiodic_x=True,
        )
        .constrain(constraints)
        .build()
    )
    print(f"Spectral compression: {100 * stencil.spectral_compression:.1f}%")

    print(f"Generating {N_BOXES} constrained turbulence boxes...")
    boxes = [stencil.turbulence(ae=AE, seed=seed) for seed in range(N_BOXES)]
    error = max(np.abs(box.U[ix, iy, iz] - u).max() for box in boxes)
    print(f"Largest deviation from the constraints: {error:.1e} m/s")

    print("Plotting...")
    fig = plt.figure(figsize=(14, 5), layout="constrained")
    grid = fig.add_gridspec(2, N_BOXES, height_ratios=(1, 2))
    for i, box in enumerate(boxes):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(box.U[:, :, iz], aspect="auto")
        ax.axis("off")
        ax.set_title(f"box {i + 1}")

    ax = fig.add_subplot(grid[1, :])
    for box in boxes:
        ax.plot(box.x, box.U[:, iy, iz], lw=0.8)
    ax.plot(x, u, "k.", label="constraints")
    ax.set(title="Centerline velocity", xlabel="x [m]", ylabel="U [m/s]")
    ax.legend()
    plt.show()
