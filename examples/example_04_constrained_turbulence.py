"""
Constrained turbulence along a line.

A sinusoidal streamwise velocity is imposed along the x axis at the centre of the
box. Every realization of the constrained stencil follows it at the constraint
points, while the rest of the box stays turbulent and differs between seeds.

The constraints sit between grid nodes along x, with a spacing that is not a
whole number of grid cells. The constraint matrix is then interpolated, so each
realization refines the weights against the exact response of the correction
(`refinement_iterations`, default 5). The example compares the remaining
constraint error without and with refinement. See docs/usage/stencil.md for
details.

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
CONSTRAINT_SPACING = 2.37  # grid cells between constraints along the line
REFINEMENT_ITERATIONS = (0, 5)


if __name__ == "__main__":
    # The line runs along grid nodes in y and z (iy = iz = 16), but in x the
    # constraints and the lags between them fall between nodes.
    iy = iz = 16
    x = (0.5 + np.arange(0, Nx - 1.5, CONSTRAINT_SPACING)) * Lx / Nx
    u = 10 * np.sin(N_PERIODS * np.pi * x / Lx) + 5 * np.sin(
        5.2 * N_PERIODS * np.pi * x / Lx
    )
    y, z = iy * Ly / Ny, iz * Lz / Nz
    constraints = [Constraint(x=xi, y=y, z=z, u=ui) for xi, ui in zip(x, u)]

    print(f"Building the stencils with {len(constraints)} constraints...")
    stencils = {
        n: Stencil(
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
        .constrain(constraints, refinement_iterations=n)
        .build()
        for n in REFINEMENT_ITERATIONS
    }
    stencil = stencils[max(REFINEMENT_ITERATIONS)]
    print(f"Spectral compression: {100 * stencil.spectral_compression:.1f}%")

    # Constraints between nodes are not grid values, so the errors are evaluated
    # on the Fourier series of the generated field.
    for n, s in stencils.items():
        error = max(
            np.abs(s.constraint_errors(ae=AE, seed=seed)).max()
            for seed in range(N_BOXES)
        )
        print(f"Largest constraint error, {n} refinement passes: {error:.1e} m/s")

    print(f"Generating {N_BOXES} constrained turbulence boxes...")
    boxes = [stencil.turbulence(ae=AE, seed=seed) for seed in range(N_BOXES)]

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
