"""
Many constraints along a line.

A sinusoidal streamwise velocity is imposed along the x axis at the centre of
the box, one constraint every 50 m. Every box follows the sinusoid at the
constraint points, while the rest of the box stays turbulent and differs between
seeds.

The constraints are an ordinary list, so they can be generated with a loop or
a comprehension from any data source.

Run:
    python examples/example_05_constraint_line.py
"""

import matplotlib.pyplot as plt
import numpy as np

from mannrs import Constraint, Stencil

MANN_PARAMS = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 1000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 256,
    "Ny": 32,
    "Nz": 32,
}
AE = 0.2
SEEDS = range(5)
AMPLITUDE = 3.0  # [m/s]
WAVELENGTH = 400.0  # [m]
SPACING = 50.0  # distance between constraints [m]


def main() -> None:
    x = np.arange(SPACING, MANN_PARAMS["Lx"], SPACING)
    u = AMPLITUDE * np.sin(2 * np.pi * x / WAVELENGTH)
    y, z = MANN_PARAMS["Ly"] / 2, MANN_PARAMS["Lz"] / 2
    constraints = [Constraint.velocity(x=xi, y=y, z=z, u=ui) for xi, ui in zip(x, u)]

    print(f"Building the stencil with {len(constraints)} constraints...")
    stencil = Stencil(**MANN_PARAMS).constrain(constraints).build()

    results = [stencil.turbulence_with_diagnostics(AE, seed) for seed in SEEDS]
    boxes = [box for box, _ in results]
    error = max(diagnostics.constraints.max_abs_error for _, diagnostics in results)
    print(f"Largest constraint error over {len(SEEDS)} boxes: {error:.1e} m/s")

    iy, iz = len(boxes[0].y) // 2, len(boxes[0].z) // 2
    fig, (ax_planes, ax_line) = plt.subplots(
        2, 1, figsize=(10, 6), height_ratios=(1, 2), layout="constrained"
    )
    ax_planes.imshow(
        boxes[0].U[:, :, iz].T,
        origin="lower",
        extent=(0, MANN_PARAMS["Lx"], 0, MANN_PARAMS["Ly"]),
        aspect="auto",
        cmap="RdBu_r",
    )
    ax_planes.set(title="U at mid-height (seed 0)", xlabel="x [m]", ylabel="y [m]")

    for seed, box in zip(SEEDS, boxes):
        ax_line.plot(box.x, box.U[:, iy, iz], lw=0.8, label=f"seed {seed}")
    ax_line.plot(x, u, "ko", label="constraints")
    ax_line.set(title="U along the centreline", xlabel="x [m]", ylabel="U [m/s]")
    ax_line.legend(ncol=6, fontsize="small")
    plt.show()


if __name__ == "__main__":
    main()
