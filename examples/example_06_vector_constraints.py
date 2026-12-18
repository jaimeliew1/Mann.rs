"""
Constraining several velocity components.

`Constraint.velocity` accepts any combination of `u`, `v` and `w`. Components
that are left out stay free. A sonic anemometer measures all three components,
while a cup anemometer measures only the streamwise one.

Here a mast carries a sonic anemometer at 100 m and cup anemometers at 50 m and
150 m. The generated boxes agree with every reading, and the components that
were not measured vary from seed to seed.

Run:
    python examples/example_06_vector_constraints.py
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
SEEDS = range(3)
MAST_X, MAST_Y = 500.0, 100.0

# Velocity fluctuations [m/s] at the mast.
CONSTRAINTS = [
    Constraint.velocity(x=MAST_X, y=MAST_Y, z=50.0, u=-1.0),  # cup
    Constraint.velocity(x=MAST_X, y=MAST_Y, z=100.0, u=1.5, v=0.5, w=-0.3),  # sonic
    Constraint.velocity(x=MAST_X, y=MAST_Y, z=150.0, u=0.5),  # cup
]


def main() -> None:
    stencil = Stencil(**MANN_PARAMS).constrain(CONSTRAINTS).build()
    results = [stencil.turbulence_with_diagnostics(AE, seed) for seed in SEEDS]
    boxes = [box for box, _ in results]

    # One error per measured component, in the order the constraints were given.
    constraint_diagnostics = results[0][1].constraints
    print(
        f"{len(constraint_diagnostics.errors)} measured components, "
        f"largest error {constraint_diagnostics.max_abs_error:.1e} m/s"
    )

    ix = np.argmin(np.abs(boxes[0].x - MAST_X))
    iy = np.argmin(np.abs(boxes[0].y - MAST_Y))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for name, ax in zip("UVW", axes):
        for seed, box in zip(SEEDS, boxes):
            ax.plot(getattr(box, name)[ix, iy, :], box.z, lw=1, label=f"seed {seed}")
        for c in CONSTRAINTS:
            value = getattr(c, name.lower())
            if value is not None:
                ax.plot(value, c.z, "ko")
        ax.set(title=name, xlabel=f"{name} [m/s]")
    axes[0].set_ylabel("z [m]")
    axes[0].plot([], [], "ko", label="constraints")
    axes[0].legend(fontsize="small")
    fig.suptitle("Velocity profiles at the mast")
    plt.show()


if __name__ == "__main__":
    main()
