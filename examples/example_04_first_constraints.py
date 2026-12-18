"""
Turbulence that matches a few measurements.

Three mast readings of the streamwise velocity are imposed with
`Stencil.constrain`. Every box generated from the constrained stencil passes
through the readings, while the rest of the box stays turbulent and differs
between seeds.

Constraints are positions in metres plus a velocity. They do not need to lie on
grid nodes.

Mann.rs generates zero-mean *fluctuations*, so the constrained values are
fluctuations too: a reading of 9.5 m/s in a 8 m/s mean wind is `u = 1.5`.

`turbulence_with_diagnostics` returns the field together with a diagnostics
object whose `constraints.errors` reports `value - field` at every constraint,
so the fit can be checked directly.

Run:
    python examples/example_04_first_constraints.py
"""

import matplotlib.pyplot as plt
import numpy as np

from mannrs import Constraint, Stencil

MANN_PARAMS = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 6000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 2048,
    "Ny": 32,
    "Nz": 32,
}
AE = 0.2
SEEDS = range(3)

# Streamwise velocity fluctuations [m/s] measured at three places along a line.
CONSTRAINTS = [
    Constraint.velocity(x=1000.0, y=100.0, z=100.0, u=2.0),
    Constraint.velocity(x=2000.0, y=100.0, z=100.0, u=-1.5),
    Constraint.velocity(x=3000.0, y=100.0, z=100.0, u=1.0),
]


def main() -> None:
    stencil = Stencil(**MANN_PARAMS).constrain(CONSTRAINTS).build()
    results = [stencil.turbulence_with_diagnostics(AE, seed) for seed in SEEDS]
    boxes = [box for box, _ in results]

    for seed, (_, diagnostics) in zip(SEEDS, results):
        print(
            f"seed {seed}: largest constraint error "
            f"{diagnostics.constraints.max_abs_error:.1e} m/s"
        )

    iy, iz = len(boxes[0].y) // 2, len(boxes[0].z) // 2
    fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
    for seed, box in zip(SEEDS, boxes):
        ax.plot(box.x, box.U[:, iy, iz], lw=0.8, label=f"seed {seed}")
    ax.plot(
        [c.x for c in CONSTRAINTS],
        [c.u for c in CONSTRAINTS],
        "ko",
        label="constraints",
    )
    ax.set(title="U along the centreline", xlabel="x [m]", ylabel="U [m/s]")
    ax.legend(ncol=4, fontsize="small")
    plt.show()


if __name__ == "__main__":
    main()
