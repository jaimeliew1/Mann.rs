"""
Several turbulence boxes from one stencil.

Building the stencil is the expensive part, so it is done once. Each seed then
gives an independent box cheaply. All boxes share the same statistics, but the
velocity at any given point differs from seed to seed.

Run:
    python examples/example_02_many_seeds.py
"""

from time import perf_counter

import matplotlib.pyplot as plt

from mannrs import Stencil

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
SEEDS = range(5)


def main() -> None:
    start = perf_counter()
    stencil = Stencil(**MANN_PARAMS).build()
    print(f"Stencil built once in {perf_counter() - start:.2f} s")

    boxes = []
    for seed in SEEDS:
        start = perf_counter()
        boxes.append(stencil.turbulence(AE, seed))
        print(f"  seed {seed}: box generated in {perf_counter() - start:.2f} s")

    print("\nStandard deviation of each box [m/s]")
    print("  seed      U      V      W")
    for seed, box in zip(SEEDS, boxes):
        print(f"  {seed:4d} {box.U.std():6.2f} {box.V.std():6.2f} {box.W.std():6.2f}")

    # Same stencil, different seeds: the signals differ, the statistics do not.
    iy, iz = len(boxes[0].y) // 2, len(boxes[0].z) // 2
    fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    for seed, box in zip(SEEDS, boxes):
        ax.plot(box.x, box.U[:, iy, iz], lw=0.8, label=f"seed {seed}")
    ax.set(title="U along the centreline", xlabel="x [m]", ylabel="U [m/s]")
    ax.legend(ncol=len(SEEDS), fontsize="small")
    plt.show()


if __name__ == "__main__":
    main()
