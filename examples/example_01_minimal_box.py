"""
Minimal example: build a stencil, generate one turbulence box and save it.

A `Stencil` holds the Mann parameters and the box geometry. `build()` does the
expensive precomputation, and `turbulence(ae, seed)` then draws one random box
from it. `ae` scales the turbulence amplitude and `seed` makes the box
reproducible.

Run:
    python examples/example_01_minimal_box.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

from mannrs import Stencil

MANN_PARAMS = {
    "L": 30.0,  # length scale [m]
    "gamma": 3.2,  # anisotropy [-]
    "Lx": 6000.0,  # box length in x [m]
    "Ly": 200.0,  # box length in y [m]
    "Lz": 200.0,  # box length in z [m]
    "Nx": 2048,  # grid points in x
    "Ny": 32,  # grid points in y
    "Nz": 32,  # grid points in z
}
AE = 0.2
SEED = 1234
OUTPUT = Path(__file__).with_name("output.npz")


def main() -> None:
    wind = Stencil(**MANN_PARAMS).build().turbulence(AE, SEED)
    print(wind)

    wind.write(OUTPUT)
    print(f"Saved to {OUTPUT}")

    # U on the horizontal plane at mid-height. The box is long, so the x axis
    # is stretched to fit.
    iz = len(wind.z) // 2
    fig, ax = plt.subplots(figsize=(10, 2.5), layout="constrained")
    image = ax.imshow(
        wind.U[:, :, iz].T,
        origin="lower",
        extent=(wind.x[0], wind.x[-1], wind.y[0], wind.y[-1]),
        aspect="auto",
        cmap="RdBu_r",
    )
    ax.set(title=f"U at z = {wind.z[iz]:.0f} m", xlabel="x [m]", ylabel="y [m]")
    fig.colorbar(image, ax=ax, label="U [m/s]")
    plt.show()


if __name__ == "__main__":
    main()
