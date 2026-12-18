"""
Image-constrained turbulence: the Mona Lisa in the wind.

`encode_image_as_constraints()` turns the grey values of an image into
streamwise-velocity constraints on one y-z plane of the box, one pixel per grid
point. The generated field reproduces the image on that plane and is turbulent
everywhere else, so the picture fades out with distance from the plane.

This is a large constraint set (Ny x Nz = 4096 constraints), and shows that the
same `constrain` call scales from a handful of measurements to thousands.
Pillow is needed to read the image (`pip install pillow`).

Run:
    python examples/example_08_image_in_the_wind.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from mannrs import Constraint, Stencil

IMAGE_FILE = Path(__file__).with_name("mona_lisa.webp")

MANN_PARAMS = {
    "L": 30.0,
    "gamma": 3.9,
    "Lx": 1000.0,
    "Ly": 1000.0,
    "Lz": 1000.0,
    "Nx": 128,
    "Ny": 64,
    "Nz": 64,
}
AE = 0.05
SEED = 1234
IMAGE_X = 500.0  # x position of the image plane [m]
INTENSITY = 5.0  # standard deviation of the image velocities [m/s]


def encode_image_as_constraints(
    image_path: Path, x: float, Ly: float, Lz: float, Ny: int, Nz: int, intensity: float
) -> list[Constraint]:
    """
    One U constraint per pixel on the plane at `x`, with the image upright and
    its horizontal axis along y. The image is resized to Ny x Nz pixels and the
    grey values are normalised to zero mean and standard deviation `intensity`.
    """
    image = Image.open(image_path).convert("L").resize((Ny, Nz))
    grey = np.asarray(image, dtype=float)
    grey = (grey - grey.mean()) / grey.std() * intensity

    return [
        Constraint.velocity(
            x=x, y=col * Ly / Ny, z=(Nz - 1 - row) * Lz / Nz, u=grey[row, col]
        )
        for row in range(Nz)
        for col in range(Ny)
    ]


def main() -> None:
    constraints = encode_image_as_constraints(
        IMAGE_FILE,
        IMAGE_X,
        MANN_PARAMS["Ly"],
        MANN_PARAMS["Lz"],
        MANN_PARAMS["Ny"],
        MANN_PARAMS["Nz"],
        INTENSITY,
    )

    print(f"Building the stencil with {len(constraints)} constraints...")
    stencil = Stencil(**MANN_PARAMS).constrain(constraints).build()

    print("Generating constrained turbulence...")
    wind = stencil.turbulence(AE, SEED)

    print("Plotting...")
    n_planes = 8
    fig, axes = plt.subplots(1, n_planes, figsize=(16, 2.4), layout="constrained")
    for ax, ix in zip(axes, range(0, len(wind.x), len(wind.x) // n_planes)):
        ax.imshow(wind.U[ix].T, origin="lower", cmap="gray")
        ax.axis("off")
        ax.set_title(f"x = {wind.x[ix]:.0f} m", fontsize="small")
    fig.suptitle(f"U in planes of constant x (the image is constrained at x = {IMAGE_X:.0f} m)")
    plt.show()


if __name__ == "__main__":
    main()
