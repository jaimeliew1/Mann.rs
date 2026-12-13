"""
Image-constrained turbulence: the Mona Lisa in the wind.

`encode_image_as_constraint_field()` turns the grey values of an image into
streamwise-velocity constraints on one y-z plane of the box. The generated field
reproduces the image on that plane exactly and is turbulent everywhere else, so
the picture fades out with distance from the plane.

One pixel is placed on every grid node of the plane (4096 constraints), which
keeps them exact and cheap. The compression target is lowered from its default
because this many constraints need many retained spectral modes (see
docs/usage/stencil.md).

Run:
    python examples/example_05_monalisa.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


from mannrs import Stencil, Constraint

IMAGE_FN = Path(__file__).parent / "mona_lisa.webp"

ae, L, gamma = 0.05, 30, 3.9
Lx, Ly, Lz = 1000, 1000, 1000
Nx, Ny, Nz = 128, 64, 64
RES = Ny  # one pixel per grid node in the y-z plane


def encode_image_as_constraint_field(
    image_path: Path,
    x_location: float,
    Ly: float,
    Lz: float,
    resolution: int = 60,
    intensity_scale: float = 5,
) -> list[Constraint]:
    """
    Encode an image as a constraint field at a particular x location.

    Parameters:
    -----------
    image_path : Path or str
        Path to the image file
    x_location : float
        X coordinate where the constraint field should be placed
    Ly : float
        Y dimension of the domain
    Lz : float
        Z dimension of the domain
    resolution : int, default=60
        Resolution to resize the image to (creates resolution x resolution grid).
        Use the number of grid points so that pixels sit on grid nodes.
    intensity_scale : float, default=5
        Scaling factor for the constraint intensities

    Returns:
    --------
    List[Constraint]
        List of Constraint objects representing the image
    """
    # Load and preprocess image
    img = Image.open(image_path).resize((resolution, resolution)).convert("L")
    arr = np.array(img)

    # Normalize to zero-mean and scale
    arr = (arr - arr.mean()) / np.std(arr) * intensity_scale

    # Convert image pixels to constraints
    constraints: list[Constraint] = []
    y_coords: np.ndarray = np.linspace(0, Ly * (Ny - 1) / Ny, resolution)
    z_coords: np.ndarray = np.linspace(0, Lz * (Nz - 1) / Ny, resolution)

    for i, y in enumerate(y_coords):
        for j, z in enumerate(z_coords):
            constraints.append(Constraint(x_location, y, z, u=arr[i, j]))

    return constraints


if __name__ == "__main__":
    # Load mona lisa image as an array zero-mean array.
    constraints = encode_image_as_constraint_field(IMAGE_FN, Lx / 2, Ly, Lz, RES)

    print(f"Generating turbulence stencil with {len(constraints)} constraints...")
    stencil = (
        Stencil(L=L, gamma=gamma, Nx=Nx, Ny=Ny, Nz=Nz, Lx=Lx, Ly=Ly, Lz=Lz)
        .constrain(constraints, spectral_compression_target=0.1)
        .build()
    )

    print(f"Spectral compression: {100 * stencil.spectral_compression:.1f}%")

    print("Generating constrained turbulence...")
    wf = stencil.turbulence(ae, 1234, parallel=True)

    print("Plotting...")
    fig, axes = plt.subplots(1, 8, figsize=(16, 2.4), layout="constrained")
    step = Nx // 8
    for ax, ix in zip(axes, range(0, Nx, step)):
        ax.imshow(wf.U[ix], cmap="gray")
        ax.axis("off")
        ax.set_title(f"x = {wf.x[ix]:.0f} m", fontsize="small")
    fig.suptitle(
        f"U in planes of constant x (the image is constrained at x = {Lx / 2:.0f} m)"
    )

    print("Done!")
    plt.show()
