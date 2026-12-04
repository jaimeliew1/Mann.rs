"""
Several unconstrained turbulence boxes from one stencil.

The stencil is the expensive part and is built once. Each seed then gives an
independent box cheaply. The first x-plane of every box is plotted.

Run:
    python examples/example_02_unconstrained_turbulence.py
"""

import matplotlib.pyplot as plt
from tqdm import trange

from mannrs import Stencil

AE = 0.2
N_BOXES = 10


if __name__ == "__main__":
    print("Building the turbulence stencil...")
    stencil = Stencil(
        L=30.0,
        gamma=3.2,
        Lx=6000,
        Ly=200,
        Lz=200,
        Nx=8192,
        Ny=32,
        Nz=32,
    ).build()

    print(f"Generating {N_BOXES} turbulence boxes...")
    boxes = [stencil.turbulence(AE, seed) for seed in trange(N_BOXES)]

    print(boxes[-1])
    fig, axes = plt.subplots(1, N_BOXES, figsize=(16, 2), layout="constrained")
    for i, (ax, box) in enumerate(zip(axes, boxes)):
        ax.imshow(box.U[0])
        ax.axis("off")
        ax.set_title(f"box {i + 1}")
    plt.show()
