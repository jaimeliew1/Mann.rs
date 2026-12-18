"""
Data behind the documentation and README figures.

Both `build_docs_figures.py` (interactive Vega-Lite charts) and
`build_static_figures.py` (SVG images for the README) draw from these functions,
so the two versions of a figure always show the same thing. The setups mirror
the example scripts in `examples/`.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from mannrs import Constraint, Stencil, mann_spectra

ROOT = Path(__file__).resolve().parents[1]


# --- A turbulence box (example 01) ------------------------------------------

BOX_PARAMS = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 1024.0,
    "Ly": 144.0,
    "Lz": 144.0,
    "Nx": 64,
    "Ny": 24,
    "Nz": 24,
}
BOX_AE = 0.2
BOX_SEED = 1234


def turbulence_box():
    """A small unconstrained box, with grid spacings that are exact in binary."""
    return Stencil(**BOX_PARAMS).build().turbulence(BOX_AE, BOX_SEED)


# --- Constraints along a line (example 05) ----------------------------------

LINE_PARAMS = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 1000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 256,
    "Ny": 32,
    "Nz": 32,
}
LINE_AE = 0.2
LINE_SEEDS = range(10)


def constraint_line():
    """Centreline U of several boxes that follow a sinusoid at 19 constraints."""
    x_c = np.arange(50.0, LINE_PARAMS["Lx"], 50.0)
    u_c = 3.0 * np.sin(2 * np.pi * x_c / 400.0)
    y, z = LINE_PARAMS["Ly"] / 2, LINE_PARAMS["Lz"] / 2
    constraints = [Constraint.velocity(x=x, y=y, z=z, u=u) for x, u in zip(x_c, u_c)]

    stencil = Stencil(**LINE_PARAMS).constrain(constraints).build()
    results = [stencil.turbulence_with_diagnostics(LINE_AE, seed) for seed in LINE_SEEDS]
    boxes = [box for box, _ in results]
    worst = max(diag.constraints.max_abs_error for _, diag in results)
    if worst > 1e-3:
        raise RuntimeError(f"constraints are not met (largest error {worst:.1e} m/s)")

    iy, iz = LINE_PARAMS["Ny"] // 2, LINE_PARAMS["Nz"] // 2
    return {
        "x": boxes[0].x,
        "u": np.array([box.U[:, iy, iz] for box in boxes]),  # (seeds, Nx)
        "x_constraint": x_c,
        "u_constraint": u_c,
    }


# --- An image in the wind (example 08) --------------------------------------

IMAGE_FILE = ROOT / "examples" / "mona_lisa.webp"
IMAGE_PARAMS = {
    "L": 30.0,
    "gamma": 3.9,
    "Lx": 1000.0,
    "Ly": 1000.0,
    "Lz": 1000.0,
    "Nx": 128,
    "Ny": 64,
    "Nz": 64,
}
IMAGE_AE = 0.05
IMAGE_SEED = 1234
IMAGE_X = 500.0
IMAGE_INTENSITY = 5.0
IMAGE_PLANES = range(40, 89, 4)  # x-planes around the image, 31.25 m apart


def image_in_the_wind():
    """U on y-z planes around a plane that is constrained to show an image."""
    Ny, Nz = IMAGE_PARAMS["Ny"], IMAGE_PARAMS["Nz"]
    Ly, Lz = IMAGE_PARAMS["Ly"], IMAGE_PARAMS["Lz"]
    grey = np.asarray(Image.open(IMAGE_FILE).convert("L").resize((Ny, Nz)), dtype=float)
    grey = (grey - grey.mean()) / grey.std() * IMAGE_INTENSITY
    constraints = [
        Constraint.velocity(
            x=IMAGE_X, y=col * Ly / Ny, z=(Nz - 1 - row) * Lz / Nz, u=grey[row, col]
        )
        for row in range(Nz)
        for col in range(Ny)
    ]

    stencil = Stencil(**IMAGE_PARAMS).constrain(constraints).build()
    wind, diag = stencil.turbulence_with_diagnostics(IMAGE_AE, IMAGE_SEED)
    worst = diag.constraints.max_abs_error
    if worst > 1e-3:
        raise RuntimeError(f"constraints are not met (largest error {worst:.1e} m/s)")

    planes = list(IMAGE_PLANES)
    return {
        "x": wind.x[planes],
        "y": wind.y,
        "z": wind.z,
        "u": wind.U[planes],  # (planes, Ny, Nz)
    }


# --- Box spectra against theory (advanced example a02) ----------------------

SPECTRA_PARAMS = {
    "L": 1.0,
    "gamma": 3.2,
    "Lx": 32.0,
    "Ly": 8.0,
    "Lz": 8.0,
    "Nx": 512,
    "Ny": 64,
    "Nz": 64,
}
SPECTRA_AE = 1.0
SPECTRA_BOXES = 20
SPECTRA_BINS = 40


def _box_spectra(wind, Lx, Nx):
    """One-point spectra of a box along x, averaged over y and z."""
    sampling = 2 * np.pi / (Lx / Nx)
    k = np.fft.rfftfreq(Nx, 1 / sampling)
    fft = {name: np.fft.rfft(getattr(wind, name), axis=0) for name in "UVW"}
    norm = sampling * Nx
    average = lambda a: a.mean(axis=(1, 2))
    return k, np.array(
        [
            average(np.abs(fft["U"]) ** 2) / norm,
            average(np.abs(fft["V"]) ** 2) / norm,
            average(np.abs(fft["W"]) ** 2) / norm,
            average(fft["U"] * np.conj(fft["W"])).real / norm,
        ]
    )


def spectra_validation():
    """Theoretical spectra and the running average of generated boxes' spectra.

    The periodogram is averaged in log-spaced wavenumber bins, so each box and
    each average is a smooth curve of `SPECTRA_BINS` points.
    """
    stencil = Stencil(**SPECTRA_PARAMS).build()
    edges = None
    per_box = []
    for seed in range(SPECTRA_BOXES):
        wind = stencil.turbulence(SPECTRA_AE, seed)
        k, spectra = _box_spectra(wind, SPECTRA_PARAMS["Lx"], SPECTRA_PARAMS["Nx"])
        k, spectra = k[1:], spectra[:, 1:] * k[1:]  # k * Phi, without k = 0
        if edges is None:
            edges = np.logspace(np.log10(k[0]), np.log10(k[-1]), SPECTRA_BINS + 1)
            which = np.clip(np.digitize(k, edges) - 1, 0, SPECTRA_BINS - 1)
            # The FFT grid is coarse at low k, so some log bins hold no sample.
            bins = [b for b in range(SPECTRA_BINS) if (which == b).any()]
            centres = np.array([np.exp(np.log(k[which == b]).mean()) for b in bins])
        per_box.append(
            np.array([[s[which == b].mean() for b in bins] for s in spectra])
        )
    per_box = np.array(per_box)  # (boxes, 4, bins)
    running_mean = np.cumsum(per_box, axis=0) / np.arange(1, SPECTRA_BOXES + 1)[:, None, None]

    k_theory = np.logspace(np.log10(centres[0]), np.log10(centres[-1]), 80)
    theory = np.array(
        mann_spectra(k_theory, SPECTRA_AE, SPECTRA_PARAMS["L"], SPECTRA_PARAMS["gamma"])
    ) * k_theory
    return {
        "k": centres,
        "running_mean": running_mean,  # (boxes averaged - 1, 4, bins)
        "k_theory": k_theory,
        "theory": theory,  # (4, n)
    }
