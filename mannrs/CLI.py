import click
from pathlib import Path
from time import perf_counter
from typing import Union

import toml
from rich import print
from .Diagnostics import BuildDiagnostics, TurbulenceDiagnostics
from .Stencil import Stencil


@click.command()
@click.option(
    "--parallel/--serial",
    default=True,
    help="Parallelize stencil and turbulence generation.",
    show_default=True,
)
@click.option(
    "--dryrun",
    is_flag=True,
    default=False,
    help="Evaluate input files without generating turbulence.",
    show_default=True,
)
@click.option(
    "--skip-existing",
    is_flag=True,
    default=False,
    help="Do not overwrite existing files.",
    show_default=True,
)
@click.option(
    "--benchmark",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional path to benchmarking output file",
)
@click.version_option(message="%(prog)s v%(version)s")
@click.argument("filename", type=click.Path(exists=True, path_type=Path))
def CLI(
    filename: Path,
    parallel: bool,
    dryrun: bool,
    skip_existing: bool,
    benchmark: Union[Path, None],
):
    """
    Mann.rs turbulence generator.
    Author: Jaime Liew <jaimeliew1@gmail.com>
    """

    sim = Stencil.from_toml(filename)

    if dryrun:
        print("[DRY RUN] Input file successfully read. Skipping turbulence generation.")
        print("Parsed simulation parameters:")
        print(sim)
        return

    if skip_existing and all(x.output.exists() for x in sim.turbulence_boxes):
        print("All turbulence boxes already exist. Skipping generation.")
        return

    if sim.constrained:
        print(
            f"Generating constrained stencil with {len(sim.constraint_spec.constraints)} constraints..."
        )
        print(sim.stencil_spec)
        print(sim.constraint_spec)
    else:
        print("Generating unconstrained stencil...")
        print(sim.stencil_spec)

    build_diag: Union[BuildDiagnostics, None] = None
    if benchmark:
        stencil, build_diag = sim.build_with_diagnostics(parallel=parallel)
    else:
        stencil = sim.build(parallel=parallel)

    if sim.constrained:
        print(f"Correlation matrix sparsity: {100*stencil.sparsity:.4f} %")
        print(f"Spectral compression: {100*stencil.spectral_compression:.4f} %")
    print(f"Stencil generated in {stencil.stencil_time:.4f} seconds.\n")

    turb_diags: list[TurbulenceDiagnostics] = []
    for i, turbbox in enumerate(sim.turbulence_boxes, start=1):
        print(f"Generating turbulence box {i}/{len(sim.turbulence_boxes)}...")
        print(f"Parameters: {turbbox}")
        if skip_existing and turbbox.output.exists():
            print(f"Output '{turbbox.output}' already exists. Skipping.")
            continue
        tstart = perf_counter()
        if benchmark:
            turb_diags.append(
                turbbox.generate_and_save_with_diagnostics(stencil, parallel=parallel)
            )
        else:
            turbbox.generate_and_save(stencil, parallel=parallel)

        elapsed = perf_counter() - tstart
        print(f"Turbulence box {i} generated in {elapsed:.4f} seconds.\n")

    if benchmark and build_diag is not None:
        payload = {
            "build": build_diag.model_dump(mode="json", exclude_none=True),
            "turbulence": [
                d.model_dump(mode="json", exclude_none=True) for d in turb_diags
            ],
        }
        with open(benchmark, "w") as f:
            toml.dump(payload, f)
