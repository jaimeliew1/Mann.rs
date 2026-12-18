"""
Generate the interactive figures used by the documentation.

Each figure is an Altair chart saved as a Vega-Lite JSON spec in
``docs/assets/charts/``. Pages embed a spec with

    <div class="vega-chart" data-spec="assets/charts/<name>.vl.json"></div>

and ``docs/javascripts/vega-charts.js`` renders it in the browser, so the
published site stays fully static. The Vega JavaScript libraries are written to
``docs/javascripts/vendor/`` (not committed) from ``vl-convert-python``, which
guarantees they match the Vega-Lite version of the specs.

Run (before ``zensical build`` or ``zensical serve``):
    python scripts/build_docs_figures.py
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import vl_convert as vlc

import mannrs

ROOT = Path(__file__).resolve().parents[1]
CHART_DIR = ROOT / "docs" / "assets" / "charts"
VENDOR_DIR = ROOT / "docs" / "javascripts" / "vendor"

COMPONENTS = ["UU", "VV", "WW", "UW"]


def mann_spectra_chart(
    gammas=tuple(np.arange(0.0, 5.01, 0.5)),
    length_scales=tuple(np.arange(10.0, 70.01, 5.0)),
    ae=1.0,
    n_k=40,
) -> alt.Chart:
    """One-point Mann spectra with sliders for the anisotropy and length scale.

    All parameter combinations are computed here and embedded in the spec, so
    the chart reacts instantly without any code running in the browser. The
    axes cover the range of all combinations, so they stay fixed while the
    sliders move.
    """
    gammas = [float(g) for g in gammas]
    length_scales = [float(L) for L in length_scales]
    ks = np.logspace(-4, 1, n_k)
    rows = []
    for L in length_scales:
        for gamma in gammas:
            spectra = mannrs.mann_spectra(ks, ae, L, gamma)
            if not all(np.isfinite(s).all() for s in spectra):
                raise ValueError(f"mann_spectra is not finite for L={L}, gamma={gamma}")
            for i, k in enumerate(ks):
                rows.append(
                    {
                        "L": L,
                        "gamma": gamma,
                        "k1": float(f"{k:.3g}"),
                        **{
                            name: float(f"{k * s[i]:.3g}")
                            for name, s in zip(COMPONENTS, spectra)
                        },
                    }
                )

    values = np.array([[row[name] for name in COMPONENTS] for row in rows])
    y_domain = [float(np.floor(values.min() * 2) / 2), float(np.ceil(values.max() * 2) / 2)]
    x_domain = [float(ks[0]), float(ks[-1])]

    gamma_param = alt.param(
        name="gamma_sel",
        value=3.5,
        bind=alt.binding_range(
            min=gammas[0], max=gammas[-1], step=gammas[1] - gammas[0],
            name="Γ (anisotropy) ",
        ),
    )
    length_param = alt.param(
        name="L_sel",
        value=30.0,
        bind=alt.binding_range(
            min=length_scales[0], max=length_scales[-1],
            step=length_scales[1] - length_scales[0], name="L (m) ",
        ),
    )
    component = alt.selection_point(fields=["component"], bind="legend")

    return (
        alt.Chart(alt.Data(values=rows))
        .transform_filter(
            (alt.datum.gamma == gamma_param) & (alt.datum.L == length_param)
        )
        .transform_fold(COMPONENTS, as_=["component", "k1_phi"])
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(
                "k1:Q",
                scale=alt.Scale(type="log", domain=x_domain, nice=False),
                axis=alt.Axis(grid=False),
                title="Wavenumber k₁ [rad/m]",
            ),
            y=alt.Y(
                "k1_phi:Q",
                scale=alt.Scale(domain=y_domain, nice=False),
                title="k₁ Φ(k₁) [m²/s²]",
            ),
            color=alt.Color(
                "component:N",
                sort=COMPONENTS,
                scale=alt.Scale(domain=COMPONENTS),
                legend=alt.Legend(orient="bottom", direction="horizontal"),
                title=None,
            ),
            opacity=alt.when(component).then(alt.value(1.0)).otherwise(alt.value(0.15)),
            tooltip=[
                alt.Tooltip("component:N", title="Component"),
                alt.Tooltip("k1:Q", title="k₁ [rad/m]", format=".3g"),
                alt.Tooltip("k1_phi:Q", title="k₁ Φ", format=".3g"),
            ],
        )
        .add_params(gamma_param, length_param, component)
        .properties(width="container", height=360)
    )


import figure_data

COMPONENT_COLORS = alt.Scale(domain=COMPONENTS)


def _plane_viewer(
    x, y, z, u, *, label, scheme, reverse, vmax, size, slider_name, value, decimals
) -> alt.Chart:
    """A y-z plane of `u` (shape (len(x), len(y), len(z))) with a slider over x.

    Each row of the embedded data holds the values of one (x, y) column as an
    array, which is expanded in the browser. That avoids repeating the field
    names for every cell and keeps the spec small.
    """
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    dy, dz, dx = y[1] - y[0], z[1] - z[0], x[1] - x[0]
    rows = [
        {"x": float(xi), "y": float(yj), "u": [round(float(v), decimals) for v in u[i, j]]}
        for i, xi in enumerate(x)
        for j, yj in enumerate(y)
    ]
    x_param = alt.param(
        name="x_sel",
        value=float(value),
        bind=alt.binding_range(
            min=float(x[0]), max=float(x[-1]), step=float(dx), name=slider_name
        ),
    )
    y_axis = alt.Scale(domain=[0, float(y[-1] + dy)], nice=False)
    z_axis = alt.Scale(domain=[0, float(z[-1] + dz)], nice=False)
    # An explicit extent gives the last grid cell its own bin; otherwise Vega
    # folds values equal to the maximum into the previous bin.
    y_bin = alt.Bin(step=float(dy), extent=[0, float(y[-1] + dy)])
    z_bin = alt.Bin(step=float(dz), extent=[0, float(z[-1] + dz)])
    color = alt.Color(
        "mean(u):Q",
        scale=alt.Scale(scheme=scheme, reverse=reverse, domain=[-vmax, vmax]),
        legend=alt.Legend(
            title=label, type="gradient", orient="right", gradientLength=size
        ),
    )
    return (
        alt.Chart(alt.Data(values=rows))
        .transform_filter(alt.datum.x == x_param)
        .transform_flatten(["u"])
        .transform_window(iz="row_number()", groupby=["x", "y"])
        .transform_calculate(z=f"(datum.iz - 1) * {float(dz)}")
        .mark_rect()
        .encode(
            x=alt.X(
                "y:Q", bin=y_bin, scale=y_axis, title="y [m]",
                axis=alt.Axis(values=[float(v) for v in np.linspace(0, y[-1] + dy, 5)]),
            ),
            y=alt.Y(
                "z:Q", bin=z_bin, scale=z_axis, title="z [m]",
                axis=alt.Axis(values=[float(v) for v in np.linspace(0, z[-1] + dz, 5)]),
            ),
            color=color,
            tooltip=[
                alt.Tooltip("y:Q", bin=y_bin, title="y [m]"),
                alt.Tooltip("z:Q", bin=z_bin, title="z [m]"),
                alt.Tooltip("mean(u):Q", format=".2f", title=f"{label}"),
            ],
        )
        .add_params(x_param)
        .properties(width=size, height=size)
    )


def box_explorer_chart() -> alt.Chart:
    """Fly through a turbulence box: U on a y-z plane, with a slider over x."""
    wind = figure_data.turbulence_box()
    vmax = float(np.ceil(np.abs(wind.U).max()))
    return _plane_viewer(
        wind.x, wind.y, wind.z, wind.U,
        label="U [m/s]", scheme="redblue", reverse=True, vmax=vmax, size=360,
        slider_name="x position (m) ", value=wind.x[len(wind.x) // 2], decimals=2,
    )


def image_in_the_wind_chart() -> alt.Chart:
    """The Mona Lisa is constrained on one plane, and fades out from it."""
    data = figure_data.image_in_the_wind()
    vmax = float(np.ceil(np.abs(data["u"]).max()))
    return _plane_viewer(
        data["x"], data["y"], data["z"], data["u"],
        label="U [m/s]", scheme="greys", reverse=True, vmax=vmax, size=384,
        slider_name="x position (m) ", value=figure_data.IMAGE_X, decimals=1,
    )


def constraint_line_chart() -> alt.Chart:
    """Boxes that follow the constraints, and differ everywhere else."""
    data = figure_data.constraint_line()
    seeds = list(figure_data.LINE_SEEDS)
    lines = [
        {"seed": seed, "x": round(float(x), 2), "u": round(float(u), 3)}
        for seed, row in zip(seeds, data["u"])
        for x, u in zip(data["x"], row)
    ]
    points = [
        {"x": float(x), "u": round(float(u), 3)}
        for x, u in zip(data["x_constraint"], data["u_constraint"])
    ]
    seed_param = alt.param(
        name="seed_sel",
        value=seeds[0],
        bind=alt.binding_range(min=seeds[0], max=seeds[-1], step=1, name="seed "),
    )
    lim = float(np.ceil(np.abs(data["u"]).max()))
    x_scale = alt.Scale(domain=[0, figure_data.LINE_PARAMS["Lx"]], nice=False)
    y_scale = alt.Scale(domain=[-lim, lim], nice=False)
    chosen = alt.datum.seed == seed_param

    box = (
        alt.Chart(alt.Data(values=lines))
        .mark_line()
        .encode(
            x=alt.X("x:Q", scale=x_scale, title="x [m]"),
            y=alt.Y("u:Q", scale=y_scale, title="U along the centreline [m/s]"),
            detail="seed:N",
            color=alt.when(chosen).then(alt.value("#d9480f")).otherwise(alt.value("#888")),
            opacity=alt.when(chosen).then(alt.value(1.0)).otherwise(alt.value(0.25)),
            strokeWidth=alt.when(chosen).then(alt.value(2.2)).otherwise(alt.value(1.0)),
        )
        .add_params(seed_param)
    )
    hover = (
        alt.Chart(alt.Data(values=lines))
        .transform_filter(chosen)
        .mark_point(opacity=0, size=60)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("u:Q", scale=y_scale),
            tooltip=[
                alt.Tooltip("seed:N", title="seed"),
                alt.Tooltip("x:Q", format=".0f", title="x [m]"),
                alt.Tooltip("u:Q", format=".2f", title="U [m/s]"),
            ],
        )
    )
    constraints = (
        alt.Chart(alt.Data(values=points))
        .mark_point(filled=True, color="black", size=55)
        .encode(
            x=alt.X("x:Q", scale=x_scale),
            y=alt.Y("u:Q", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".0f", title="constraint x [m]"),
                alt.Tooltip("u:Q", format=".2f", title="constraint U [m/s]"),
            ],
        )
    )
    return alt.layer(box, hover, constraints).properties(width="container", height=340)


def spectra_validation_chart() -> alt.Chart:
    """Generated boxes converge to the theoretical spectra as more are averaged."""
    data = figure_data.spectra_validation()
    n_boxes = data["running_mean"].shape[0]

    def sig(x):
        return float(f"{x:.3g}")

    measured = [
        {"boxes": n + 1, "component": name, "k1": sig(k), "k1_phi": sig(v)}
        for n in range(n_boxes)
        for name, spectrum in zip(COMPONENTS, data["running_mean"][n])
        for k, v in zip(data["k"], spectrum)
    ]
    theory = [
        {"component": name, "k1": sig(k), "k1_phi": sig(v)}
        for name, spectrum in zip(COMPONENTS, data["theory"])
        for k, v in zip(data["k_theory"], spectrum)
    ]

    boxes_param = alt.param(
        name="boxes_sel",
        value=n_boxes,
        bind=alt.binding_range(
            min=1, max=n_boxes, step=1, name="boxes averaged "
        ),
    )
    component = alt.selection_point(fields=["component"], bind="legend")
    lo = float(np.floor(min(data["running_mean"].min(), data["theory"].min()) * 4) / 4)
    hi = float(np.ceil(max(data["running_mean"].max(), data["theory"].max()) * 4) / 4)
    k_all = np.concatenate([data["k"], data["k_theory"]])
    x = alt.X(
        "k1:Q",
        scale=alt.Scale(type="log", domain=[sig(k_all.min()), sig(k_all.max())], nice=False),
        axis=alt.Axis(grid=False),
        title="Wavenumber k₁ [rad/m]",
    )
    y = alt.Y(
        "k1_phi:Q", scale=alt.Scale(domain=[lo, hi], nice=False), title="k₁ Φ(k₁) [m²/s²]"
    )
    color = alt.Color(
        "component:N", sort=COMPONENTS, scale=COMPONENT_COLORS,
        legend=alt.Legend(orient="bottom", direction="horizontal"), title=None,
    )
    opacity = alt.when(component).then(alt.value(1.0)).otherwise(alt.value(0.15))

    box_lines = (
        alt.Chart(alt.Data(values=measured))
        .transform_filter(alt.datum.boxes == boxes_param)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=18))
        .encode(
            x=x, y=y, color=color, opacity=opacity,
            tooltip=[
                alt.Tooltip("component:N", title="Component (generated boxes)"),
                alt.Tooltip("k1:Q", format=".3g", title="k₁ [rad/m]"),
                alt.Tooltip("k1_phi:Q", format=".3g", title="k₁ Φ"),
            ],
        )
        .add_params(boxes_param, component)
    )
    theory_lines = (
        alt.Chart(alt.Data(values=theory))
        .mark_line(strokeDash=[5, 4], strokeWidth=1.5)
        .encode(
            x=x, y=y, color=color, opacity=opacity,
            tooltip=[
                alt.Tooltip("component:N", title="Component (theory)"),
                alt.Tooltip("k1:Q", format=".3g", title="k₁ [rad/m]"),
                alt.Tooltip("k1_phi:Q", format=".3g", title="k₁ Φ"),
            ],
        )
    )
    return alt.layer(box_lines, theory_lines).properties(width="container", height=360)


FIGURES = {
    "mann_spectra": mann_spectra_chart,
    "box_explorer": box_explorer_chart,
    "constraint_line": constraint_line_chart,
    "image_in_the_wind": image_in_the_wind_chart,
    "spectra_validation": spectra_validation_chart,
}


def write_vega_bundle() -> Path:
    vl_version = ".".join(alt.SCHEMA_VERSION.lstrip("v").split(".")[:2])
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    path = VENDOR_DIR / "vega-bundle.js"
    path.write_text(vlc.javascript_bundle(vl_version=vl_version), encoding="utf-8")
    return path


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in FIGURES.items():
        path = CHART_DIR / f"{name}.vl.json"
        spec = build().to_dict()
        path.write_text(json.dumps(spec, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")
    print(f"wrote {write_vega_bundle().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
