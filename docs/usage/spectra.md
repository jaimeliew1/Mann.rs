# Mann spectra

`mannrs.mann_spectra` evaluates the one-point Mann spectra for a range of
streamwise wavenumbers $k_1$. They are the target that generated turbulence
boxes reproduce. The advanced examples
[`a01_mann_spectra.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/advanced/a01_mann_spectra.py)
(plot the spectra with Matplotlib) and
[`a02_box_spectra_validation.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/advanced/a02_box_spectra_validation.py)
(compare generated boxes against the theory) are listed on the
[examples](examples.md) page.

```python
import numpy as np
from mannrs import mann_spectra

k1 = np.logspace(-4, 1, 60)  # rad/m
UU, VV, WW, UW = mann_spectra(k1, ae=1.0, L=29.4, gamma=3.9)
```

The chart below is interactive: drag the sliders to change the length scale $L$
(10 to 70 m, steps of 5 m) and the anisotropy parameter $\Gamma$ (0 to 5, steps
of 0.5). Click a legend entry to highlight a component and hover for values.
The axes stay fixed so changes between settings are easy to compare. The spectra
scale linearly with `ae`, so the chart uses `ae = 1`.

<div class="vega-chart" data-spec="assets/charts/mann_spectra.vl.json"></div>

!!! note "How this chart is made"
    The chart is an [Altair](https://altair-viz.github.io/) figure produced by
    [`scripts/build_docs_figures.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/scripts/build_docs_figures.py)
    that calls `mann_spectra` for every slider combination and embeds the
    results in a Vega-Lite spec. The published site is fully static; the
    sliders only select from the embedded data in your browser, so they move in
    discrete steps and nothing is computed live.
