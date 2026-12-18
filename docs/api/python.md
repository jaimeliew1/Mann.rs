# Python API Reference

## Stencil

::: mannrs.Stencil.Stencil
    options:
      members:
        - from_toml
        - constrain
        - build
        - build_with_diagnostics


::: mannrs.Stencil.StencilInstance
    options:
      members:
        - turbulence
        - turbulence_with_diagnostics
        - get_axes
        - spectral_compression
        - stencil_time
      show_root_heading: true
      heading_level: 3


## Diagnostics

::: mannrs.Diagnostics.BuildDiagnostics
    options:
      show_root_heading: true
      heading_level: 3

::: mannrs.Diagnostics.BuildTimings
    options:
      show_root_heading: true
      heading_level: 3

::: mannrs.Diagnostics.ConstraintBuildDiagnostics
    options:
      show_root_heading: true
      heading_level: 3

::: mannrs.Diagnostics.TurbulenceDiagnostics
    options:
      show_root_heading: true
      heading_level: 3

::: mannrs.Diagnostics.TurbulenceTimings
    options:
      show_root_heading: true
      heading_level: 3

::: mannrs.Diagnostics.ConstraintTurbulenceDiagnostics
    options:
      show_root_heading: true
      heading_level: 3



## Constraint

::: mannrs.Stencil.Constraint
    options:
      members:
        - velocity
        - los
        - los_direction
      show_root_heading: true
      heading_level: 3

## Windfield

::: mannrs.Windfield.Windfield
    options:
      members:
        - U
        - V
        - W
        - x
        - y
        - z
        - translate
        - velocity_offset
        - write
        - to_HAWC2
        - to_npz
        - to_netCDF
      show_root_heading: true
      heading_level: 3

## Mann spectra

::: mannrs.Spectra.mann_spectra
    options:
      show_root_heading: true
      heading_level: 3