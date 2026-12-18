//! Python bindings. The extension keeps its established keyword names, which
//! are not snake_case (`L`, `Nx`, `K`), so naming lints are off for this module.
#![allow(non_snake_case)]

use crate::diagnostics::{BuildDiagnostics, TurbulenceDiagnostics};
use crate::numerics;
use crate::stencil;
use crate::tensors::*;
use crate::{ConstrainedStencil, Constraint, ConstraintOptions, Execution, Stencil, StencilConfig};
use ndarray::Array1;
use numpy::{
    Complex32, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, ToPyArray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Fields<'py> = (
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
);
type Spectra<'py> = (
    Bound<'py, PyArray3<Complex32>>,
    Bound<'py, PyArray3<Complex32>>,
    Bound<'py, PyArray3<Complex32>>,
);
type TensorGrids<'py> = (
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
);
type Axes<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);
type Spectra4<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);
type Impulses<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray3<Complex32>>,
    Bound<'py, PyArray3<Complex32>>,
    Bound<'py, PyArray3<Complex32>>,
    Bound<'py, PyArray3<Complex32>>,
);

fn parse_constraints(constraints: PyReadonlyArray2<'_, f32>) -> PyResult<Vec<Constraint>> {
    let rows = constraints.as_array();
    let columns = rows.ncols();
    if columns != 4 && columns != 7 {
        return Err(PyValueError::new_err(
            "constraints must have 4 columns [x, y, z, u] or 7 columns [x, y, z, cu, cv, cw, value]",
        ));
    }

    rows.rows()
        .into_iter()
        .map(|row| {
            let (direction, value) = if columns == 4 {
                ([1.0, 0.0, 0.0], row[3])
            } else {
                ([row[3], row[4], row[5]], row[6])
            };
            Constraint::new([row[0], row[1], row[2]], direction, value)
                .map_err(PyValueError::new_err)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn stencil_config(
    L: f32,
    gamma: f32,
    Lx: f32,
    Ly: f32,
    Lz: f32,
    Nx: usize,
    Ny: usize,
    Nz: usize,
    aperiodic_x: bool,
    aperiodic_y: bool,
    aperiodic_z: bool,
) -> StencilConfig {
    StencilConfig {
        length_scale: L,
        gamma,
        box_lengths: [Lx, Ly, Lz],
        grid_shape: [Nx, Ny, Nz],
        aperiodic_axes: [aperiodic_x, aperiodic_y, aperiodic_z],
    }
}

fn build_diagnostics_to_py<'py>(
    py: Python<'py>,
    diag: &BuildDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let timings = PyDict::new(py);
    timings.set_item("total_s", diag.timings.total_s)?;
    timings.set_item("spectral_stencil_s", diag.timings.spectral_stencil_s)?;
    timings.set_item("retained_spectrum_s", diag.timings.retained_spectrum_s)?;
    timings.set_item("phases_s", diag.timings.phases_s)?;
    timings.set_item("lag_tables_s", diag.timings.lag_tables_s)?;
    timings.set_item("matrix_assembly_s", diag.timings.matrix_assembly_s)?;
    timings.set_item("factorization_s", diag.timings.factorization_s)?;

    let constraints = match &diag.constraints {
        Some(c) => {
            let d = PyDict::new(py);
            d.set_item("n_observations", c.n_observations)?;
            d.set_item("n_on_grid", c.n_on_grid)?;
            d.set_item("n_off_grid", c.n_off_grid)?;
            d.set_item("n_snapped", c.n_snapped)?;
            d.set_item("max_snap_distance_grid", c.max_snap_distance_grid)?;
            d.set_item("n_direct", c.n_direct)?;
            d.set_item("n_fft", c.n_fft)?;
            d.set_item("use_fft", c.use_fft)?;
            d.set_item(
                "retained_spectrum_shape",
                (
                    c.retained_spectrum_shape[0],
                    c.retained_spectrum_shape[1],
                    c.retained_spectrum_shape[2],
                ),
            )?;
            d.set_item("spectral_compression_target", c.spectral_compression_target)?;
            d.set_item("spectral_compression", c.spectral_compression)?;
            d.set_item("solver", c.solver.as_str())?;
            d.set_item("corr_thres", c.correlation_threshold)?;
            d.set_item("sparsity", c.sparsity)?;
            d.set_item("refinement_iterations", c.refinement_iterations)?;
            Some(d)
        }
        None => None,
    };

    let out = PyDict::new(py);
    out.set_item("L", diag.length_scale)?;
    out.set_item("gamma", diag.gamma)?;
    out.set_item("sinc_thres", diag.sinc_threshold)?;
    out.set_item(
        "grid_shape",
        (diag.grid_shape[0], diag.grid_shape[1], diag.grid_shape[2]),
    )?;
    out.set_item(
        "extended_shape",
        (
            diag.extended_shape[0],
            diag.extended_shape[1],
            diag.extended_shape[2],
        ),
    )?;
    out.set_item(
        "box_lengths",
        (
            diag.box_lengths[0],
            diag.box_lengths[1],
            diag.box_lengths[2],
        ),
    )?;
    out.set_item("spacing", (diag.spacing[0], diag.spacing[1], diag.spacing[2]))?;
    out.set_item(
        "aperiodic_axes",
        (
            diag.aperiodic_axes[0],
            diag.aperiodic_axes[1],
            diag.aperiodic_axes[2],
        ),
    )?;
    out.set_item("parallel", diag.parallel)?;
    out.set_item("constrained", diag.constrained)?;
    out.set_item("total_spectral_modes", diag.total_spectral_modes)?;
    out.set_item("sinc_corrected_modes", diag.sinc_corrected_modes)?;
    out.set_item("timings", timings)?;
    out.set_item("constraints", constraints)?;
    Ok(out)
}

fn turbulence_diagnostics_to_py<'py>(
    py: Python<'py>,
    diag: TurbulenceDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let timings = PyDict::new(py);
    timings.set_item("total_s", diag.timings.total_s)?;
    timings.set_item("spectral_generation_s", diag.timings.spectral_generation_s)?;
    timings.set_item("residual_s", diag.timings.residual_s)?;
    timings.set_item("solve_s", diag.timings.solve_s)?;
    timings.set_item("inverse_fft_s", diag.timings.inverse_fft_s)?;

    let constraints = match diag.constraints {
        Some(c) => {
            let d = PyDict::new(py);
            d.set_item("refinement_iterations_used", c.refinement_iterations_used)?;
            d.set_item("stopped_early", c.stopped_early)?;
            d.set_item("initial_max_abs_error", c.initial_max_abs_error)?;
            d.set_item("max_abs_error", c.max_abs_error)?;
            d.set_item("rmse", c.rmse)?;
            d.set_item("error_history", c.error_history)?;
            d.set_item("errors", PyArray1::from_vec(py, c.errors))?;
            Some(d)
        }
        None => None,
    };

    let out = PyDict::new(py);
    out.set_item("ae", diag.ae)?;
    out.set_item("seed", diag.seed)?;
    out.set_item("parallel", diag.parallel)?;
    out.set_item("constrained", diag.constrained)?;
    out.set_item("timings", timings)?;
    out.set_item("constraints", constraints)?;
    Ok(out)
}

#[pyclass]
struct RustStencil {
    stencil: Stencil,
    execution: Execution,
}

#[pyclass]
struct RustConstrainedStencil {
    stencil: ConstrainedStencil,
}

#[pymethods]
impl RustStencil {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn __new__(
        L: f32,
        gamma: f32,
        Lx: f32,
        Ly: f32,
        Lz: f32,
        Nx: usize,
        Ny: usize,
        Nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        parallel: bool,
        sinc_thres: f32,
    ) -> PyResult<Self> {
        let execution = Execution::from(parallel);
        let config = stencil_config(
            L,
            gamma,
            Lx,
            Ly,
            Lz,
            Nx,
            Ny,
            Nz,
            aperiodic_x,
            aperiodic_y,
            aperiodic_z,
        );
        Ok(RustStencil {
            stencil: Stencil::try_new(config, sinc_thres, execution)
                .map_err(PyValueError::new_err)?,
            execution,
        })
    }
    fn constrain<'py>(
        &self,
        _py: Python<'py>,
        constraints: PyReadonlyArray2<'py, f32>,
        corr_thres: f32,
        spectral_compression_target: f64,
        refinement_iterations: usize,
    ) -> PyResult<RustConstrainedStencil> {
        let constraints = parse_constraints(constraints)?;
        let stencil = ConstrainedStencil::try_new(
            self.stencil.clone(),
            constraints,
            ConstraintOptions {
                correlation_threshold: corr_thres,
                spectral_compression_target,
                refinement_iterations,
            },
            self.execution,
        )
        .map_err(PyValueError::new_err)?;
        Ok(RustConstrainedStencil { stencil })
    }
    fn turbulence<'py>(&self, py: Python<'py>, ae: f32, seed: u64, parallel: bool) -> Fields<'py> {
        let (U_f, V_f, W_f) = self.stencil.generate_turbulence(ae, seed, parallel.into());

        (U_f.to_pyarray(py), V_f.to_pyarray(py), W_f.to_pyarray(py))
    }

    fn turbulence_with_diagnostics<'py>(
        &self,
        py: Python<'py>,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> PyResult<(Fields<'py>, Bound<'py, PyDict>)> {
        let ((U_f, V_f, W_f), diag) = self
            .stencil
            .generate_turbulence_with_diagnostics(ae, seed, parallel.into());
        let fields = (U_f.to_pyarray(py), V_f.to_pyarray(py), W_f.to_pyarray(py));
        Ok((fields, turbulence_diagnostics_to_py(py, diag)?))
    }

    fn build_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        build_diagnostics_to_py(py, self.stencil.build_diagnostics())
    }

    fn get_axes<'py>(&self, py: Python<'py>) -> Axes<'py> {
        let (x, y, z) = self.stencil.config().axes();

        (x.to_pyarray(py), y.to_pyarray(py), z.to_pyarray(py))
    }
    fn partial_turbulence<'py>(
        &self,
        py: Python<'py>,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> Spectra<'py> {
        let (U_f, V_f, W_f) = self
            .stencil
            .generate_velocity_spectra(ae, seed, parallel.into());

        (U_f.to_pyarray(py), V_f.to_pyarray(py), W_f.to_pyarray(py))
    }

    fn spectral_component_grids<'py>(&self, py: Python<'py>) -> TensorGrids<'py> {
        let (Ruu_f, Rvv_f, Rww_f, Ruw_f) = &self.stencil.spectral_component_grids(self.execution);

        (
            Ruu_f.to_pyarray(py),
            Rvv_f.to_pyarray(py),
            Rww_f.to_pyarray(py),
            Ruw_f.to_pyarray(py),
        )
    }

    fn correlation_grids<'py>(&self, py: Python<'py>) -> TensorGrids<'py> {
        let (Ruu, Rvv, Rww, Ruw) = &self.stencil.correlation_grids(self.execution);

        (
            Ruu.to_pyarray(py),
            Rvv.to_pyarray(py),
            Rww.to_pyarray(py),
            Ruw.to_pyarray(py),
        )
    }
    fn spectral_impulses<'py>(&self, py: Python<'py>) -> Impulses<'py> {
        let (imp_uu, imp_vv, imp_ww, imp_uw) = &self.stencil.spectral_impulses(self.execution);

        (
            imp_uu.kx.to_pyarray(py),
            imp_uu.ky.to_pyarray(py),
            imp_uu.kz.to_pyarray(py),
            imp_uu.impulse.to_pyarray(py),
            imp_vv.impulse.to_pyarray(py),
            imp_ww.impulse.to_pyarray(py),
            imp_uw.impulse.to_pyarray(py),
        )
    }
}

#[pymethods]
impl RustConstrainedStencil {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn __new__<'py>(
        L: f32,
        gamma: f32,
        Lx: f32,
        Ly: f32,
        Lz: f32,
        Nx: usize,
        Ny: usize,
        Nz: usize,
        aperiodic_x: bool,
        aperiodic_y: bool,
        aperiodic_z: bool,
        constraints: PyReadonlyArray2<'py, f32>,
        parallel: bool,
        corr_thres: f32,
        spectral_compression_target: f64,
        refinement_iterations: usize,
        sinc_thres: f32,
    ) -> PyResult<Self> {
        let constraints = parse_constraints(constraints)?;
        let execution = Execution::from(parallel);
        let config = stencil_config(
            L,
            gamma,
            Lx,
            Ly,
            Lz,
            Nx,
            Ny,
            Nz,
            aperiodic_x,
            aperiodic_y,
            aperiodic_z,
        );
        let stencil = Stencil::try_new(config, sinc_thres, execution)
            .and_then(|stencil| {
                ConstrainedStencil::try_new(
                    stencil,
                    constraints,
                    ConstraintOptions {
                        correlation_threshold: corr_thres,
                        spectral_compression_target,
                        refinement_iterations,
                    },
                    execution,
                )
            })
            .map_err(PyValueError::new_err)?;
        Ok(RustConstrainedStencil { stencil })
    }

    fn turbulence<'py>(&self, py: Python<'py>, ae: f32, seed: u64, parallel: bool) -> Fields<'py> {
        let (U, V, W) = self.stencil.generate_turbulence(ae, seed, parallel.into());
        (U.to_pyarray(py), V.to_pyarray(py), W.to_pyarray(py))
    }

    fn turbulence_with_diagnostics<'py>(
        &self,
        py: Python<'py>,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> PyResult<(Fields<'py>, Bound<'py, PyDict>)> {
        let ((U, V, W), diag) = self
            .stencil
            .generate_turbulence_with_diagnostics(ae, seed, parallel.into());
        let fields = (U.to_pyarray(py), V.to_pyarray(py), W.to_pyarray(py));
        Ok((fields, turbulence_diagnostics_to_py(py, diag)?))
    }

    fn build_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        build_diagnostics_to_py(py, self.stencil.build_diagnostics())
    }

    fn get_axes<'py>(&self, py: Python<'py>) -> Axes<'py> {
        let (x, y, z) = self.stencil.stencil.config().axes();
        (x.to_pyarray(py), y.to_pyarray(py), z.to_pyarray(py))
    }

    fn sparsity(&self) -> f64 {
        self.stencil.sparsity
    }

    fn spectral_compression(&self) -> f64 {
        self.stencil.spectral_compression
    }
}

#[pymodule]
pub(crate) fn mannrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustStencil>()?;
    m.add_class::<RustConstrainedStencil>()?;

    #[pyfn(m)]
    fn freq_components_f32<'py>(
        py: Python<'py>,
        Nx: usize,
        Ny: usize,
        Nz: usize,
        Lx: f32,
        Ly: f32,
        Lz: f32,
    ) -> Axes<'py> {
        let (f_x, f_y, f_z): (Array1<f32>, Array1<f32>, Array1<f32>) =
            stencil::freq_components([Lx, Ly, Lz], [Nx, Ny, Nz]);
        (f_x.to_pyarray(py), f_y.to_pyarray(py), f_z.to_pyarray(py))
    }

    #[pyfn(m)]
    fn isotropic_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
    ) -> Bound<'py, PyArray2<f32>> {
        IsotropicTensor::new(ae, L)
            .tensor(K.as_slice().unwrap())
            .to_pyarray(py)
    }

    #[pyfn(m)]
    fn isotropic_sqrt_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
    ) -> Bound<'py, PyArray2<f32>> {
        IsotropicTensor::new(ae, L)
            .decomp(K.as_slice().unwrap())
            .to_pyarray(py)
    }
    #[pyfn(m)]
    fn sheared_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
        gamma: f32,
    ) -> Bound<'py, PyArray2<f32>> {
        MannTensor::new(ae, L, gamma)
            .tensor(K.as_slice().unwrap())
            .to_pyarray(py)
    }

    #[pyfn(m)]
    fn sheared_sqrt_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
        gamma: f32,
    ) -> Bound<'py, PyArray2<f32>> {
        MannTensor::new(ae, L, gamma)
            .decomp(K.as_slice().unwrap())
            .to_pyarray(py)
    }
    #[pyfn(m)]
    #[allow(clippy::too_many_arguments)]
    fn sheared_sinc_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
        gamma: f32,
        Ly: f32,
        Lz: f32,
        tol: f32,
        min_depth: u64,
    ) -> Bound<'py, PyArray2<f32>> {
        SincCorrectedMannTensor::new(ae, L, gamma, Ly, Lz, tol, min_depth)
            .tensor(K.as_slice().unwrap())
            .to_pyarray(py)
    }
    #[pyfn(m)]
    #[allow(clippy::too_many_arguments)]
    fn sheared_sinc_info_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
        gamma: f32,
        Ly: f32,
        Lz: f32,
        tol: f32,
        min_depth: u64,
    ) -> (Bound<'py, PyArray2<f32>>, u64) {
        let (out, neval) = SincCorrectedMannTensor::new(ae, L, gamma, Ly, Lz, tol, min_depth)
            .tensor_info(K.as_slice().unwrap());

        (out.to_pyarray(py), neval)
    }

    #[pyfn(m)]
    #[allow(clippy::too_many_arguments)]
    fn sheared_sinc_sqrt_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
        gamma: f32,
        Ly: f32,
        Lz: f32,
        tol: f32,
        min_depth: u64,
    ) -> Bound<'py, PyArray2<f32>> {
        SincCorrectedMannTensor::new(ae, L, gamma, Ly, Lz, tol, min_depth)
            .decomp(K.as_slice().unwrap())
            .to_pyarray(py)
    }

    #[pyfn(m)]
    fn distance_matrix<'py>(
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f32>,
    ) -> Bound<'py, PyArray2<f32>> {
        numerics::distance_matrix(&x.as_array().to_owned()).to_pyarray(py)
    }

    #[pyfn(m)]
    fn mann_spectra<'py>(
        py: Python<'py>,
        kx: PyReadonlyArray1<'py, f32>,
        ae: f32,
        l: f32,
        gamma: f32,
    ) -> Spectra4<'py> {
        let kx = kx.as_array().to_owned();
        let (uu, vv, ww, uw) = crate::mann_spectra(&kx, ae, l, gamma);
        (
            uu.to_pyarray(py),
            vv.to_pyarray(py),
            ww.to_pyarray(py),
            uw.to_pyarray(py),
        )
    }
    Ok(())
}
