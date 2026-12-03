use crate::utilities;
use crate::Tensors::*;
use crate::{ConstrainedStencil, Stencil, WindConstraint};
use ndarray::{Array1, Array3};
use numpy::{
    Complex32, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, ToPyArray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn parse_wind_constraints(constraints: PyReadonlyArray2<'_, f32>) -> PyResult<Vec<WindConstraint>> {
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
            let constraint = if columns == 4 {
                WindConstraint {
                    x: row[0],
                    y: row[1],
                    z: row[2],
                    coefficients: [1.0, 0.0, 0.0],
                    value: row[3],
                }
            } else {
                WindConstraint {
                    x: row[0],
                    y: row[1],
                    z: row[2],
                    coefficients: [row[3], row[4], row[5]],
                    value: row[6],
                }
            };
            if ![constraint.x, constraint.y, constraint.z, constraint.value]
                .iter()
                .all(|value| value.is_finite())
                || !constraint
                    .coefficients
                    .iter()
                    .all(|value| value.is_finite())
            {
                return Err(PyValueError::new_err(
                    "constraint coordinates, coefficients, and values must be finite",
                ));
            }
            if constraint.coefficients.iter().all(|&value| value == 0.0) {
                return Err(PyValueError::new_err(
                    "each constraint must have at least one nonzero coefficient",
                ));
            }
            Ok(constraint)
        })
        .collect()
}

#[pyclass]
struct RustStencil {
    stencil: Stencil,
}

#[pyclass]
struct RustConstrainedStencil {
    stencil: ConstrainedStencil,
}

#[pymethods]
impl RustStencil {
    #[new]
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
    ) -> Self {
        RustStencil {
            stencil: Stencil::from_params(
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
                sinc_thres,
                parallel,
            ),
        }
    }
    fn constrain<'py>(
        &self,
        _py: Python<'py>,
        constraints: PyReadonlyArray2<'py, f32>,
        corr_thres: f32,
        spectral_compression_target: f64,
    ) -> PyResult<RustConstrainedStencil> {
        let constraints_new = parse_wind_constraints(constraints)?;
        let stencil = ConstrainedStencil::try_new_with_observations(
            self.stencil.clone(),
            constraints_new,
            corr_thres,
            spectral_compression_target,
        )
        .map_err(PyValueError::new_err)?;
        Ok(RustConstrainedStencil { stencil })
    }
    fn turbulence<'py>(
        &self,
        py: Python<'py>,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> (
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
    ) {
        let (U_f, V_f, W_f): (Array3<f32>, Array3<f32>, Array3<f32>) =
            self.stencil.turbulate(ae, seed, parallel);

        (U_f.to_pyarray(py), V_f.to_pyarray(py), W_f.to_pyarray(py))
    }

    fn get_axes<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
    ) {
        let (x, y, z) = self.stencil.p.get_axes();

        (x.to_pyarray(py), y.to_pyarray(py), z.to_pyarray(py))
    }
    fn partial_turbulence<'py>(
        &self,
        py: Python<'py>,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> (
        Bound<'py, PyArray3<Complex32>>,
        Bound<'py, PyArray3<Complex32>>,
        Bound<'py, PyArray3<Complex32>>,
    ) {
        let (U_f, V_f, W_f): (Array3<Complex32>, Array3<Complex32>, Array3<Complex32>) =
            self.stencil.partial_turbulate(ae, seed, parallel);

        (U_f.to_pyarray(py), V_f.to_pyarray(py), W_f.to_pyarray(py))
    }

    fn spectral_component_grids<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
    ) {
        let (Ruu_f, Rvv_f, Rww_f, Ruw_f) = &self.stencil.spectral_component_grids();

        (
            Ruu_f.to_pyarray(py),
            Rvv_f.to_pyarray(py),
            Rww_f.to_pyarray(py),
            Ruw_f.to_pyarray(py),
        )
    }

    fn correlation_grids<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
    ) {
        let (Ruu, Rvv, Rww, Ruw) = &self.stencil.correlation_grids();

        (
            Ruu.to_pyarray(py),
            Rvv.to_pyarray(py),
            Rww.to_pyarray(py),
            Ruw.to_pyarray(py),
        )
    }
    fn spectral_impulses<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray3<numpy::Complex32>>,
        Bound<'py, PyArray3<numpy::Complex32>>,
        Bound<'py, PyArray3<numpy::Complex32>>,
        Bound<'py, PyArray3<numpy::Complex32>>,
    ) {
        let (imp_uu, imp_vv, imp_ww, imp_uw) = &self.stencil.spectral_impulses();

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
    fn __new__<'py>(
        // py: Python<'py>,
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
        sinc_thres: f32,
    ) -> PyResult<Self> {
        let constraints_new = parse_wind_constraints(constraints)?;
        let stencil = ConstrainedStencil::try_new_with_observations(
            Stencil::from_params(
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
                sinc_thres,
                parallel,
            ),
            constraints_new,
            corr_thres,
            spectral_compression_target,
        )
        .map_err(PyValueError::new_err)?;
        Ok(RustConstrainedStencil { stencil })
    }

    fn turbulence<'py>(
        &self,
        py: Python<'py>,
        ae: f32,
        seed: u64,
        parallel: bool,
    ) -> (
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
    ) {
        let (U, V, W) = self.stencil.turbulate(ae, seed, parallel);
        (U.to_pyarray(py), V.to_pyarray(py), W.to_pyarray(py))
    }

    fn get_axes<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
    ) {
        let (x, y, z) = self.stencil.stencil.p.get_axes();
        (x.to_pyarray(py), y.to_pyarray(py), z.to_pyarray(py))
    }

    fn sparsity<'py>(&self) -> f64 {
        self.stencil.sparsity
    }

    fn spectral_compression<'py>(&self) -> f64 {
        self.stencil.spectral_compression
    }
}

#[pymodule]
pub fn mannrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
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
    ) -> (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
    ) {
        let (f_x, f_y, f_z): (Array1<f32>, Array1<f32>, Array1<f32>) =
            utilities::freq_components(Lx, Ly, Lz, Nx, Ny, Nz);
        (f_x.to_pyarray(py), f_y.to_pyarray(py), f_z.to_pyarray(py))
    }

    #[pyfn(m)]
    fn isotropic_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
    ) -> Bound<'py, PyArray2<f32>> {
        Isotropic::from_params(ae, L)
            .tensor(&K.as_slice().unwrap())
            .to_pyarray(py)
    }

    #[pyfn(m)]
    fn isotropic_sqrt_f32<'py>(
        py: Python<'py>,
        K: PyReadonlyArray1<'py, f32>,
        ae: f32,
        L: f32,
    ) -> Bound<'py, PyArray2<f32>> {
        Isotropic::from_params(ae, L)
            .decomp(&K.as_slice().unwrap())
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
        Sheared::from_params(ae, L, gamma)
            .tensor(&K.as_slice().unwrap())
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
        Sheared::from_params(ae, L, gamma)
            .decomp(&K.as_slice().unwrap())
            .to_pyarray(py)
    }
    #[pyfn(m)]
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
        ShearedSinc::from_params(ae, L, gamma, Ly, Lz, tol, min_depth)
            .tensor(&K.as_slice().unwrap())
            .to_pyarray(py)
    }
    #[pyfn(m)]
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
        let (out, neval) = ShearedSinc::from_params(ae, L, gamma, Ly, Lz, tol, min_depth)
            .tensor_info(&K.as_slice().unwrap());

        (out.to_pyarray(py), neval)
    }

    #[pyfn(m)]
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
        ShearedSinc::from_params(ae, L, gamma, Ly, Lz, tol, min_depth)
            .decomp(&K.as_slice().unwrap())
            .to_pyarray(py)
    }

    #[pyfn(m)]
    fn distance_matrix<'py>(
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f32>,
    ) -> Bound<'py, PyArray2<f32>> {
        utilities::distance_matrix(&x.as_array().to_owned()).to_pyarray(py)
    }

    #[pyfn(m)]
    fn mann_spectra<'py>(
        py: Python<'py>,
        kx: PyReadonlyArray1<'py, f32>,
        ae: f32,
        l: f32,
        gamma: f32,
    ) -> (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
    ) {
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
