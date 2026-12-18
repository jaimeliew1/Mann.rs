//! Execution modes and the 3D real FFT pipelines.

use ndarray::prelude::*;
use ndrustfft::{
    ndfft, ndfft_par, ndfft_r2c, ndfft_r2c_par, ndifft, ndifft_par, ndifft_r2c, ndifft_r2c_par,
    FftHandler, R2cFftHandler,
};
use num::complex::Complex32;

/// Whether computation runs on the Rayon pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    /// Run on the calling thread.
    Serial,
    /// Run on the Rayon thread pool.
    Parallel,
}

impl From<bool> for Execution {
    fn from(parallel: bool) -> Self {
        if parallel {
            Execution::Parallel
        } else {
            Execution::Serial
        }
    }
}

impl Execution {
    pub fn faer(self) -> faer::Par {
        match self {
            Execution::Serial => faer::Par::Seq,
            Execution::Parallel => faer::Par::rayon(0),
        }
    }

    /// 3D real-to-complex FFT: a real `(nx, ny, nz)` field to the half spectrum
    /// `(nx, ny, nz / 2 + 1)` (the half is along the last axis).
    pub fn rfft3d(self, input: &mut Array3<f32>) -> Array3<Complex32> {
        let (nx, ny, nz) = input.dim();
        let mut vhat: Array3<Complex32> = Array3::zeros((nx, ny, nz / 2 + 1));
        let handler: R2cFftHandler<f32> = R2cFftHandler::new(nz);
        match self {
            Execution::Serial => ndfft_r2c(input, &mut vhat, &handler, 2),
            Execution::Parallel => ndfft_r2c_par(input, &mut vhat, &handler, 2),
        }

        let mut vhat2: Array3<Complex32> = Array3::zeros((nx, ny, nz / 2 + 1));
        let handler: FftHandler<f32> = FftHandler::new(nx);
        match self {
            Execution::Serial => ndfft(&vhat, &mut vhat2, &handler, 0),
            Execution::Parallel => ndfft_par(&vhat, &mut vhat2, &handler, 0),
        }

        let mut vhat3: Array3<Complex32> = Array3::zeros((nx, ny, nz / 2 + 1));
        let handler: FftHandler<f32> = FftHandler::new(ny);
        match self {
            Execution::Serial => ndfft(&vhat2, &mut vhat3, &handler, 1),
            Execution::Parallel => ndfft_par(&vhat2, &mut vhat3, &handler, 1),
        }
        vhat3
    }

    /// Inverse of `rfft3d`: the half spectrum `(nx, ny, nz / 2 + 1)` to a real
    /// field of even length `nz` along the last axis, with the `1 / N` scaling.
    pub fn irfft3d(self, input: &mut Array3<Complex32>) -> Array3<f32> {
        let (nx, ny, nzh) = input.dim();
        let nz = (nzh - 1) * 2;

        let handler: FftHandler<f32> = FftHandler::new(nx);
        let mut vhat2: Array3<Complex32> = Array3::zeros((nx, ny, nzh));
        match self {
            Execution::Serial => ndifft(input, &mut vhat2, &handler, 0),
            Execution::Parallel => ndifft_par(input, &mut vhat2, &handler, 0),
        }

        let handler: FftHandler<f32> = FftHandler::new(ny);
        let mut vhat: Array3<Complex32> = Array3::zeros((nx, ny, nzh));
        match self {
            Execution::Serial => ndifft(&vhat2, &mut vhat, &handler, 1),
            Execution::Parallel => ndifft_par(&vhat2, &mut vhat, &handler, 1),
        }

        let mut output: Array3<f32> = Array3::zeros((nx, ny, nz));
        let handler: R2cFftHandler<f32> = R2cFftHandler::new(nz);
        match self {
            Execution::Serial => ndifft_r2c(&vhat, &mut output, &handler, 2),
            Execution::Parallel => ndifft_r2c_par(&vhat, &mut output, &handler, 2),
        }
        output
    }
}

/// Serial `Execution::irfft3d`.
pub(crate) fn irfft3d(input: &mut Array3<Complex32>) -> Array3<f32> {
    Execution::Serial.irfft3d(input)
}
