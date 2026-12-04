use ndarray::{concatenate, prelude::*};
use ndarray_rand::{
    rand::SeedableRng,
    rand_distr::{Normal, Uniform},
    RandomExt,
};
use ndrustfft::{
    ndfft, ndfft_par, ndfft_r2c, ndfft_r2c_par, ndifft, ndifft_par, ndifft_r2c, ndifft_r2c_par,
    Complex, FftHandler, R2cFftHandler,
};
use numpy::{Complex32, Complex64};
use std::f32::consts::{PI, SQRT_2};
use std::fmt::Debug;

/// Various mathematical function implementations.
use ndarray::Data;
use rayon::prelude::*;

use crate::Constraint;

use super::*;

/// Unnormalized sinc squared function
pub fn sinc2(x: f32) -> f32 {
    match x {
        x if x == 0.0 => 1.0,
        x => (x.sin() / x).powi(2),
    }
}

/// Returns the frequency components for a fft given a signal length (N) and a
/// sampling distance. This function replicates the behaviour of
/// `numpy.fft.fftfreq`.
pub fn fftfreq(N: usize, dx: f32) -> Array1<f32> {
    let df = 1.0 / ((N as f32) * dx);
    let _N = (N as i32 - 1) / 2 + 1;
    let f1: Array1<f32> = Array1::from_iter(0.._N).mapv(|elem| elem as f32);
    let f2: Array1<f32> = Array1::from_iter(-(N as i32) / 2..0).mapv(|elem| elem as f32);
    df * concatenate![Axis(0), f1, f2]
}

/// Whether computation runs on the Rayon pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    Serial,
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
        let mut handler: R2cFftHandler<f32> = R2cFftHandler::new(nz);
        match self {
            Execution::Serial => ndfft_r2c(input, &mut vhat, &mut handler, 2),
            Execution::Parallel => ndfft_r2c_par(input, &mut vhat, &mut handler, 2),
        }

        let mut vhat2: Array3<Complex32> = Array3::zeros((nx, ny, nz / 2 + 1));
        let mut handler: FftHandler<f32> = FftHandler::new(nx);
        match self {
            Execution::Serial => ndfft(&mut vhat, &mut vhat2, &mut handler, 0),
            Execution::Parallel => ndfft_par(&mut vhat, &mut vhat2, &mut handler, 0),
        }

        let mut vhat3: Array3<Complex32> = Array3::zeros((nx, ny, nz / 2 + 1));
        let mut handler: FftHandler<f32> = FftHandler::new(ny);
        match self {
            Execution::Serial => ndfft(&mut vhat2, &mut vhat3, &mut handler, 1),
            Execution::Parallel => ndfft_par(&mut vhat2, &mut vhat3, &mut handler, 1),
        }
        vhat3
    }

    /// Inverse of `rfft3d`: the half spectrum `(nx, ny, nz / 2 + 1)` to a real
    /// field of even length `nz` along the last axis, with the `1 / N` scaling.
    pub fn irfft3d(self, input: &mut Array3<Complex32>) -> Array3<f32> {
        let (nx, ny, nzh) = input.dim();
        let nz = (nzh - 1) * 2;

        let mut handler: FftHandler<f32> = FftHandler::new(nx);
        let mut vhat2: Array3<Complex32> = Array3::zeros((nx, ny, nzh));
        match self {
            Execution::Serial => ndifft(input, &mut vhat2, &mut handler, 0),
            Execution::Parallel => ndifft_par(input, &mut vhat2, &mut handler, 0),
        }

        let mut handler: FftHandler<f32> = FftHandler::new(ny);
        let mut vhat: Array3<Complex32> = Array3::zeros((nx, ny, nzh));
        match self {
            Execution::Serial => ndifft(&mut vhat2, &mut vhat, &mut handler, 1),
            Execution::Parallel => ndifft_par(&mut vhat2, &mut vhat, &mut handler, 1),
        }

        let mut output: Array3<f32> = Array3::zeros((nx, ny, nz));
        let mut handler: R2cFftHandler<f32> = R2cFftHandler::new(nz);
        match self {
            Execution::Serial => ndifft_r2c(&mut vhat, &mut output, &mut handler, 2),
            Execution::Parallel => ndifft_r2c_par(&mut vhat, &mut output, &mut handler, 2),
        }
        output
    }
}

/// Serial `Execution::irfft3d`.
pub fn irfft3d(input: &mut Array3<Complex32>) -> Array3<f32> {
    Execution::Serial.irfft3d(input)
}

/// Spectral factor `exp(+2 pi i m u / N)` of signed mode `m` along an axis of
/// `N` samples, for a position `u` in grid units (`x / dx`).
///
/// `irfft3d` is the unnormalized-forward / `1/N` inverse transform, so the
/// phase sign is `+`. The Nyquist mode of an even `N` has no unique sign, so it
/// is split evenly between `+N/2` and `-N/2` (factor `cos`), which equals the
/// grid value `(-1)^n` at grid points. Integer `u` is reduced modulo `N` in
/// integer arithmetic.
///
/// Probe-volume weights multiply these factors without changing the solve.
pub fn axis_phase(n: usize, mode: i64, u: f64) -> Complex64 {
    let turns = if u == u.round() {
        (mode * u as i64).rem_euclid(n as i64) as f64 / n as f64
    } else {
        mode as f64 * u / n as f64
    };
    let angle = 2.0 * std::f64::consts::PI * turns;
    if 2 * mode.unsigned_abs() as usize == n {
        Complex64::new(angle.cos(), 0.0)
    } else {
        Complex64::from_polar(1.0, angle)
    }
}

/// Evaluates `direction . u(position)` of the continuous Fourier
/// reconstruction of the real field that `irfft3d` produces from the half
/// spectra `u_f` (`(Nx, Ny, Nz/2 + 1)`, one per component). `position` is in
/// grid units (`x / dx`), so a mode `m` along an axis of `N` samples is
/// `m / (N dx)`.
///
/// Real output is the real part of the half-spectrum sum. The conjugate half in
/// z is counted by weight 2, except for the zero and Nyquist modes. The
/// imaginary part of the zero and Nyquist z-planes is discarded by the c2r
/// transform and so by this sum. At grid points this equals the `irfft3d`
/// output.
#[cfg(test)]
pub fn fourier_observation_grid(
    u_f: [&Array3<Complex32>; 3],
    position: [f64; 3],
    direction: [f64; 3],
) -> f64 {
    fourier_observation_grid_with_execution(u_f, position, direction, Execution::Parallel)
}

pub fn fourier_observation_grid_with_execution(
    u_f: [&Array3<Complex32>; 3],
    position: [f64; 3],
    direction: [f64; 3],
    execution: Execution,
) -> f64 {
    let (nx, ny, nzh) = u_f[0].dim();
    let nz = 2 * (nzh - 1);
    let signed = |i: usize, n: usize| {
        if i <= (n - 1) / 2 {
            i as i64
        } else {
            i as i64 - n as i64
        }
    };
    let fx: Vec<Complex64> = (0..nx)
        .map(|i| axis_phase(nx, signed(i, nx), position[0]))
        .collect();
    let fy: Vec<Complex64> = (0..ny)
        .map(|i| axis_phase(ny, signed(i, ny), position[1]))
        .collect();
    let fz: Vec<Complex64> = (0..nzh)
        .map(|i| {
            axis_phase(nz, i as i64, position[2]) * if i == 0 || 2 * i == nz { 1.0 } else { 2.0 }
        })
        .collect();
    let [d0, d1, d2] = direction;

    let slab = |ix| {
        let mut slab = Complex64::new(0.0, 0.0);
        for iy in 0..ny {
            let mut row = Complex64::new(0.0, 0.0);
            for iz in 0..nzh {
                let (a, b, c) = (
                    u_f[0][[ix, iy, iz]],
                    u_f[1][[ix, iy, iz]],
                    u_f[2][[ix, iy, iz]],
                );
                let re = d0 * a.re as f64 + d1 * b.re as f64 + d2 * c.re as f64;
                let im = d0 * a.im as f64 + d1 * b.im as f64 + d2 * c.im as f64;
                row += Complex64::new(re, im) * fz[iz];
            }
            slab += row * fy[iy];
        }
        slab * fx[ix]
    };
    let total: Complex64 = match execution {
        Execution::Serial => (0..nx).map(slab).sum(),
        Execution::Parallel => (0..nx).into_par_iter().map(slab).sum(),
    };
    total.re / (nx * ny * nz) as f64
}

/// [`fourier_observation_grid`] with `position` and the grid spacing `dx` in
/// physical units.
#[cfg(test)]
pub fn fourier_observation(
    u_f: [&Array3<Complex32>; 3],
    dx: [f32; 3],
    position: [f32; 3],
    direction: [f32; 3],
) -> f32 {
    let grid = [0, 1, 2].map(|a| position[a] as f64 / dx[a] as f64);
    fourier_observation_grid(u_f, grid, direction.map(f64::from)) as f32
}

/// Returns the frequency components for a real fft given a signal length (N)
/// and a sampling distance. This function replicates the behaviour of
/// `numpy.fft.rfftfreq`.
pub fn rfftfreq(N: usize, dx: f32) -> Array1<f32> {
    let df = 1.0 / ((N as f32) * dx);
    let _N = (N as i32) / 2 + 1;
    let f: Array1<f32> = Array1::from_iter(0.._N).mapv(|elem| elem as f32);
    df * f
}

pub fn cholesky(A: Array2<f32>) -> Array2<f32> {
    let mut l: Array2<f32> = Array2::<f32>::zeros((3, 3));

    for i in 0..3 {
        for j in 0..=i {
            let sum = if i == j {
                let mut s = 0.0;
                for k in 0..j {
                    s += l[[j, k]] * l[[j, k]];
                }
                (A[[j, j]] - s).sqrt()
            } else {
                let mut s = 0.0;
                for k in 0..j {
                    s += l[[i, k]] * l[[j, k]];
                }
                (1.0 / l[[j, j]]) * (A[[i, j]] - s)
            };

            if i == j {
                if sum <= 0.0 {
                    panic!(); // Matrix is not positive definite
                }
            } else {
                if l[[j, j]] <= 0.0 {
                    panic!(); // Matrix is not positive definite
                }
            }

            l[[i, j]] = sum;
        }
    }

    l
}

/// Returns wave numbers for a turbulence box specification.
pub fn freq_components(
    Lx: f32,
    Ly: f32,
    Lz: f32,
    Nx: usize,
    Ny: usize,
    Nz: usize,
) -> (Array1<f32>, Array1<f32>, Array1<f32>) {
    (
        2.0 * PI * fftfreq(Nx, Lx / Nx as f32),
        2.0 * PI * fftfreq(Ny, Ly / Ny as f32),
        2.0 * PI * rfftfreq(Nz, Lz / Nz as f32),
    )
}

/// Returns Array3 of of complex, gaussian distributed random numbers with
/// unit variance.
pub fn complex_random_gaussian(seed: u64, Nx: usize, Ny: usize, Nz: usize) -> Array4<Complex32> {
    let mut rng = ndarray_rand::rand::rngs::SmallRng::seed_from_u64(seed);
    let dist = Normal::new(0.0, SQRT_2.recip()).unwrap();
    let real: Array4<Complex32> =
        Array4::random_using((Nx, Ny, Nz, 3), dist, &mut rng).mapv(|elem| Complex::new(elem, 0.0));
    let imag: Array4<Complex32> =
        Array4::random_using((Nx, Ny, Nz, 3), dist, &mut rng).mapv(|elem| Complex::new(0.0, elem));

    real + imag
}

/// Returns Array3 of of complex, random numbers with unit length.
pub fn complex_random_unit(seed: u64, Nx: usize, Ny: usize, Nz: usize) -> Array4<Complex32> {
    let mut rng = ndarray_rand::rand::rngs::SmallRng::seed_from_u64(seed);
    let dist = Uniform::new(0.0, 2.0 * PI);
    let phase: Array4<f32> = Array4::random_using((Nx, Ny, Nz, 3), dist, &mut rng);
    let out: Array4<Complex32> = phase.mapv(|elem| Complex::new(elem.cos(), elem.sin()));
    out
}

#[derive(Debug)]
struct SimpsonRange {
    a: f32,
    m: f32,
    b: f32,
    fa: Array2<f32>,
    fm: Array2<f32>,
    fb: Array2<f32>,
    depth: u64,
}

pub fn adaptive_quadrature<F>(
    mut func: F,
    A: f32,
    B: f32,
    tol: f32,
    min_depth: u64,
) -> (Array2<f32>, u64)
where
    F: FnMut(f32) -> Array2<f32>,
{
    let m: f32 = (A + B) / 2.0;
    let mut I: Array2<f32> = Array2::zeros((3, 3));

    let mut S: Vec<SimpsonRange> = Vec::new();
    S.push(SimpsonRange {
        a: A,
        m: m,
        b: B,
        fa: func(A),
        fm: func(m),
        fb: func(B),
        depth: 1,
    });
    let mut neval: u64 = 3;

    while let Some(SimpsonRange {
        a,
        m,
        b,
        fa,
        fm,
        fb,
        depth,
    }) = S.pop()
    {
        // simpson rule
        let I1: Array2<f32> = (b - a) / 6.0 * (&fa + 4.0 * &fm + &fb);
        let m1: f32 = (a + m) / 2.0;
        let m3: f32 = (m + b) / 2.0;
        let fm1: Array2<f32> = func(m1);
        let fm3: Array2<f32> = func(m3);
        neval += 2;

        // Composite trapeszoidal rule with 2 equidistant intervals
        let I2: Array2<f32> =
            (b - a) / 12.0 * (&fa.view() + 4.0 * &fm1 + 2.0 * &fm + 4.0 * &fm3 + &fb);
        if depth >= min_depth && (&I2 - &I1).iter().all(|&x| x.abs() < 15.0 * tol) {
            I += &I2;
        } else {
            S.push(SimpsonRange {
                a: a,
                m: m1,
                b: m,
                fa: fa,
                fm: fm1,
                fb: fm.clone(),
                depth: depth + 1,
            });
            S.push(SimpsonRange {
                a: m,
                m: m3,
                b: b,
                fa: fm,
                fm: fm3,
                fb: fb,
                depth: depth + 1,
            });
        }
    }
    (I, neval)
}

pub fn adaptive_quadrature_2d<F>(
    mut func: F,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    tol: f32,
    min_depth: u64,
) -> (Array2<f32>, u64)
where
    F: FnMut(f32, f32) -> Array2<f32>,
{
    let mut neval: u64 = 0;
    let g = |x: f32| {
        let f = |y: f32| func(x, y);
        let (I, _neval): (Array2<f32>, u64) = adaptive_quadrature(f, y0, y1, tol, min_depth);
        neval += _neval;
        I
    };
    let (I, _): (Array2<f32>, u64) = adaptive_quadrature(g, x0, x1, tol, min_depth);
    (I, neval)
}
pub fn roll_1d_array(arr: &Array1<f32>, roll: &isize) -> Array1<f32> {
    let n = arr.len() as isize;
    let roll = (roll % n + n) % n;

    let mut rolled = arr.clone();

    for i in 0..n {
        let new_i = (i + roll) % n;
        rolled[new_i as usize] = arr[i as usize].clone();
    }

    rolled
}

/// Computes the 2D trapezoidal integral using two successive 1D trapezoidal integrations.
/// First integrates along the x-axis, then along the y-axis.
///
/// # Arguments
/// * `f` - 2D ndarray representing function values at grid points.
/// * `x` - 1D array of x-coordinates (non-uniform spacing).
/// * `y` - 1D array of y-coordinates (non-uniform spacing).
///
/// # Returns
/// * Approximate integral value.
pub fn trapezoidal_integral_2d(f: &Array2<f32>, x: &Array1<f32>, y: &Array1<f32>) -> f32 {
    let nx = x.len();
    let ny = y.len();

    // Step 1: Integrate along the x-axis for each fixed y
    let mut integral_x = Array1::zeros(ny);
    for j in 0..ny {
        let mut sum_x = 0.0;
        for i in 0..nx - 1 {
            let dx = x[i + 1] - x[i];
            sum_x += 0.5 * (f[[i, j]] + f[[i + 1, j]]) * dx;
        }
        integral_x[j] = sum_x;
    }

    // Step 2: Integrate the intermediate result along the y-axis
    let mut integral = 0.0;
    for j in 0..ny - 1 {
        let dy = y[j + 1] - y[j];
        integral += 0.5 * (integral_x[j] + integral_x[j + 1]) * dy;
    }

    integral
}

pub fn roll_3d_array<T>(arr: &Array3<T>, xroll: &isize, yroll: &isize, zroll: &isize) -> Array3<T>
where
    T: Clone + Copy,
{
    let shape = arr.shape();
    let (nx, ny, nz) = (shape[0] as isize, shape[1] as isize, shape[2] as isize);

    let xroll = (xroll % nx + nx) % nx;
    let yroll = (yroll % ny + ny) % ny;
    let zroll = (zroll % nz + nz) % nz;

    let mut rolled = arr.clone();

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let new_i = (i + xroll) % nx;
                let new_j = (j + yroll) % ny;
                let new_k = (k + zroll) % nz;
                rolled[[new_i as usize, new_j as usize, new_k as usize]] =
                    arr[[i as usize, j as usize, k as usize]];
            }
        }
    }

    rolled
}

/// Computes the pairwise distance matrix from a 1D array of x locations.
///
/// # Arguments
///
/// * `x` - A 1D ndarray of f64 values representing x coordinates.
///
/// # Returns
///
/// * A 2D ndarray where the element at (i, j) is the absolute distance between x[i] and x[j].
pub fn distance_matrix(x: &Array1<f32>) -> Array2<f32> {
    let x_row: ArrayView2<f32> = x.view().insert_axis(ndarray::Axis(0)); // shape (1, n)
    let x_col: ArrayView2<f32> = x.view().insert_axis(ndarray::Axis(1)); // shape (n, 1)
    (&x_row - &x_col).mapv(f32::abs)
}

#[derive(Debug)]
pub enum ThresholdError {
    CompressionRatioTooLow,  // need f(low) <= 0
    CompressionRatioTooHigh, // need f(high) > 0
}

pub fn bisect_positive<F>(mut low: f32, mut high: f32, f: F) -> Result<f32, ThresholdError>
where
    F: Fn(f32) -> f64,
{
    let mut flo = f(low);
    let mut fhi = f(high);
    let mut count: u64 = 0;
    if !(flo <= 0.0) {
        return Err(ThresholdError::CompressionRatioTooLow);
    } else if !(fhi > 0.0) {
        return Err(ThresholdError::CompressionRatioTooHigh);
    }

    loop {
        let mid = (low + high) / 2.0;

        // If we can’t split the interval any further in f64, we're at machine precision.
        if mid == low || mid == high {
            // `high` is guaranteed to be the positive side
            return Ok(high);
        }

        let fm = f(mid);

        if fm > 0.0 {
            high = mid;
            fhi = fm;
        } else {
            low = mid;
            flo = fm;
        }
        count = count + 1
    }
}

pub fn analyze_array<A, S, D>(array: &ArrayBase<S, D>)
where
    A: Copy + Into<f32> + Debug,
    S: Data<Elem = A>,
    D: Dimension,
{
    println!("Shape: {:?}", array.shape());

    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut count = 0;

    for &val in array.iter() {
        let x: f32 = val.into();
        sum += x;
        sum_sq += x * x;
        count += 1;
    }

    if count == 0 {
        println!("Array is empty.");
        return;
    }

    let mean = sum / count as f32;
    let variance = (sum_sq / count as f32) - (mean * mean);
    let std_dev = variance.sqrt();

    println!("Mean: {}", mean);
    println!("Standard Deviation: {}", std_dev);
    println!("Sum (Checksum): {}", sum);
    println!("");
}
