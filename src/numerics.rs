//! Numerical helpers: quadrature, bisection and small array utilities.

use ndarray::prelude::*;

/// Unnormalized sinc squared function
pub(crate) fn sinc2(x: f32) -> f32 {
    if x == 0.0 {
        1.0
    } else {
        (x.sin() / x).powi(2)
    }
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

/// Adaptive Simpson quadrature of a 3x3 matrix valued function over
/// `[lower, upper]`. Returns the integral and the number of evaluations.
pub(crate) fn adaptive_quadrature<F>(
    mut func: F,
    lower: f32,
    upper: f32,
    tol: f32,
    min_depth: u64,
) -> (Array2<f32>, u64)
where
    F: FnMut(f32) -> Array2<f32>,
{
    let m: f32 = (lower + upper) / 2.0;
    let mut integral: Array2<f32> = Array2::zeros((3, 3));

    let mut ranges: Vec<SimpsonRange> = vec![SimpsonRange {
        a: lower,
        m,
        b: upper,
        fa: func(lower),
        fm: func(m),
        fb: func(upper),
        depth: 1,
    }];
    let mut neval: u64 = 3;

    while let Some(SimpsonRange {
        a,
        m,
        b,
        fa,
        fm,
        fb,
        depth,
    }) = ranges.pop()
    {
        // simpson rule
        let simpson: Array2<f32> = (b - a) / 6.0 * (&fa + 4.0 * &fm + &fb);
        let m1: f32 = (a + m) / 2.0;
        let m3: f32 = (m + b) / 2.0;
        let fm1: Array2<f32> = func(m1);
        let fm3: Array2<f32> = func(m3);
        neval += 2;

        // Composite trapeszoidal rule with 2 equidistant intervals
        let trapezoid: Array2<f32> =
            (b - a) / 12.0 * (&fa.view() + 4.0 * &fm1 + 2.0 * &fm + 4.0 * &fm3 + &fb);
        if depth >= min_depth
            && (&trapezoid - &simpson)
                .iter()
                .all(|&x| x.abs() < 15.0 * tol)
        {
            integral += &trapezoid;
        } else {
            ranges.push(SimpsonRange {
                a,
                m: m1,
                b: m,
                fa,
                fm: fm1,
                fb: fm.clone(),
                depth: depth + 1,
            });
            ranges.push(SimpsonRange {
                a: m,
                m: m3,
                b,
                fa: fm,
                fm: fm3,
                fb,
                depth: depth + 1,
            });
        }
    }
    (integral, neval)
}

/// Nested [`adaptive_quadrature`] over `[x0, x1] x [y0, y1]`. The evaluation
/// count is that of the inner integrals.
pub(crate) fn adaptive_quadrature_2d<F>(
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
        let (integral, inner_neval): (Array2<f32>, u64) =
            adaptive_quadrature(f, y0, y1, tol, min_depth);
        neval += inner_neval;
        integral
    };
    let (integral, _): (Array2<f32>, u64) = adaptive_quadrature(g, x0, x1, tol, min_depth);
    (integral, neval)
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
pub(crate) fn trapezoidal_integral_2d(f: &Array2<f32>, x: &Array1<f32>, y: &Array1<f32>) -> f32 {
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

/// Computes the pairwise distance matrix from a 1D array of x locations.
///
/// # Arguments
///
/// * `x` - A 1D ndarray of f64 values representing x coordinates.
///
/// # Returns
///
/// * A 2D ndarray where the element at (i, j) is the absolute distance between x[i] and x[j].
#[cfg(any(feature = "python", test))]
pub(crate) fn distance_matrix(x: &Array1<f32>) -> Array2<f32> {
    let x_row: ArrayView2<f32> = x.view().insert_axis(ndarray::Axis(0)); // shape (1, n)
    let x_col: ArrayView2<f32> = x.view().insert_axis(ndarray::Axis(1)); // shape (n, 1)
    (&x_row - &x_col).mapv(f32::abs)
}

#[derive(Debug)]
pub(crate) enum ThresholdError {
    /// `f(low)` must be at most zero.
    CompressionRatioTooLow,
    /// `f(high)` must be positive.
    CompressionRatioTooHigh,
}

/// Bisects `[low, high]` for the smallest representable `x` with `f(x) > 0`,
/// given `f(low) <= 0 < f(high)`.
pub(crate) fn bisect_positive<F>(mut low: f32, mut high: f32, f: F) -> Result<f32, ThresholdError>
where
    F: Fn(f32) -> f64,
{
    let f_low = f(low);
    let f_high = f(high);
    if f_low.is_nan() || f_low > 0.0 {
        return Err(ThresholdError::CompressionRatioTooLow);
    } else if f_high.is_nan() || f_high <= 0.0 {
        return Err(ThresholdError::CompressionRatioTooHigh);
    }

    loop {
        let mid = (low + high) / 2.0;

        // If we can’t split the interval any further in f32, we're at machine precision.
        if mid == low || mid == high {
            // `high` is guaranteed to be the positive side
            return Ok(high);
        }

        if f(mid) > 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
}
