//! 3D vision processing functions
//!
//! Provides plane fitting, height thresholding, plane subtraction,
//! and stereo disparity computation.

use halcon_core::{HImage, HRegion, HResult, HalconError, HeightMap, PixelFormat};
use halcon_core::region::Run;
use opencv::core::MatTraitConst;

use crate::convert::{himage_to_mat, mat_to_himage};

/// Fit a plane z = a*col + b*row + c to the height map using least squares.
///
/// Solves the normal equations for the 3x3 system:
///   sum(xi^2)  sum(xi*yi)  sum(xi)     | sum(xi*zi)
///   sum(xi*yi) sum(yi^2)   sum(yi)     | sum(yi*zi)
///   sum(xi)    sum(yi)     N           | sum(zi)
///
/// Returns (a, b, c, residual_rms).
pub fn fit_plane(height_map: &HeightMap) -> HResult<(f64, f64, f64, f64)> {
    let w = height_map.width() as usize;
    let h = height_map.height() as usize;
    let n = (w * h) as f64;

    if n < 3.0 {
        return Err(HalconError::InvalidParameter(
            "Need at least 3 points to fit a plane".into(),
        ));
    }

    // Accumulate sums
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sz = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut sxz = 0.0_f64;
    let mut syz = 0.0_f64;

    for row in 0..h {
        let y = row as f64;
        for col in 0..w {
            let x = col as f64;
            let z = height_map.get(row as u32, col as u32).unwrap();
            sx += x;
            sy += y;
            sz += z;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
            sxz += x * z;
            syz += y * z;
        }
    }

    // Solve 3x3 system: A * [a, b, c]^T = rhs
    // Using Cramer's rule
    // A = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]]
    // rhs = [sxz, syz, sz]

    let det = sxx * (syy * n - sy * sy)
        - sxy * (sxy * n - sy * sx)
        + sx * (sxy * sy - syy * sx);

    if det.abs() < 1e-15 {
        return Err(HalconError::Other(
            "Degenerate system: cannot fit plane (determinant near zero)".into(),
        ));
    }

    let a = (sxz * (syy * n - sy * sy)
        - sxy * (syz * n - sy * sz)
        + sx * (syz * sy - syy * sz))
        / det;

    let b = (sxx * (syz * n - sy * sz)
        - sxz * (sxy * n - sy * sx)
        + sx * (sxy * sz - syz * sx))
        / det;

    let c = (sxx * (syy * sz - syz * sy)
        - sxy * (sxy * sz - syz * sx)
        + sxz * (sxy * sy - syy * sx))
        / det;

    // Compute RMS residual
    let mut sum_sq = 0.0_f64;
    for row in 0..h {
        let y = row as f64;
        for col in 0..w {
            let x = col as f64;
            let z = height_map.get(row as u32, col as u32).unwrap();
            let predicted = a * x + b * y + c;
            let residual = z - predicted;
            sum_sq += residual * residual;
        }
    }
    let rms = (sum_sq / n).sqrt();

    Ok((a, b, c, rms))
}

/// Create a region from pixels whose Z values fall within [min_z, max_z].
pub fn height_threshold(height_map: &HeightMap, min_z: f64, max_z: f64) -> HResult<HRegion> {
    let w = height_map.width();
    let h = height_map.height();
    let mut runs = Vec::new();

    for row in 0..h {
        let mut col = 0u32;
        while col < w {
            // Find start of a run
            let z = height_map.get(row, col).unwrap();
            if z >= min_z && z <= max_z {
                let col_start = col;
                // Extend the run
                col += 1;
                while col < w {
                    let z2 = height_map.get(row, col).unwrap();
                    if z2 < min_z || z2 > max_z {
                        break;
                    }
                    col += 1;
                }
                runs.push(Run::new(row, col_start, col - 1));
            } else {
                col += 1;
            }
        }
    }

    Ok(HRegion::from_runs(runs))
}

/// Subtract a fitted plane from the height map (for flatness inspection).
///
/// Result(row, col) = original(row, col) - (a * col + b * row + c)
pub fn subtract_plane(height_map: &HeightMap, a: f64, b: f64, c: f64) -> HeightMap {
    let w = height_map.width();
    let h = height_map.height();
    let mut result = HeightMap::new(w, h, height_map.scale_x(), height_map.scale_y(), height_map.scale_z());

    for row in 0..h {
        let y = row as f64;
        for col in 0..w {
            let x = col as f64;
            let z = height_map.get(row, col).unwrap();
            let plane_z = a * x + b * y + c;
            result.set(row, col, z - plane_z);
        }
    }

    result
}

/// Compute stereo disparity map using OpenCV StereoSGBM.
///
/// Both images must be Mono8. Returns a Float32 disparity image.
///
/// * `num_disparities` — maximum disparity minus minimum, must be divisible by 16
/// * `block_size` — matched block size, must be odd and >= 1
pub fn stereo_disparity(
    left: &HImage,
    right: &HImage,
    num_disparities: i32,
    block_size: i32,
) -> HResult<HImage> {
    if left.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: left.format(),
        });
    }
    if right.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: right.format(),
        });
    }
    if left.width() != right.width() || left.height() != right.height() {
        return Err(HalconError::InvalidParameter(format!(
            "Left ({}x{}) and right ({}x{}) images must have the same dimensions",
            left.width(),
            left.height(),
            right.width(),
            right.height()
        )));
    }
    if num_disparities <= 0 || num_disparities % 16 != 0 {
        return Err(HalconError::InvalidParameter(
            "num_disparities must be > 0 and divisible by 16".into(),
        ));
    }
    if block_size < 1 || block_size % 2 == 0 {
        return Err(HalconError::InvalidParameter(
            "block_size must be odd and >= 1".into(),
        ));
    }

    let left_mat = himage_to_mat(left)?;
    let right_mat = himage_to_mat(right)?;

    use opencv::calib3d::StereoMatcherTrait;

    let mut sgbm = opencv::calib3d::StereoSGBM::create(
        0,                // min_disparity
        num_disparities,
        block_size,
        8 * block_size * block_size,   // P1
        32 * block_size * block_size,  // P2
        1,   // disp12MaxDiff
        0,   // preFilterCap
        10,  // uniquenessRatio
        100, // speckleWindowSize
        32,  // speckleRange
        opencv::calib3d::StereoSGBM_MODE_SGBM, // mode
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut disparity_mat = opencv::core::Mat::default();
    sgbm.compute(&left_mat, &right_mat, &mut disparity_mat)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // StereoSGBM returns CV_16SC1 (signed 16-bit, scaled by 16).
    // Convert to Float32: divide by 16.
    let mut float_mat = opencv::core::Mat::default();
    disparity_mat
        .convert_to(&mut float_mat, opencv::core::CV_32FC1, 1.0 / 16.0, 0.0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&float_mat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fit_plane_flat() {
        // z = 2*col + 3*row + 5
        let w = 20u32;
        let h = 15u32;
        let mut data = Vec::with_capacity((w as usize) * (h as usize));
        for row in 0..h {
            for col in 0..w {
                data.push(2.0 * col as f64 + 3.0 * row as f64 + 5.0);
            }
        }
        let hm = HeightMap::from_data(data, w, h, 1.0, 1.0, 1.0).unwrap();
        let (a, b, c, rms) = fit_plane(&hm).unwrap();
        assert!((a - 2.0).abs() < 1e-8, "a = {}", a);
        assert!((b - 3.0).abs() < 1e-8, "b = {}", b);
        assert!((c - 5.0).abs() < 1e-8, "c = {}", c);
        assert!(rms < 1e-8, "rms = {}", rms);
    }

    #[test]
    fn test_fit_plane_noisy() {
        // z = col + row + 10, with no noise -> perfect fit
        let w = 10u32;
        let h = 10u32;
        let mut data = Vec::new();
        for row in 0..h {
            for col in 0..w {
                data.push(col as f64 + row as f64 + 10.0);
            }
        }
        let hm = HeightMap::from_data(data, w, h, 1.0, 1.0, 1.0).unwrap();
        let (a, b, c, rms) = fit_plane(&hm).unwrap();
        assert!((a - 1.0).abs() < 1e-8);
        assert!((b - 1.0).abs() < 1e-8);
        assert!((c - 10.0).abs() < 1e-8);
        assert!(rms < 1e-8);
    }

    #[test]
    fn test_height_threshold() {
        // 3x3 height map with values 1..9
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let hm = HeightMap::from_data(data, 3, 3, 1.0, 1.0, 1.0).unwrap();
        let region = height_threshold(&hm, 3.0, 7.0).unwrap();
        let runs = region.runs();
        // row 0: col 2 (val=3)
        // row 1: col 0-2 (vals 4,5,6)
        // row 2: col 0 (val=7)
        assert!(!runs.is_empty());
        // Verify total area = 5 pixels (3, 4, 5, 6, 7)
        let area: u32 = runs.iter().map(|r| r.length()).sum();
        assert_eq!(area, 5);
    }

    #[test]
    fn test_subtract_plane() {
        let w = 5u32;
        let h = 5u32;
        let a = 1.0;
        let b = 2.0;
        let c = 3.0;
        // Create data that is exactly the plane + some offset
        let offset = 10.0;
        let mut data = Vec::new();
        for row in 0..h {
            for col in 0..w {
                data.push(a * col as f64 + b * row as f64 + c + offset);
            }
        }
        let hm = HeightMap::from_data(data, w, h, 1.0, 1.0, 1.0).unwrap();
        let result = subtract_plane(&hm, a, b, c);
        // All residuals should be == offset
        for row in 0..h {
            for col in 0..w {
                let v = result.get(row, col).unwrap();
                assert!((v - offset).abs() < 1e-10, "at ({},{}) got {}", row, col, v);
            }
        }
    }

    #[test]
    fn test_stereo_disparity_format_check() {
        // Test that non-Mono8 images are rejected
        let img = HImage::zeros(10, 10, PixelFormat::Rgb24).unwrap();
        let result = stereo_disparity(&img, &img, 16, 3);
        assert!(result.is_err());
    }

    #[test]
    fn test_stereo_disparity_size_mismatch() {
        let left = HImage::zeros(10, 10, PixelFormat::Mono8).unwrap();
        let right = HImage::zeros(20, 10, PixelFormat::Mono8).unwrap();
        let result = stereo_disparity(&left, &right, 16, 3);
        assert!(result.is_err());
    }

    #[test]
    fn test_stereo_disparity_invalid_params() {
        let img = HImage::zeros(100, 100, PixelFormat::Mono8).unwrap();
        // num_disparities not divisible by 16
        assert!(stereo_disparity(&img, &img, 15, 3).is_err());
        // block_size even
        assert!(stereo_disparity(&img, &img, 16, 4).is_err());
    }
}
