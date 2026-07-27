//! 边缘检测算法

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HImage, HResult, HalconError};
use opencv::core::Mat;
use opencv::imgproc;

/// Canny 边缘检测
///
/// - `threshold1`: 低阈值
/// - `threshold2`: 高阈值
/// - `aperture_size`: Sobel 算子大小（3, 5, 7）
pub fn canny(
    image: &HImage,
    threshold1: f64,
    threshold2: f64,
    aperture_size: i32,
) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let mut dst = Mat::default();
    imgproc::canny(&src, &mut dst, threshold1, threshold2, aperture_size, false)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// Sobel 边缘检测
///
/// - `dx`, `dy`: x/y 方向的导数阶数
/// - `ksize`: Sobel 核大小
pub fn sobel(image: &HImage, dx: i32, dy: i32, ksize: i32) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let mut dst = Mat::default();
    imgproc::sobel(
        &src,
        &mut dst,
        -1, // 与输入相同深度
        dx,
        dy,
        ksize,
        1.0,
        0.0,
        opencv::core::BORDER_DEFAULT,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// Laplacian 边缘检测
pub fn laplacian(image: &HImage, ksize: i32) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let mut dst = Mat::default();
    imgproc::laplacian(
        &src,
        &mut dst,
        -1,
        ksize,
        1.0,
        0.0,
        opencv::core::BORDER_DEFAULT,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    /// Create a Mono8 image filled with a single value.
    fn mono8_filled(w: u32, h: u32, val: u8) -> HImage {
        let data = vec![val; (w * h) as usize];
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    /// Create a 100x100 Mono8 image where left half = `left` and right half = `right`.
    fn mono8_vertical_edge(left: u8, right: u8) -> HImage {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                data[(y * w + x) as usize] = if x < w / 2 { left } else { right };
            }
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    /// Create a 100x100 Mono8 image with a horizontal gradient (value increases per row).
    fn mono8_horizontal_gradient() -> HImage {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        for y in 0..h {
            let val = ((y as f64 / h as f64) * 255.0) as u8;
            for x in 0..w {
                data[(y * w + x) as usize] = val;
            }
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_canny_detects_vertical_edge() {
        let img = mono8_vertical_edge(0, 255);
        let result = canny(&img, 50.0, 150.0, 3).unwrap();

        // Check that edge pixels exist near column 50
        let mut edge_near_col50 = 0u32;
        let mut edge_far_from_col50 = 0u32;
        for y in 5..95 {
            let row = result.row(y).unwrap();
            for x in 0..100u32 {
                if row[x as usize] > 0 {
                    if (x as i32 - 50).unsigned_abs() <= 3 {
                        edge_near_col50 += 1;
                    } else if (x as i32 - 50).unsigned_abs() > 10 {
                        edge_far_from_col50 += 1;
                    }
                }
            }
        }
        assert!(
            edge_near_col50 > 50,
            "Expected many edge pixels near col 50, found {}",
            edge_near_col50
        );
        assert!(
            edge_far_from_col50 == 0,
            "Expected no edge pixels far from col 50, found {}",
            edge_far_from_col50
        );
    }

    #[test]
    fn test_canny_no_edges_on_uniform() {
        let img = mono8_filled(100, 100, 128);
        let result = canny(&img, 50.0, 150.0, 3).unwrap();
        let all_zero = result.data().iter().all(|&v| v == 0);
        assert!(all_zero, "Canny on uniform image should produce all-zero output");
    }

    #[test]
    fn test_canny_dimensions() {
        let img = mono8_filled(100, 100, 0);
        let result = canny(&img, 50.0, 150.0, 3).unwrap();
        assert_eq!(result.width(), 100);
        assert_eq!(result.height(), 100);
        assert_eq!(result.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_sobel_horizontal() {
        // Image has horizontal gradient (value changes along Y).
        // sobel(dx=1, dy=0) detects vertical edges -> should get weak response.
        // sobel(dx=0, dy=1) detects horizontal edges -> should get strong response.
        let img = mono8_horizontal_gradient();

        let sobel_dx = sobel(&img, 1, 0, 3).unwrap();
        let sobel_dy = sobel(&img, 0, 1, 3).unwrap();

        // Sum of absolute pixel values as a measure of response strength.
        // The image has row-wise constant values, so dx response should be ~0
        // in the interior, while dy should be strong.
        let sum_dx: u64 = sobel_dx.data().iter().map(|&v| v as u64).sum();
        let sum_dy: u64 = sobel_dy.data().iter().map(|&v| v as u64).sum();

        assert!(
            sum_dy > sum_dx,
            "dy response ({}) should be stronger than dx response ({}) for horizontal gradient",
            sum_dy,
            sum_dx
        );
    }

    #[test]
    fn test_laplacian_on_edge() {
        let img = mono8_vertical_edge(0, 255);
        let result = laplacian(&img, 3).unwrap();

        // Check that some pixels near the edge boundary are non-zero
        let mut nonzero_count = 0u32;
        for y in 10..90 {
            let row = result.row(y).unwrap();
            for x in 45..55u32 {
                if row[x as usize] != 0 {
                    nonzero_count += 1;
                }
            }
        }
        assert!(
            nonzero_count > 0,
            "Laplacian should produce non-zero response at the edge"
        );
    }

    #[test]
    fn test_edge_non_mono8_behavior() {
        // Rgb24 is converted to CV_8UC3 by himage_to_mat.
        // OpenCV may accept or reject multi-channel input depending on version.
        // We simply verify the functions don't panic on Rgb24 input.
        let data = vec![0u8; 100 * 100 * 3];
        let rgb_img = HImage::new(&data, 100, 100, 300, PixelFormat::Rgb24).unwrap();

        // Each call should either succeed or return Err, but never panic
        let _ = canny(&rgb_img, 50.0, 150.0, 3);
        let _ = sobel(&rgb_img, 1, 0, 3);
        let _ = laplacian(&rgb_img, 3);
    }
}
