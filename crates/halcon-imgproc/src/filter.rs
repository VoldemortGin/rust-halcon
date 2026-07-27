//! 图像滤波算法

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HImage, HResult, HalconError};
use opencv::core::Size;
use opencv::imgproc;

/// 高斯模糊
///
/// - `ksize`: 核大小（必须为正奇数，如 3, 5, 7）
/// - `sigma`: 高斯标准差（0 表示自动计算）
pub fn gaussian_blur(image: &HImage, ksize: i32, sigma: f64) -> HResult<HImage> {
    validate_kernel_size(ksize)?;
    let src = himage_to_mat(image)?;
    let mut dst = opencv::core::Mat::default();
    imgproc::gaussian_blur_def(
        &src,
        &mut dst,
        Size::new(ksize, ksize),
        sigma,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 中值滤波
///
/// - `ksize`: 核大小（必须为正奇数）
pub fn median_blur(image: &HImage, ksize: i32) -> HResult<HImage> {
    validate_kernel_size(ksize)?;
    let src = himage_to_mat(image)?;
    let mut dst = opencv::core::Mat::default();
    imgproc::median_blur(&src, &mut dst, ksize)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 双边滤波
///
/// - `d`: 滤波器直径（-1 自动计算）
/// - `sigma_color`: 颜色空间标准差
/// - `sigma_space`: 坐标空间标准差
pub fn bilateral_filter(
    image: &HImage,
    d: i32,
    sigma_color: f64,
    sigma_space: f64,
) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let mut dst = opencv::core::Mat::default();
    imgproc::bilateral_filter(
        &src,
        &mut dst,
        d,
        sigma_color,
        sigma_space,
        opencv::core::BORDER_DEFAULT,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 均值滤波
pub fn mean_blur(image: &HImage, ksize: i32) -> HResult<HImage> {
    validate_kernel_size(ksize)?;
    let src = himage_to_mat(image)?;
    let mut dst = opencv::core::Mat::default();
    imgproc::blur(
        &src,
        &mut dst,
        Size::new(ksize, ksize),
        opencv::core::Point::new(-1, -1),
        opencv::core::BORDER_DEFAULT,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

fn validate_kernel_size(ksize: i32) -> HResult<()> {
    if ksize <= 0 || ksize % 2 == 0 {
        return Err(HalconError::InvalidParameter(format!(
            "核大小必须为正奇数, 实际: {}",
            ksize
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    /// Create a Mono8 image filled with a single value
    fn mono8_filled(w: u32, h: u32, val: u8) -> HImage {
        let stride = w;
        let data = vec![val; (stride * h) as usize];
        HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap()
    }

    /// Create a 100x100 checkerboard image alternating between two values
    fn mono8_checkerboard(w: u32, h: u32, v0: u8, v1: u8) -> HImage {
        let stride = w;
        let mut data = vec![0u8; (stride * h) as usize];
        for y in 0..h {
            for x in 0..w {
                data[(y * stride + x) as usize] = if (x + y) % 2 == 0 { v0 } else { v1 };
            }
        }
        HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap()
    }

    /// Compute standard deviation of pixel values
    fn pixel_stddev(image: &HImage) -> f64 {
        let w = image.width();
        let h = image.height();
        let n = (w * h) as f64;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for y in 0..h {
            let row = image.row(y).unwrap();
            for x in 0..w as usize {
                let v = row[x] as f64;
                sum += v;
                sum_sq += v * v;
            }
        }
        let mean = sum / n;
        (sum_sq / n - mean * mean).sqrt()
    }

    #[test]
    fn test_gaussian_blur_smooths_noise() {
        let img = mono8_checkerboard(100, 100, 0, 255);
        let stddev_before = pixel_stddev(&img);

        let blurred = gaussian_blur(&img, 3, 1.0).unwrap();
        let stddev_after = pixel_stddev(&blurred);

        assert!(
            stddev_after < stddev_before,
            "stddev should decrease after blur: before={stddev_before}, after={stddev_after}"
        );
    }

    #[test]
    fn test_gaussian_blur_preserves_uniform() {
        let img = mono8_filled(100, 100, 128);
        let blurred = gaussian_blur(&img, 3, 1.0).unwrap();

        for y in 0..blurred.height() {
            let row = blurred.row(y).unwrap();
            for x in 0..blurred.width() as usize {
                assert!(
                    (row[x] as i16 - 128).unsigned_abs() <= 1,
                    "pixel at ({x},{y}) = {} but expected ~128",
                    row[x]
                );
            }
        }
    }

    #[test]
    fn test_gaussian_blur_dimensions() {
        let img = mono8_filled(100, 100, 42);
        let blurred = gaussian_blur(&img, 5, 1.5).unwrap();

        assert_eq!(blurred.width(), 100);
        assert_eq!(blurred.height(), 100);
        assert_eq!(blurred.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_gaussian_blur_rejects_even_ksize() {
        let img = mono8_filled(10, 10, 128);
        assert!(gaussian_blur(&img, 4, 1.0).is_err());
        assert!(gaussian_blur(&img, 2, 1.0).is_err());
    }

    #[test]
    fn test_median_blur_removes_salt_pepper() {
        // Start with a uniform image and inject salt-and-pepper outliers
        let w = 100u32;
        let h = 100u32;
        let bg = 128u8;
        let mut data = vec![bg; (w * h) as usize];
        // Add salt (255) and pepper (0) at a few scattered positions
        let outlier_positions = [
            (10, 10),
            (20, 30),
            (50, 50),
            (70, 80),
            (90, 90),
        ];
        for &(ox, oy) in &outlier_positions {
            data[oy * w as usize + ox] = 255;
        }
        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        let filtered = median_blur(&img, 3).unwrap();

        // Outlier pixels should be pulled toward the background value
        for &(ox, oy) in &outlier_positions {
            let row = filtered.row(oy as u32).unwrap();
            let v = row[ox];
            assert!(
                (v as i16 - bg as i16).unsigned_abs() < 64,
                "outlier at ({ox},{oy}) should be reduced: got {v}, expected near {bg}"
            );
        }
    }

    #[test]
    fn test_mean_blur_basic() {
        let img = mono8_checkerboard(100, 100, 0, 255);
        let blurred = mean_blur(&img, 3).unwrap();

        assert_eq!(blurred.width(), 100);
        assert_eq!(blurred.height(), 100);
        assert_eq!(blurred.format(), PixelFormat::Mono8);

        // Mean blur should reduce variation
        let stddev_after = pixel_stddev(&blurred);
        let stddev_before = pixel_stddev(&img);
        assert!(stddev_after < stddev_before);
    }

    #[test]
    fn test_bilateral_filter_basic() {
        let img = mono8_filled(100, 100, 100);
        let filtered = bilateral_filter(&img, 5, 75.0, 75.0).unwrap();

        assert_eq!(filtered.width(), 100);
        assert_eq!(filtered.height(), 100);
        assert_eq!(filtered.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_validate_kernel_size() {
        // Should fail
        assert!(validate_kernel_size(0).is_err());
        assert!(validate_kernel_size(-1).is_err());
        assert!(validate_kernel_size(2).is_err());
        assert!(validate_kernel_size(4).is_err());

        // Should succeed
        assert!(validate_kernel_size(1).is_ok());
        assert!(validate_kernel_size(3).is_ok());
        assert!(validate_kernel_size(5).is_ok());
        assert!(validate_kernel_size(7).is_ok());
    }
}
