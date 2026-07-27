//! 阈值处理算法

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HImage, HRegion, HResult, HalconError, PixelFormat};
use opencv::imgproc;

/// 全局阈值二值化
///
/// 输出图像中，原值在 [low, high] 范围内的像素设为 255，其余为 0。
pub fn threshold(image: &HImage, low: u8, high: u8) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }

    let w = image.width();
    let h = image.height();
    let mut out = HImage::zeros(w, h, PixelFormat::Mono8)?;

    for y in 0..h {
        let src = image.row(y)?;
        let dst = out.row_mut(y)?;
        for x in 0..w as usize {
            dst[x] = if src[x] >= low && src[x] <= high {
                255
            } else {
                0
            };
        }
    }
    Ok(out)
}

/// 全局阈值，直接返回 HRegion（更高效，不生成中间图像）
pub fn threshold_to_region(image: &HImage, low: u8, high: u8) -> HResult<HRegion> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }

    let w = image.width();
    let h = image.height();
    let mut runs = Vec::new();

    for y in 0..h {
        let row = image.row(y)?;
        let mut x = 0u32;
        while x < w {
            if row[x as usize] < low || row[x as usize] > high {
                x += 1;
                continue;
            }
            let start = x;
            while x < w && row[x as usize] >= low && row[x as usize] <= high {
                x += 1;
            }
            runs.push(halcon_core::Run::new(y, start, x - 1));
        }
    }

    Ok(HRegion::from_runs(runs))
}

/// Otsu 自动阈值
///
/// 自动计算最佳阈值，返回二值图像和计算得到的阈值。
pub fn otsu_threshold(image: &HImage) -> HResult<(HImage, f64)> {
    let src = himage_to_mat(image)?;
    let mut dst = opencv::core::Mat::default();
    let thresh_val = imgproc::threshold(
        &src,
        &mut dst,
        0.0,
        255.0,
        imgproc::THRESH_BINARY | imgproc::THRESH_OTSU,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let result = mat_to_himage(&dst)?;
    Ok((result, thresh_val))
}

/// 自适应阈值
///
/// - `block_size`: 邻域大小（正奇数）
/// - `constant`: 从均值或加权均值中减去的常数
/// - `use_gaussian`: true 使用高斯加权均值，false 使用简单均值
pub fn adaptive_threshold(
    image: &HImage,
    block_size: i32,
    constant: f64,
    use_gaussian: bool,
) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let mut dst = opencv::core::Mat::default();
    let method = if use_gaussian {
        imgproc::ADAPTIVE_THRESH_GAUSSIAN_C
    } else {
        imgproc::ADAPTIVE_THRESH_MEAN_C
    };
    imgproc::adaptive_threshold(&src, &mut dst, 255.0, method, imgproc::THRESH_BINARY, block_size, constant)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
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

    /// Create a 100x100 image: left half = v_left, right half = v_right
    fn mono8_left_right(w: u32, h: u32, v_left: u8, v_right: u8) -> HImage {
        let stride = w;
        let mut data = vec![0u8; (stride * h) as usize];
        let half = w / 2;
        for y in 0..h {
            for x in 0..w {
                data[(y * stride + x) as usize] = if x < half { v_left } else { v_right };
            }
        }
        HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_threshold_basic() {
        let img = mono8_left_right(100, 100, 50, 200);
        let result = threshold(&img, 100, 255).unwrap();

        assert_eq!(result.width(), 100);
        assert_eq!(result.height(), 100);

        // Left half (value 50) should be 0, right half (value 200) should be 255
        for y in 0..100u32 {
            let row = result.row(y).unwrap();
            for x in 0..50usize {
                assert_eq!(row[x], 0, "left pixel at ({x},{y}) should be 0");
            }
            for x in 50..100usize {
                assert_eq!(row[x], 255, "right pixel at ({x},{y}) should be 255");
            }
        }
    }

    #[test]
    fn test_threshold_to_region() {
        let img = mono8_left_right(100, 100, 50, 200);
        let region = threshold_to_region(&img, 100, 255).unwrap();

        // Right half has 50 columns * 100 rows = 5000 pixels
        assert_eq!(region.area(), 5000);

        // A bright pixel (right half) should be in the region
        assert!(region.contains(0, 50));
        assert!(region.contains(50, 75));

        // A dark pixel (left half) should NOT be in the region
        assert!(!region.contains(0, 0));
        assert!(!region.contains(50, 25));
    }

    #[test]
    fn test_threshold_all_pass() {
        let img = mono8_filled(100, 100, 200);
        let result = threshold(&img, 0, 255).unwrap();

        for y in 0..100u32 {
            let row = result.row(y).unwrap();
            for x in 0..100usize {
                assert_eq!(row[x], 255);
            }
        }
    }

    #[test]
    fn test_threshold_none_pass() {
        let img = mono8_filled(100, 100, 50);
        let result = threshold(&img, 100, 255).unwrap();

        for y in 0..100u32 {
            let row = result.row(y).unwrap();
            for x in 0..100usize {
                assert_eq!(row[x], 0);
            }
        }
    }

    #[test]
    fn test_otsu_threshold() {
        // Bimodal image: top half = 50, bottom half = 200
        let w = 100u32;
        let h = 100u32;
        let stride = w;
        let mut data = vec![0u8; (stride * h) as usize];
        for y in 0..h {
            let val = if y < h / 2 { 50u8 } else { 200u8 };
            for x in 0..w {
                data[(y * stride + x) as usize] = val;
            }
        }
        let img = HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap();

        let (binary, thresh_val) = otsu_threshold(&img).unwrap();

        // Otsu should find a threshold between 50 and 200 (inclusive, since
        // the boundary itself is a valid split point for a bimodal distribution)
        assert!(
            thresh_val >= 50.0 && thresh_val <= 200.0,
            "Otsu threshold {thresh_val} should be between 50 and 200 (inclusive)"
        );

        assert_eq!(binary.width(), w);
        assert_eq!(binary.height(), h);

        // Top half (dark) should be 0, bottom half (bright) should be 255
        for y in 0..50u32 {
            let row = binary.row(y).unwrap();
            for x in 0..w as usize {
                assert_eq!(row[x], 0, "dark region pixel at ({x},{y}) should be 0");
            }
        }
        for y in 50..100u32 {
            let row = binary.row(y).unwrap();
            for x in 0..w as usize {
                assert_eq!(row[x], 255, "bright region pixel at ({x},{y}) should be 255");
            }
        }
    }

    #[test]
    fn test_adaptive_threshold() {
        // Create an image with a gradient to simulate varying illumination
        let w = 100u32;
        let h = 100u32;
        let stride = w;
        let mut data = vec![0u8; (stride * h) as usize];
        for y in 0..h {
            for x in 0..w {
                // Gradient from left (dark) to right (bright)
                data[(y * stride + x) as usize] = ((x as f64 / w as f64) * 255.0) as u8;
            }
        }
        let img = HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap();

        let result = adaptive_threshold(&img, 11, 2.0, true).unwrap();

        assert_eq!(result.width(), w);
        assert_eq!(result.height(), h);
        assert_eq!(result.format(), PixelFormat::Mono8);

        // Verify all output pixels are binary (0 or 255)
        for y in 0..h {
            let row = result.row(y).unwrap();
            for x in 0..w as usize {
                assert!(
                    row[x] == 0 || row[x] == 255,
                    "adaptive threshold output at ({x},{y}) = {} should be 0 or 255",
                    row[x]
                );
            }
        }
    }

    #[test]
    fn test_threshold_to_region_empty() {
        let img = mono8_filled(100, 100, 0);
        let region = threshold_to_region(&img, 100, 255).unwrap();

        assert_eq!(region.area(), 0);
    }
}
