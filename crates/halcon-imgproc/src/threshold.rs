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
