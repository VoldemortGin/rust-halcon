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
