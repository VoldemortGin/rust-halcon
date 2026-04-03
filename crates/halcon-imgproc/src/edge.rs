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
