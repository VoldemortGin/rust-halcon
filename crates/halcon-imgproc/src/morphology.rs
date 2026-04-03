//! 形态学操作

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HImage, HResult, HalconError};
use opencv::core::{Mat, Size, BORDER_CONSTANT};
use opencv::imgproc;

/// 结构元素形状
#[derive(Debug, Clone, Copy)]
pub enum KernelShape {
    /// 矩形
    Rect,
    /// 十字形
    Cross,
    /// 椭圆形
    Ellipse,
}

impl KernelShape {
    fn to_opencv(self) -> i32 {
        match self {
            Self::Rect => imgproc::MORPH_RECT,
            Self::Cross => imgproc::MORPH_CROSS,
            Self::Ellipse => imgproc::MORPH_ELLIPSE,
        }
    }
}

/// 创建结构元素
fn create_kernel(shape: KernelShape, ksize: i32) -> HResult<Mat> {
    imgproc::get_structuring_element(shape.to_opencv(), Size::new(ksize, ksize), opencv::core::Point::new(-1, -1))
        .map_err(|e| HalconError::OpenCv(e.to_string()))
}

/// 膨胀
pub fn dilate(image: &HImage, ksize: i32, shape: KernelShape, iterations: i32) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let kernel = create_kernel(shape, ksize)?;
    let mut dst = Mat::default();
    imgproc::dilate(
        &src,
        &mut dst,
        &kernel,
        opencv::core::Point::new(-1, -1),
        iterations,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()
            .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 腐蚀
pub fn erode(image: &HImage, ksize: i32, shape: KernelShape, iterations: i32) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let kernel = create_kernel(shape, ksize)?;
    let mut dst = Mat::default();
    imgproc::erode(
        &src,
        &mut dst,
        &kernel,
        opencv::core::Point::new(-1, -1),
        iterations,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()
            .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 开运算（先腐蚀后膨胀）—— 去除小的噪声点
pub fn opening(image: &HImage, ksize: i32, shape: KernelShape) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let kernel = create_kernel(shape, ksize)?;
    let mut dst = Mat::default();
    imgproc::morphology_ex(
        &src,
        &mut dst,
        imgproc::MORPH_OPEN,
        &kernel,
        opencv::core::Point::new(-1, -1),
        1,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()
            .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 闭运算（先膨胀后腐蚀）—— 填充小的空洞
pub fn closing(image: &HImage, ksize: i32, shape: KernelShape) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let kernel = create_kernel(shape, ksize)?;
    let mut dst = Mat::default();
    imgproc::morphology_ex(
        &src,
        &mut dst,
        imgproc::MORPH_CLOSE,
        &kernel,
        opencv::core::Point::new(-1, -1),
        1,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()
            .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 顶帽变换 = 原图 - 开运算 —— 提取比背景亮的小区域
pub fn top_hat(image: &HImage, ksize: i32, shape: KernelShape) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let kernel = create_kernel(shape, ksize)?;
    let mut dst = Mat::default();
    imgproc::morphology_ex(
        &src,
        &mut dst,
        imgproc::MORPH_TOPHAT,
        &kernel,
        opencv::core::Point::new(-1, -1),
        1,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()
            .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}

/// 黑帽变换 = 闭运算 - 原图 —— 提取比背景暗的小区域
pub fn black_hat(image: &HImage, ksize: i32, shape: KernelShape) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let kernel = create_kernel(shape, ksize)?;
    let mut dst = Mat::default();
    imgproc::morphology_ex(
        &src,
        &mut dst,
        imgproc::MORPH_BLACKHAT,
        &kernel,
        opencv::core::Point::new(-1, -1),
        1,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()
            .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    mat_to_himage(&dst)
}
