//! 轮廓查找与分析

use crate::convert::himage_to_mat;
use halcon_core::{HContour, HContours, HResult, HalconError, HImage, Point2D};
use opencv::core::{Mat, Vector};
use opencv::imgproc;
use opencv::types::VectorOfVectorOfPoint;

/// 轮廓查找模式
#[derive(Debug, Clone, Copy)]
pub enum RetrievalMode {
    /// 只检测最外层轮廓
    External,
    /// 检测所有轮廓，无层级
    List,
    /// 检测所有轮廓，两层层级
    CComp,
    /// 检测所有轮廓，完整层级树
    Tree,
}

impl RetrievalMode {
    fn to_opencv(self) -> i32 {
        match self {
            Self::External => imgproc::RETR_EXTERNAL,
            Self::List => imgproc::RETR_LIST,
            Self::CComp => imgproc::RETR_CCOMP,
            Self::Tree => imgproc::RETR_TREE,
        }
    }
}

/// 从二值图像中查找轮廓
///
/// 输入应该是二值图像（0 和 255）。
pub fn find_contours(image: &HImage, mode: RetrievalMode) -> HResult<HContours> {
    let src = himage_to_mat(image)?;
    let mut cv_contours = VectorOfVectorOfPoint::new();
    let mut hierarchy = Mat::default();

    imgproc::find_contours_with_hierarchy(
        &src,
        &mut cv_contours,
        &mut hierarchy,
        mode.to_opencv(),
        imgproc::CHAIN_APPROX_SIMPLE,
        opencv::core::Point::new(0, 0),
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut contours = HContours::new();
    for i in 0..cv_contours.len() {
        let cv_contour = cv_contours.get(i).map_err(|e| HalconError::OpenCv(e.to_string()))?;
        let mut points = Vec::with_capacity(cv_contour.len());
        for j in 0..cv_contour.len() {
            let pt = cv_contour.get(j).map_err(|e| HalconError::OpenCv(e.to_string()))?;
            points.push(Point2D::new(pt.x as f64, pt.y as f64));
        }
        contours.push(HContour::from_points(points, true));
    }

    Ok(contours)
}

/// 直方图均衡化
pub fn equalize_hist(image: &HImage) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let mut dst = Mat::default();
    imgproc::equalize_hist(&src, &mut dst)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    crate::convert::mat_to_himage(&dst)
}
