//! 仿射变换与投影变换
//!
//! 基于 HomMat2D 对图像、区域、轮廓执行几何变换。

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{
    HContour, HContours, HImage, HRegion, HResult, HalconError, HomMat2D, Point2D, Run,
};
use opencv::core::{Mat, Size, CV_64FC1};
use opencv::imgproc;
use opencv::prelude::{MatExprTraitConst, MatTrait};
use serde::{Deserialize, Serialize};

/// 插值方式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interpolation {
    /// 最近邻插值
    NearestNeighbor,
    /// 双线性插值
    Bilinear,
    /// 双三次插值
    Bicubic,
}

impl Interpolation {
    fn to_opencv_flag(self) -> i32 {
        match self {
            Self::NearestNeighbor => imgproc::INTER_NEAREST,
            Self::Bilinear => imgproc::INTER_LINEAR,
            Self::Bicubic => imgproc::INTER_CUBIC,
        }
    }
}

/// 将 OpenCV Error 转为 HalconError
fn cv_err(e: opencv::Error) -> HalconError {
    HalconError::OpenCv(e.to_string())
}

/// 从 HomMat2D 提取 2x3 仿射子矩阵，构造 OpenCV Mat
fn hom_mat2d_to_affine_mat(hom_mat: &HomMat2D) -> HResult<Mat> {
    let m = hom_mat.as_matrix();
    let mut affine = Mat::zeros_size(Size::new(3, 2), CV_64FC1)
        .map_err(cv_err)?
        .to_mat()
        .map_err(cv_err)?;

    *affine.at_2d_mut::<f64>(0, 0).map_err(cv_err)? = m[(0, 0)];
    *affine.at_2d_mut::<f64>(0, 1).map_err(cv_err)? = m[(0, 1)];
    *affine.at_2d_mut::<f64>(0, 2).map_err(cv_err)? = m[(0, 2)];
    *affine.at_2d_mut::<f64>(1, 0).map_err(cv_err)? = m[(1, 0)];
    *affine.at_2d_mut::<f64>(1, 1).map_err(cv_err)? = m[(1, 1)];
    *affine.at_2d_mut::<f64>(1, 2).map_err(cv_err)? = m[(1, 2)];

    Ok(affine)
}

/// 从 HomMat2D 构造 3x3 OpenCV Mat（用于投影变换）
fn hom_mat2d_to_perspective_mat(hom_mat: &HomMat2D) -> HResult<Mat> {
    let m = hom_mat.as_matrix();
    let mut persp = Mat::zeros_size(Size::new(3, 3), CV_64FC1)
        .map_err(cv_err)?
        .to_mat()
        .map_err(cv_err)?;

    for r in 0..3 {
        for c in 0..3 {
            *persp.at_2d_mut::<f64>(r, c).map_err(cv_err)? = m[(r as usize, c as usize)];
        }
    }

    Ok(persp)
}

/// 仿射变换图像
///
/// 使用 HomMat2D 的 2x3 子矩阵对图像执行仿射变换。
/// 输出尺寸与输入相同。
pub fn affine_trans_image(
    image: &HImage,
    hom_mat: &HomMat2D,
    interpolation: Interpolation,
) -> HResult<HImage> {
    affine_trans_image_size(
        image,
        hom_mat,
        interpolation,
        image.width(),
        image.height(),
    )
}

/// 仿射变换图像（指定输出尺寸）
pub fn affine_trans_image_size(
    image: &HImage,
    hom_mat: &HomMat2D,
    interpolation: Interpolation,
    width: u32,
    height: u32,
) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let affine_mat = hom_mat2d_to_affine_mat(hom_mat)?;
    let mut dst = Mat::default();

    imgproc::warp_affine(
        &src,
        &mut dst,
        &affine_mat,
        Size::new(width as i32, height as i32),
        interpolation.to_opencv_flag(),
        opencv::core::BORDER_CONSTANT,
        opencv::core::Scalar::default(),
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&dst)
}

/// 投影变换图像
///
/// 使用完整的 3x3 矩阵执行透视变换。
pub fn projective_trans_image(
    image: &HImage,
    hom_mat: &HomMat2D,
    interpolation: Interpolation,
    width: u32,
    height: u32,
) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let persp_mat = hom_mat2d_to_perspective_mat(hom_mat)?;
    let mut dst = Mat::default();

    imgproc::warp_perspective(
        &src,
        &mut dst,
        &persp_mat,
        Size::new(width as i32, height as i32),
        interpolation.to_opencv_flag(),
        opencv::core::BORDER_CONSTANT,
        opencv::core::Scalar::default(),
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&dst)
}

/// 仿射变换区域
///
/// 将区域中每个像素坐标变换后，重新构建 RLE 区域。
/// 注意：区域坐标系中 run.row = y, run.col = x。
pub fn affine_trans_region(region: &HRegion, hom_mat: &HomMat2D) -> HRegion {
    if region.is_empty() {
        return HRegion::empty();
    }

    // 收集所有变换后的像素坐标
    let mut transformed_pixels: Vec<(i64, i64)> = Vec::new();

    for run in region.runs() {
        for col in run.col_start..=run.col_end {
            let p = Point2D::new(col as f64, run.row as f64);
            let q = hom_mat.transform_point(&p);
            // 四舍五入到最近整数像素
            let new_col = q.x.round() as i64;
            let new_row = q.y.round() as i64;
            // 过滤掉负坐标
            if new_row >= 0 && new_col >= 0 {
                transformed_pixels.push((new_row, new_col));
            }
        }
    }

    if transformed_pixels.is_empty() {
        return HRegion::empty();
    }

    // 按 (row, col) 排序
    transformed_pixels.sort();

    // 从排序的像素坐标重建 runs
    let mut runs: Vec<Run> = Vec::new();
    let mut iter = transformed_pixels.into_iter();
    let (first_row, first_col) = iter.next().unwrap();
    let mut current_row = first_row as u32;
    let mut col_start = first_col as u32;
    let mut col_end = first_col as u32;

    for (row, col) in iter {
        let row = row as u32;
        let col = col as u32;
        if row == current_row && col <= col_end + 1 {
            // 同一行且相邻或重叠
            col_end = col_end.max(col);
        } else {
            runs.push(Run::new(current_row, col_start, col_end));
            current_row = row;
            col_start = col;
            col_end = col;
        }
    }
    runs.push(Run::new(current_row, col_start, col_end));

    HRegion::from_runs(runs)
}

/// 仿射变换轮廓
pub fn affine_trans_contour(contour: &HContour, hom_mat: &HomMat2D) -> HContour {
    let transformed = hom_mat.transform_points(contour.points());
    HContour::from_points(transformed, contour.is_closed())
}

/// 仿射变换轮廓集合
pub fn affine_trans_contours(contours: &HContours, hom_mat: &HomMat2D) -> HContours {
    let mut result = HContours::new();
    for c in contours.contours() {
        result.push(affine_trans_contour(c, hom_mat));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    // --- Region transform tests ---

    #[test]
    fn test_affine_trans_region_identity() {
        let region = HRegion::rectangle(10, 20, 14, 24);
        let m = HomMat2D::identity();
        let result = affine_trans_region(&region, &m);
        assert_eq!(result.area(), region.area());
        assert!(result.contains(10, 20));
        assert!(result.contains(14, 24));
    }

    #[test]
    fn test_affine_trans_region_translate() {
        let region = HRegion::rectangle(0, 0, 2, 2);
        let m = HomMat2D::identity().translate(10.0, 5.0);
        let result = affine_trans_region(&region, &m);
        // Original (col, row) -> translated by (tx=10, ty=5)
        // (0,0) -> (10, 5), (2,2) -> (12, 7)
        assert!(result.contains(5, 10), "should contain (row=5, col=10)");
        assert!(result.contains(7, 12), "should contain (row=7, col=12)");
        assert!(
            !result.contains(0, 0),
            "should not contain original position"
        );
        assert_eq!(result.area(), region.area());
    }

    #[test]
    fn test_affine_trans_region_empty() {
        let region = HRegion::empty();
        let m = HomMat2D::identity().translate(5.0, 5.0);
        let result = affine_trans_region(&region, &m);
        assert!(result.is_empty());
    }

    #[test]
    fn test_affine_trans_region_scale() {
        let region = HRegion::from_runs(vec![Run::new(0, 0, 0)]); // single pixel
        let m = HomMat2D::identity().scale(2.0, 2.0, 0.0, 0.0);
        let result = affine_trans_region(&region, &m);
        // (0,0) scaled by 2 -> (0,0)
        assert!(result.contains(0, 0));
    }

    // --- Contour transform tests ---

    #[test]
    fn test_affine_trans_contour_translate() {
        let contour = HContour::from_points(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(1.0, 0.0),
                Point2D::new(1.0, 1.0),
            ],
            false,
        );
        let m = HomMat2D::identity().translate(10.0, 20.0);
        let result = affine_trans_contour(&contour, &m);
        let pts = result.points();
        assert_eq!(pts.len(), 3);
        assert!((pts[0].x - 10.0).abs() < 1e-10);
        assert!((pts[0].y - 20.0).abs() < 1e-10);
        assert!((pts[1].x - 11.0).abs() < 1e-10);
        assert!((pts[1].y - 20.0).abs() < 1e-10);
        assert!((pts[2].x - 11.0).abs() < 1e-10);
        assert!((pts[2].y - 21.0).abs() < 1e-10);
    }

    #[test]
    fn test_affine_trans_contour_rotate() {
        let contour = HContour::from_points(vec![Point2D::new(1.0, 0.0)], false);
        let m = HomMat2D::identity().rotate(PI / 2.0, 0.0, 0.0);
        let result = affine_trans_contour(&contour, &m);
        let pts = result.points();
        assert!((pts[0].x - 0.0).abs() < 1e-10, "x = {}", pts[0].x);
        assert!((pts[0].y - 1.0).abs() < 1e-10, "y = {}", pts[0].y);
    }

    #[test]
    fn test_affine_trans_contour_preserves_closed() {
        let contour = HContour::from_points(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(1.0, 0.0),
                Point2D::new(0.0, 1.0),
            ],
            true,
        );
        let m = HomMat2D::identity();
        let result = affine_trans_contour(&contour, &m);
        assert!(result.is_closed());
    }

    #[test]
    fn test_affine_trans_contours() {
        let c1 = HContour::from_points(vec![Point2D::new(0.0, 0.0)], false);
        let c2 = HContour::from_points(vec![Point2D::new(5.0, 5.0)], true);
        let mut contours = HContours::new();
        contours.push(c1);
        contours.push(c2);

        let m = HomMat2D::identity().translate(1.0, 2.0);
        let result = affine_trans_contours(&contours, &m);
        assert_eq!(result.len(), 2);
        assert!((result.contours()[0].points()[0].x - 1.0).abs() < 1e-10);
        assert!((result.contours()[0].points()[0].y - 2.0).abs() < 1e-10);
        assert!((result.contours()[1].points()[0].x - 6.0).abs() < 1e-10);
        assert!((result.contours()[1].points()[0].y - 7.0).abs() < 1e-10);
    }

    // --- Image transform tests (require OpenCV, run with `cargo test`) ---

    #[test]
    fn test_affine_trans_image_identity() {
        // Create a simple 10x10 grayscale image
        let data = vec![128u8; 100];
        let image = HImage::new(&data, 10, 10, 10, halcon_core::PixelFormat::Mono8).unwrap();
        let m = HomMat2D::identity();
        let result = affine_trans_image(&image, &m, Interpolation::Bilinear).unwrap();
        assert_eq!(result.width(), 10);
        assert_eq!(result.height(), 10);
        // All pixels should remain 128
        assert_eq!(result.data()[0], 128);
        assert_eq!(result.data()[50], 128);
    }

    #[test]
    fn test_affine_trans_image_size() {
        let data = vec![255u8; 100];
        let image = HImage::new(&data, 10, 10, 10, halcon_core::PixelFormat::Mono8).unwrap();
        let m = HomMat2D::identity();
        let result =
            affine_trans_image_size(&image, &m, Interpolation::NearestNeighbor, 20, 20).unwrap();
        assert_eq!(result.width(), 20);
        assert_eq!(result.height(), 20);
    }

    #[test]
    fn test_projective_trans_image_identity() {
        let data = vec![64u8; 100];
        let image = HImage::new(&data, 10, 10, 10, halcon_core::PixelFormat::Mono8).unwrap();
        let m = HomMat2D::identity();
        let result =
            projective_trans_image(&image, &m, Interpolation::Bilinear, 10, 10).unwrap();
        assert_eq!(result.width(), 10);
        assert_eq!(result.height(), 10);
        assert_eq!(result.data()[0], 64);
    }

    #[test]
    fn test_interpolation_enum() {
        assert_eq!(
            Interpolation::NearestNeighbor.to_opencv_flag(),
            imgproc::INTER_NEAREST
        );
        assert_eq!(
            Interpolation::Bilinear.to_opencv_flag(),
            imgproc::INTER_LINEAR
        );
        assert_eq!(
            Interpolation::Bicubic.to_opencv_flag(),
            imgproc::INTER_CUBIC
        );
    }
}
