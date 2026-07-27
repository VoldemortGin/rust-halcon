//! 轮廓查找与分析

use crate::convert::himage_to_mat;
use halcon_core::{HContour, HContours, HResult, HalconError, HImage, Point2D};
use opencv::core::{Mat, Vector};
use opencv::imgproc;

type VectorOfVectorOfPoint = Vector<Vector<opencv::core::Point>>;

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

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    fn mono8_filled(w: u32, h: u32, val: u8) -> HImage {
        let data = vec![val; (w * h) as usize];
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    /// Draw a filled white rectangle on a black 100x100 image.
    fn draw_rect(data: &mut [u8], w: u32, x1: u32, y1: u32, x2: u32, y2: u32, val: u8) {
        for y in y1..y2 {
            for x in x1..x2 {
                data[(y * w + x) as usize] = val;
            }
        }
    }

    #[test]
    fn test_find_contours_rectangle() {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        // White 40x40 rectangle at (30..70, 30..70)
        draw_rect(&mut data, w, 30, 30, 70, 70, 255);
        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        let contours = find_contours(&img, RetrievalMode::External).unwrap();
        assert!(
            contours.len() >= 1,
            "Should find at least 1 contour, found {}",
            contours.len()
        );

        // The contour perimeter should be roughly 4*40 = 160
        let c = &contours.contours()[0];
        let perim = c.perimeter();
        assert!(
            perim > 120.0 && perim < 200.0,
            "Perimeter should be roughly 160, got {}",
            perim
        );
    }

    #[test]
    fn test_find_contours_two_objects() {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        // Two separate white rectangles with gap between them
        draw_rect(&mut data, w, 5, 5, 25, 25, 255);
        draw_rect(&mut data, w, 60, 60, 90, 90, 255);
        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        let contours = find_contours(&img, RetrievalMode::External).unwrap();
        assert!(
            contours.len() >= 2,
            "Should find at least 2 contours, found {}",
            contours.len()
        );
    }

    #[test]
    fn test_find_contours_no_objects() {
        let img = mono8_filled(100, 100, 0);
        let contours = find_contours(&img, RetrievalMode::External).unwrap();
        assert_eq!(contours.len(), 0, "Uniform black image should have no contours");
    }

    #[test]
    fn test_find_contours_tree_mode() {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        // Outer white rectangle
        draw_rect(&mut data, w, 10, 10, 90, 90, 255);
        // Inner black rectangle (a hole)
        draw_rect(&mut data, w, 30, 30, 70, 70, 0);
        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        let contours = find_contours(&img, RetrievalMode::Tree).unwrap();
        // Should find at least 2 contours: the outer boundary and the inner hole boundary
        assert!(
            contours.len() >= 2,
            "Tree mode on nested rectangles should find >= 2 contours, found {}",
            contours.len()
        );
    }

    #[test]
    fn test_equalize_hist_dimensions() {
        let img = mono8_filled(80, 60, 100);
        let result = equalize_hist(&img).unwrap();

        assert_eq!(result.width(), 80);
        assert_eq!(result.height(), 60);
        assert_eq!(result.format(), PixelFormat::Mono8);

        // Output pixel values should be valid u8 (this is always true for u8,
        // but we verify the data is non-empty and accessible).
        assert!(!result.data().is_empty(), "equalize_hist output should have data");
    }
}
