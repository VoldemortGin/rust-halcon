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

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    fn mono8_filled(w: u32, h: u32, val: u8) -> HImage {
        let data = vec![val; (w * h) as usize];
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    fn count_white(img: &HImage) -> usize {
        img.data().iter().filter(|&&v| v == 255).count()
    }

    #[test]
    fn test_dilate_expands_white() {
        // Black image with a single white pixel at center (50, 50)
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        data[(50 * w + 50) as usize] = 255;
        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        let result = dilate(&img, 3, KernelShape::Rect, 1).unwrap();

        // Center should still be white
        assert_eq!(result.row(50).unwrap()[50], 255);

        // Some neighbors should now be white too
        let white_count = count_white(&result);
        assert!(
            white_count > 1,
            "Dilation should expand the single white pixel, got {} white pixels",
            white_count
        );
    }

    #[test]
    fn test_erode_shrinks_white() {
        // Black image with a 20x20 white square at (40..60, 40..60)
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        for y in 40..60 {
            for x in 40..60 {
                data[(y * w + x) as usize] = 255;
            }
        }
        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        let original_white = count_white(&img);
        let result = erode(&img, 3, KernelShape::Rect, 1).unwrap();
        let eroded_white = count_white(&result);

        assert!(
            eroded_white < original_white,
            "Erosion should shrink white area: {} -> {}",
            original_white,
            eroded_white
        );
        assert!(eroded_white > 0, "Erosion should not remove the entire 20x20 square");
    }

    #[test]
    fn test_dilate_then_erode_approximate_original() {
        // A moderately sized white square on black background
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];
        for y in 30..70 {
            for x in 30..70 {
                data[(y * w + x) as usize] = 255;
            }
        }
        let original = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();
        let original_white = count_white(&original);

        // Closing = dilate then erode
        let dilated = dilate(&original, 3, KernelShape::Rect, 1).unwrap();
        let restored = erode(&dilated, 3, KernelShape::Rect, 1).unwrap();
        let restored_white = count_white(&restored);

        // For a convex shape, closing should approximately preserve the area
        let diff = (restored_white as i64 - original_white as i64).unsigned_abs();
        assert!(
            diff < (original_white as u64 / 10),
            "Closing should approximately preserve shape: original={}, restored={}, diff={}",
            original_white,
            restored_white,
            diff
        );
    }

    #[test]
    fn test_opening_removes_small_noise() {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];

        // Large white block (30x30) at (35..65, 35..65)
        for y in 35..65 {
            for x in 35..65 {
                data[(y * w + x) as usize] = 255;
            }
        }

        // Isolated noise pixels (single white pixels scattered in black region)
        let noise_positions = [(10, 10), (10, 90), (90, 10), (90, 90), (5, 50)];
        for &(ny, nx) in &noise_positions {
            data[ny * w as usize + nx] = 255;
        }

        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();
        let result = opening(&img, 3, KernelShape::Rect).unwrap();

        // Noise pixels should be removed
        for &(ny, nx) in &noise_positions {
            assert_eq!(
                result.row(ny as u32).unwrap()[nx],
                0,
                "Noise pixel at ({}, {}) should be removed by opening",
                ny,
                nx
            );
        }

        // Large block should still have significant white area
        let result_white = count_white(&result);
        assert!(
            result_white > 500,
            "Opening should preserve large block, got {} white pixels",
            result_white
        );
    }

    #[test]
    fn test_closing_fills_small_holes() {
        let (w, h) = (100u32, 100u32);
        let mut data = vec![0u8; (w * h) as usize];

        // Large white block (30x30)
        for y in 35..65 {
            for x in 35..65 {
                data[(y * w + x) as usize] = 255;
            }
        }

        // Punch a few isolated black pixels (holes) in the white block
        let hole_positions = [(50, 50), (45, 45), (55, 55), (48, 52)];
        for &(hy, hx) in &hole_positions {
            data[hy * w as usize + hx] = 0;
        }

        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();
        let result = closing(&img, 3, KernelShape::Rect).unwrap();

        // Holes should be filled
        for &(hy, hx) in &hole_positions {
            assert_eq!(
                result.row(hy as u32).unwrap()[hx],
                255,
                "Hole at ({}, {}) should be filled by closing",
                hy,
                hx
            );
        }
    }

    #[test]
    fn test_top_hat_basic() {
        let img = mono8_filled(100, 100, 128);
        let result = top_hat(&img, 5, KernelShape::Rect).unwrap();
        assert_eq!(result.width(), 100);
        assert_eq!(result.height(), 100);
        assert_eq!(result.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_black_hat_basic() {
        let img = mono8_filled(100, 100, 128);
        let result = black_hat(&img, 5, KernelShape::Rect).unwrap();
        assert_eq!(result.width(), 100);
        assert_eq!(result.height(), 100);
        assert_eq!(result.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_morphology_preserves_dimensions() {
        let img = mono8_filled(80, 60, 100);

        let ops: Vec<(&str, HImage)> = vec![
            ("dilate", dilate(&img, 3, KernelShape::Rect, 1).unwrap()),
            ("erode", erode(&img, 3, KernelShape::Rect, 1).unwrap()),
            ("opening", opening(&img, 3, KernelShape::Rect).unwrap()),
            ("closing", closing(&img, 3, KernelShape::Rect).unwrap()),
            ("top_hat", top_hat(&img, 3, KernelShape::Rect).unwrap()),
            ("black_hat", black_hat(&img, 3, KernelShape::Rect).unwrap()),
        ];

        for (name, result) in &ops {
            assert_eq!(result.width(), 80, "{} changed width", name);
            assert_eq!(result.height(), 60, "{} changed height", name);
            assert_eq!(result.format(), PixelFormat::Mono8, "{} changed format", name);
        }
    }
}
