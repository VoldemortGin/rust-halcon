//! Hough 变换：直线检测与圆检测

use crate::convert::himage_to_mat;
use halcon_core::geometry::{Circle2D, Line2D, LineSegment2D};
use halcon_core::{HImage, HResult, HalconError, PixelFormat, Point2D};
use opencv::core::{Mat, MatTraitConst, Vec2f, Vec3f, Vec4i};
use opencv::imgproc;

/// Hough 圆检测使用的方法
#[derive(Debug, Clone, Copy)]
pub enum HoughCircleMethod {
    /// HOUGH_GRADIENT（标准方法）
    Gradient,
    /// HOUGH_GRADIENT_ALT（更精确，OpenCV 4.x）
    GradientAlt,
}

impl HoughCircleMethod {
    fn to_cv(self) -> i32 {
        match self {
            Self::Gradient => imgproc::HOUGH_GRADIENT,
            Self::GradientAlt => imgproc::HOUGH_GRADIENT_ALT,
        }
    }
}

/// 标准 Hough 直线变换
///
/// 输入：二值边缘图（Mono8，非零 = 边缘）
///
/// - `rho_resolution`: 累加器距离分辨率（像素），通常 1.0
/// - `theta_resolution`: 累加器角度分辨率（弧度），通常 PI/180
/// - `threshold`: 累加器阈值
///
/// 返回 `Line2D`（ax + by + c = 0 形式）
pub fn hough_lines(
    image: &HImage,
    rho_resolution: f64,
    theta_resolution: f64,
    threshold: u32,
) -> HResult<Vec<Line2D>> {
    let src = himage_to_mat(image)?;
    let mut lines_mat = Mat::default();

    imgproc::hough_lines(
        &src,
        &mut lines_mat,
        rho_resolution,
        theta_resolution,
        threshold as i32,
        0.0,  // srn
        0.0,  // stn
        0.0,  // min_theta
        std::f64::consts::PI, // max_theta
        false, // use_edgeval
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let count = lines_mat.rows() as usize;
    let mut result = Vec::with_capacity(count);

    for i in 0..count {
        let line: Vec2f = *lines_mat
            .at_2d(i as i32, 0)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        let rho = line[0] as f64;
        let theta = line[1] as f64;

        // rho = x*cos(theta) + y*sin(theta)  =>  cos(theta)*x + sin(theta)*y - rho = 0
        let a = theta.cos();
        let b = theta.sin();
        let c = -rho;

        result.push(Line2D { a, b, c });
    }

    Ok(result)
}

/// 概率 Hough 直线变换（返回有限线段）
///
/// - `rho_resolution`: 累加器距离分辨率（像素），通常 1.0
/// - `theta_resolution`: 累加器角度分辨率（弧度），通常 PI/180
/// - `threshold`: 累加器阈值
/// - `min_length`: 最小线段长度
/// - `max_gap`: 线段内点之间的最大间隔
pub fn hough_line_segments(
    image: &HImage,
    rho_resolution: f64,
    theta_resolution: f64,
    threshold: u32,
    min_length: f64,
    max_gap: f64,
) -> HResult<Vec<LineSegment2D>> {
    let src = himage_to_mat(image)?;
    let mut lines_mat = Mat::default();

    imgproc::hough_lines_p(
        &src,
        &mut lines_mat,
        rho_resolution,
        theta_resolution,
        threshold as i32,
        min_length,
        max_gap,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let count = lines_mat.rows() as usize;
    let mut result = Vec::with_capacity(count);

    for i in 0..count {
        let seg: Vec4i = *lines_mat
            .at(i as i32)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        result.push(LineSegment2D::new(
            Point2D::new(seg[0] as f64, seg[1] as f64),
            Point2D::new(seg[2] as f64, seg[3] as f64),
        ));
    }

    Ok(result)
}

/// Hough 圆变换
///
/// 输入：灰度 Mono8 图像（内部自动执行 Canny 边缘检测）
///
/// - `method`: 检测方法
/// - `dp`: 累加器分辨率与图像分辨率的反比
/// - `min_dist`: 检测到的圆心之间的最小距离
/// - `param1`: Canny 高阈值
/// - `param2`: 累加器阈值
/// - `min_radius`: 最小圆半径
/// - `max_radius`: 最大圆半径
pub fn hough_circles(
    image: &HImage,
    method: HoughCircleMethod,
    dp: f64,
    min_dist: f64,
    param1: f64,
    param2: f64,
    min_radius: i32,
    max_radius: i32,
) -> HResult<Vec<Circle2D>> {
    let src = himage_to_mat(image)?;
    let mut circles_mat = Mat::default();

    imgproc::hough_circles(
        &src,
        &mut circles_mat,
        method.to_cv(),
        dp,
        min_dist,
        param1,
        param2,
        min_radius,
        max_radius,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let count = circles_mat.cols() as usize;
    let mut result = Vec::with_capacity(count);

    for i in 0..count {
        let c: Vec3f = *circles_mat
            .at(i as i32)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        result.push(Circle2D::new(
            Point2D::new(c[0] as f64, c[1] as f64),
            c[2] as f64,
        ));
    }

    Ok(result)
}

/// Hough 累加器可视化（纯 Rust 实现）
///
/// 返回 (rho, theta) 参数空间的累加器图像，用于调试/可视化。
/// 输入：二值边缘图（Mono8，非零 = 边缘）。
///
/// - `rho_resolution`: 距离分辨率（像素）
/// - `theta_resolution`: 角度分辨率（弧度）
///
/// 返回 Mono8 图像，宽度 = theta 步数，高度 = rho 步数，值归一化至 0-255。
pub fn hough_line_accumulator(
    image: &HImage,
    rho_resolution: f64,
    theta_resolution: f64,
) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }
    if rho_resolution <= 0.0 || theta_resolution <= 0.0 {
        return Err(HalconError::InvalidParameter(
            "rho_resolution and theta_resolution must be positive".into(),
        ));
    }

    let w = image.width() as usize;
    let h = image.height() as usize;

    // rho 的最大值 = 对角线长度
    let diag = ((w * w + h * h) as f64).sqrt();
    // rho 的范围是 [-diag, diag]，所以 bin 数 = 2 * diag / rho_resolution
    let num_rho = (2.0 * diag / rho_resolution).ceil() as usize + 1;
    let num_theta = (std::f64::consts::PI / theta_resolution).ceil() as usize;

    if num_rho == 0 || num_theta == 0 {
        return Err(HalconError::InvalidParameter(
            "Resolution too coarse for image size".into(),
        ));
    }

    // 预计算 cos/sin 表
    let cos_table: Vec<f64> = (0..num_theta)
        .map(|t| (t as f64 * theta_resolution).cos())
        .collect();
    let sin_table: Vec<f64> = (0..num_theta)
        .map(|t| (t as f64 * theta_resolution).sin())
        .collect();

    // 累加器
    let mut accumulator = vec![0u32; num_rho * num_theta];

    let stride = image.stride() as usize;
    let data = image.data();

    for y in 0..h {
        let row_offset = y * stride;
        for x in 0..w {
            if data[row_offset + x] == 0 {
                continue;
            }
            let xf = x as f64;
            let yf = y as f64;
            for t in 0..num_theta {
                let rho = xf * cos_table[t] + yf * sin_table[t];
                let rho_idx = ((rho + diag) / rho_resolution).round() as usize;
                if rho_idx < num_rho {
                    accumulator[rho_idx * num_theta + t] += 1;
                }
            }
        }
    }

    // 找最大值用于归一化
    let max_val = accumulator.iter().copied().max().unwrap_or(1).max(1);

    // 生成 Mono8 图像
    let out_w = num_theta as u32;
    let out_h = num_rho as u32;
    let out_stride = out_w;
    let mut out_data = vec![0u8; (out_stride * out_h) as usize];

    for (i, &val) in accumulator.iter().enumerate() {
        out_data[i] = ((val as f64 / max_val as f64) * 255.0).round() as u8;
    }

    HImage::new(&out_data, out_w, out_h, out_stride, PixelFormat::Mono8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// 创建带有一条水平线的测试图像
    fn make_horizontal_line_image(width: u32, height: u32, line_y: u32) -> HImage {
        let mut img = HImage::zeros(width, height, PixelFormat::Mono8).unwrap();
        let row = img.row_mut(line_y).unwrap();
        for pixel in row.iter_mut() {
            *pixel = 255;
        }
        img
    }

    /// 创建带有圆的测试图像（中点画圆法）
    fn make_circle_image(width: u32, height: u32, cx: i32, cy: i32, r: i32) -> HImage {
        let mut img = HImage::zeros(width, height, PixelFormat::Mono8).unwrap();
        let data = img.data_mut();
        let stride = width as usize;

        let set_pixel = |data: &mut [u8], x: i32, y: i32| {
            if x >= 0 && x < width as i32 && y >= 0 && y < height as i32 {
                data[y as usize * stride + x as usize] = 255;
            }
        };

        // Bresenham circle drawing
        let mut x = 0i32;
        let mut y = r;
        let mut d = 3 - 2 * r;

        while x <= y {
            // 8 octants
            set_pixel(data, cx + x, cy + y);
            set_pixel(data, cx - x, cy + y);
            set_pixel(data, cx + x, cy - y);
            set_pixel(data, cx - x, cy - y);
            set_pixel(data, cx + y, cy + x);
            set_pixel(data, cx - y, cy + x);
            set_pixel(data, cx + y, cy - x);
            set_pixel(data, cx - y, cy - x);

            if d < 0 {
                d += 4 * x + 6;
            } else {
                d += 4 * (x - y) + 10;
                y -= 1;
            }
            x += 1;
        }

        img
    }

    #[test]
    fn test_hough_lines_detects_horizontal_line() {
        let img = make_horizontal_line_image(200, 200, 100);
        let lines = hough_lines(&img, 1.0, PI / 180.0, 50).unwrap();

        assert!(!lines.is_empty(), "Should detect at least one line");

        // For a horizontal line at y=100:
        // rho = x*cos(theta) + y*sin(theta), theta ~ PI/2 => rho ~ 100
        // Line2D: a = cos(theta) ~ 0, b = sin(theta) ~ 1, c = -rho ~ -100
        let found = lines.iter().any(|l| {
            // b should be close to 1 (theta ~ PI/2), c should be close to -100
            (l.b.abs() - 1.0).abs() < 0.1 && (l.c + 100.0).abs() < 5.0
        });
        assert!(found, "Should detect horizontal line near y=100, got: {:?}", lines);
    }

    #[test]
    fn test_hough_line_segments_returns_endpoints() {
        let img = make_horizontal_line_image(200, 200, 100);
        let segments = hough_line_segments(&img, 1.0, PI / 180.0, 50, 30.0, 10.0).unwrap();

        assert!(!segments.is_empty(), "Should detect at least one segment");

        let found = segments.iter().any(|s| {
            // Y coordinates of both endpoints should be near 100
            (s.start.y - 100.0).abs() < 5.0 && (s.end.y - 100.0).abs() < 5.0
        });
        assert!(found, "Segment endpoints should be near y=100, got: {:?}", segments);
    }

    #[test]
    fn test_hough_circles_detects_circle() {
        let img = make_circle_image(200, 200, 100, 100, 40);

        let circles = hough_circles(
            &img,
            HoughCircleMethod::Gradient,
            1.0,
            50.0,
            200.0,
            15.0,
            30,
            60,
        )
        .unwrap();

        assert!(!circles.is_empty(), "Should detect at least one circle");

        let found = circles.iter().any(|c| {
            (c.center.x - 100.0).abs() < 10.0
                && (c.center.y - 100.0).abs() < 10.0
                && (c.radius - 40.0).abs() < 10.0
        });
        assert!(
            found,
            "Should detect circle near (100,100) r=40, got: {:?}",
            circles
        );
    }

    #[test]
    fn test_hough_line_accumulator_dimensions() {
        let img = make_horizontal_line_image(100, 100, 50);
        let acc = hough_line_accumulator(&img, 1.0, PI / 180.0).unwrap();

        assert_eq!(acc.format(), PixelFormat::Mono8);
        // theta bins = ceil(PI / (PI/180)) = 180
        assert_eq!(acc.width(), 180);
        // rho bins depend on diagonal: diag = sqrt(10000+10000) ~ 141.42
        // num_rho = ceil(2 * 141.42 / 1.0) + 1 = 284
        let diag = (100.0f64 * 100.0 + 100.0 * 100.0).sqrt();
        let expected_rho = (2.0 * diag / 1.0).ceil() as u32 + 1;
        assert_eq!(acc.height(), expected_rho);

        // The accumulator should have non-zero values
        let has_nonzero = acc.data().iter().any(|&v| v > 0);
        assert!(has_nonzero, "Accumulator should have non-zero entries");
    }
}
