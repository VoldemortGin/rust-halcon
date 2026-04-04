//! 条码和二维码读取模块
//!
//! 支持 QR Code、1D Barcode 和 Data Matrix 的检测与解码。
//! - QR Code: 使用 OpenCV 的 QRCodeDetector
//! - 1D Barcode / Data Matrix: 使用 rxing (纯 Rust 实现)

use crate::convert::himage_to_mat;
use halcon_core::{HImage, HResult, HalconError, PixelFormat, Point2D};
use opencv::core::{Mat, MatTraitConst, Vector};
use opencv::objdetect::{
    GraphicalCodeDetectorTraitConst, QRCodeDetector,
};
use serde::{Deserialize, Serialize};

/// 码类型
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CodeType {
    QRCode,
    BarCode,
    DataMatrix,
}

/// 单个码的检测与解码结果
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeResult {
    /// 码类型
    pub code_type: CodeType,
    /// 解码后的文本数据
    pub data: String,
    /// 码的角点坐标
    pub corners: Vec<Point2D>,
    /// 码的中心点
    pub center: Point2D,
}

/// 将 HImage 转为 rxing 可用的灰度像素数据
fn image_to_luma_pixels(image: &HImage) -> HResult<(Vec<u8>, u32, u32)> {
    let w = image.width();
    let h = image.height();

    match image.format() {
        PixelFormat::Mono8 => {
            let stride = image.stride() as usize;
            let width = w as usize;
            if stride == width {
                Ok((image.data().to_vec(), w, h))
            } else {
                let mut pixels = Vec::with_capacity(width * h as usize);
                for y in 0..h {
                    let row = image.row(y)?;
                    pixels.extend_from_slice(&row[..width]);
                }
                Ok((pixels, w, h))
            }
        }
        PixelFormat::Bgr24 => {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                let row = image.row(y)?;
                for x in 0..w as usize {
                    let b = row[x * 3] as f32;
                    let g = row[x * 3 + 1] as f32;
                    let r = row[x * 3 + 2] as f32;
                    pixels.push((0.299 * r + 0.587 * g + 0.114 * b) as u8);
                }
            }
            Ok((pixels, w, h))
        }
        PixelFormat::Rgb24 => {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                let row = image.row(y)?;
                for x in 0..w as usize {
                    let r = row[x * 3] as f32;
                    let g = row[x * 3 + 1] as f32;
                    let b = row[x * 3 + 2] as f32;
                    pixels.push((0.299 * r + 0.587 * g + 0.114 * b) as u8);
                }
            }
            Ok((pixels, w, h))
        }
        PixelFormat::Rgba32 | PixelFormat::Bgra32 => {
            let mut pixels = Vec::with_capacity((w * h) as usize);
            let is_rgba = image.format() == PixelFormat::Rgba32;
            for y in 0..h {
                let row = image.row(y)?;
                for x in 0..w as usize {
                    let (r, g, b) = if is_rgba {
                        (row[x * 4] as f32, row[x * 4 + 1] as f32, row[x * 4 + 2] as f32)
                    } else {
                        (row[x * 4 + 2] as f32, row[x * 4 + 1] as f32, row[x * 4] as f32)
                    };
                    pixels.push((0.299 * r + 0.587 * g + 0.114 * b) as u8);
                }
            }
            Ok((pixels, w, h))
        }
        _ => Err(HalconError::UnsupportedFormat(format!(
            "不支持的像素格式用于条码读取: {:?}",
            image.format()
        ))),
    }
}

/// 计算一组点的中心
fn compute_center(corners: &[Point2D]) -> Point2D {
    if corners.is_empty() {
        return Point2D::new(0.0, 0.0);
    }
    let n = corners.len() as f64;
    let sum_x: f64 = corners.iter().map(|p| p.x).sum();
    let sum_y: f64 = corners.iter().map(|p| p.y).sum();
    Point2D::new(sum_x / n, sum_y / n)
}

/// 从 Mat 中提取 Point2D（用于单码检测结果）
fn extract_points_from_mat(points: &Mat) -> HResult<Vec<Point2D>> {
    let total = (points.rows() * points.cols()) as usize;
    if total == 0 {
        return Ok(Vec::new());
    }

    let mut result = Vec::with_capacity(total);
    // points 通常是 1xN 的 CV_32FC2
    for i in 0..total {
        let pt = points
            .at_2d::<opencv::core::Point2f>(0, i as i32)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        result.push(Point2D::new(pt.x as f64, pt.y as f64));
    }
    Ok(result)
}

/// 从 Mat 的某一行提取 Point2D（用于多码检测结果）
fn extract_points_row(points: &Mat, row: i32) -> HResult<Vec<Point2D>> {
    if row >= points.rows() {
        return Ok(Vec::new());
    }

    let cols = points.cols();
    let mut result = Vec::with_capacity(cols as usize);
    for c in 0..cols {
        let pt = points
            .at_2d::<opencv::core::Point2f>(row, c)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        result.push(Point2D::new(pt.x as f64, pt.y as f64));
    }
    Ok(result)
}

/// 使用 rxing 解码图像，仅限指定的码格式
fn decode_with_rxing(
    image: &HImage,
    formats: &[rxing::BarcodeFormat],
    code_type: CodeType,
) -> HResult<Vec<CodeResult>> {
    use rxing::common::HybridBinarizer;
    use rxing::multi::GenericMultipleBarcodeReader;
    use rxing::multi::MultipleBarcodeReader;
    use rxing::{BinaryBitmap, BufferedImageLuminanceSource, MultiFormatReader};

    let (pixels, w, h) = image_to_luma_pixels(image)?;

    // 构造 DynamicImage (Luma8)
    let gray_img = image::GrayImage::from_raw(w, h, pixels).ok_or_else(|| {
        HalconError::Other("无法从像素数据创建灰度图".into())
    })?;
    let dynamic_img = image::DynamicImage::ImageLuma8(gray_img);

    let luma_source = BufferedImageLuminanceSource::new(dynamic_img);
    let mut bitmap = BinaryBitmap::new(HybridBinarizer::new(luma_source));

    let mut hints = std::collections::HashMap::new();
    hints.insert(
        rxing::DecodeHintType::TRY_HARDER,
        rxing::DecodeHintValue::TryHarder(true),
    );
    let format_set: std::collections::HashSet<rxing::BarcodeFormat> =
        formats.iter().copied().collect();
    hints.insert(
        rxing::DecodeHintType::POSSIBLE_FORMATS,
        rxing::DecodeHintValue::PossibleFormats(format_set),
    );

    let reader = MultiFormatReader::default();
    let mut multi_reader = GenericMultipleBarcodeReader::new(reader);

    let rxing_results = match multi_reader.decode_multiple_with_hints(&mut bitmap, &hints) {
        Ok(results) => results,
        Err(_) => return Ok(Vec::new()),
    };

    let mut results = Vec::new();
    for r in &rxing_results {
        let text = r.getText().to_string();
        if text.is_empty() {
            continue;
        }

        let points = r.getPoints();
        let corners: Vec<Point2D> = points
            .iter()
            .map(|pt| Point2D::new(pt.x as f64, pt.y as f64))
            .collect();
        let center = compute_center(&corners);

        results.push(CodeResult {
            code_type: code_type.clone(),
            data: text,
            corners,
            center,
        });
    }

    Ok(results)
}

/// 检测并解码图像中的 QR 码
///
/// 使用 OpenCV 的 QRCodeDetector 进行检测和解码。
/// 返回所有检测到的 QR 码的结果列表。
///
/// # 参数
/// - `image`: 输入图像（支持灰度和彩色）
///
/// # 返回
/// - `Ok(Vec<CodeResult>)`: 检测到的 QR 码列表（可能为空）
/// - `Err(HalconError)`: 处理过程中的错误
pub fn find_qr_code(image: &HImage) -> HResult<Vec<CodeResult>> {
    let mat = himage_to_mat(image)?;

    let detector = QRCodeDetector::default()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // 尝试多码检测
    let mut points = Mat::default();
    let mut decoded_info = Vector::<String>::new();
    let mut straight_qr_codes = Vector::<Mat>::new();

    let found = detector
        .detect_and_decode_multi(&mat, &mut decoded_info, &mut points, &mut straight_qr_codes)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    if !found || decoded_info.is_empty() {
        // 多码检测失败，尝试单码检测
        let mut single_points = Mat::default();
        let mut straight_code = Mat::default();

        let raw_bytes = detector
            .detect_and_decode(&mat, &mut single_points, &mut straight_code)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;

        if raw_bytes.is_empty() {
            return Ok(Vec::new());
        }

        // 将原始字节转为 UTF-8 字符串
        let data = String::from_utf8_lossy(&raw_bytes).to_string();
        if data.is_empty() {
            return Ok(Vec::new());
        }

        let corners = extract_points_from_mat(&single_points)?;
        let center = compute_center(&corners);

        return Ok(vec![CodeResult {
            code_type: CodeType::QRCode,
            data,
            corners,
            center,
        }]);
    }

    // 处理多码检测结果
    let mut results = Vec::new();
    let num_codes = decoded_info.len();

    for i in 0..num_codes {
        let data = decoded_info
            .get(i)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        if data.is_empty() {
            continue;
        }

        // points 矩阵: 每个 QR 码占一行，4 个角点
        let corners = extract_points_row(&points, i as i32)?;
        let center = compute_center(&corners);

        results.push(CodeResult {
            code_type: CodeType::QRCode,
            data,
            corners,
            center,
        });
    }

    Ok(results)
}

/// 检测并解码图像中的 1D 条码
///
/// 使用 rxing 纯 Rust 库进行条码检测和解码。
/// 支持 Code128、Code39、EAN-13、EAN-8、UPC-A、UPC-E、ITF 等格式。
///
/// # 参数
/// - `image`: 输入图像（支持灰度和彩色）
///
/// # 返回
/// - `Ok(Vec<CodeResult>)`: 检测到的条码列表（可能为空）
/// - `Err(HalconError)`: 处理过程中的错误
pub fn find_bar_code(image: &HImage) -> HResult<Vec<CodeResult>> {
    use rxing::BarcodeFormat;

    let formats = [
        BarcodeFormat::CODE_128,
        BarcodeFormat::CODE_39,
        BarcodeFormat::CODE_93,
        BarcodeFormat::EAN_13,
        BarcodeFormat::EAN_8,
        BarcodeFormat::UPC_A,
        BarcodeFormat::UPC_E,
        BarcodeFormat::ITF,
        BarcodeFormat::CODABAR,
    ];

    decode_with_rxing(image, &formats, CodeType::BarCode)
}

/// 检测并解码图像中的 Data Matrix 码
///
/// 使用 rxing 纯 Rust 库进行 Data Matrix 检测和解码。
///
/// # 参数
/// - `image`: 输入图像（支持灰度和彩色）
///
/// # 返回
/// - `Ok(Vec<CodeResult>)`: 检测到的 Data Matrix 码列表（可能为空）
/// - `Err(HalconError)`: 处理过程中的错误
pub fn find_data_matrix(image: &HImage) -> HResult<Vec<CodeResult>> {
    use rxing::BarcodeFormat;

    decode_with_rxing(image, &[BarcodeFormat::DATA_MATRIX], CodeType::DataMatrix)
}

/// 检测图像中的所有类型的码（QR、条码、Data Matrix）
///
/// 依次运行 QR 码、1D 条码和 Data Matrix 检测器，合并所有结果。
///
/// # 参数
/// - `image`: 输入图像（支持灰度和彩色）
///
/// # 返回
/// - `Ok(Vec<CodeResult>)`: 检测到的所有码的列表（可能为空）
/// - `Err(HalconError)`: 处理过程中的错误
pub fn detect_codes(image: &HImage) -> HResult<Vec<CodeResult>> {
    let mut all_results = Vec::new();

    // QR Code 检测
    if let Ok(mut results) = find_qr_code(image) {
        all_results.append(&mut results);
    }

    // 1D Barcode 检测
    if let Ok(mut results) = find_bar_code(image) {
        all_results.append(&mut results);
    }

    // Data Matrix 检测
    if let Ok(mut results) = find_data_matrix(image) {
        all_results.append(&mut results);
    }

    Ok(all_results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::{HImage, PixelFormat};

    fn blank_mono8(w: u32, h: u32) -> HImage {
        HImage::zeros(w, h, PixelFormat::Mono8).unwrap()
    }

    fn blank_bgr(w: u32, h: u32) -> HImage {
        HImage::zeros(w, h, PixelFormat::Bgr24).unwrap()
    }

    fn uniform_gray(w: u32, h: u32, value: u8) -> HImage {
        let stride = w;
        let data = vec![value; (stride * h) as usize];
        HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_find_qr_code_blank_image() {
        let img = blank_mono8(100, 100);
        let results = find_qr_code(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到 QR 码");
    }

    #[test]
    fn test_find_qr_code_bgr_image() {
        let img = blank_bgr(200, 200);
        let results = find_qr_code(&img).unwrap();
        assert!(results.is_empty(), "空白 BGR 图像不应检测到 QR 码");
    }

    #[test]
    fn test_find_bar_code_blank_image() {
        let img = blank_mono8(100, 100);
        let results = find_bar_code(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到条码");
    }

    #[test]
    fn test_find_bar_code_uniform_white() {
        let img = uniform_gray(200, 200, 255);
        let results = find_bar_code(&img).unwrap();
        assert!(results.is_empty(), "纯白图像不应检测到条码");
    }

    #[test]
    fn test_find_data_matrix_blank_image() {
        let img = blank_mono8(100, 100);
        let results = find_data_matrix(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到 Data Matrix");
    }

    #[test]
    fn test_detect_codes_blank_image() {
        let img = blank_mono8(100, 100);
        let results = detect_codes(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到任何码");
    }

    #[test]
    fn test_detect_codes_bgr_image() {
        let img = blank_bgr(150, 150);
        let results = detect_codes(&img).unwrap();
        assert!(results.is_empty(), "空白 BGR 图像不应检测到任何码");
    }

    #[test]
    fn test_compute_center_empty() {
        let center = compute_center(&[]);
        assert_eq!(center.x, 0.0);
        assert_eq!(center.y, 0.0);
    }

    #[test]
    fn test_compute_center_points() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(10.0, 0.0),
            Point2D::new(10.0, 10.0),
            Point2D::new(0.0, 10.0),
        ];
        let center = compute_center(&points);
        assert!((center.x - 5.0).abs() < 1e-10);
        assert!((center.y - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_code_result_serialization() {
        let result = CodeResult {
            code_type: CodeType::QRCode,
            data: "hello".to_string(),
            corners: vec![Point2D::new(1.0, 2.0), Point2D::new(3.0, 4.0)],
            center: Point2D::new(2.0, 3.0),
        };
        let json = serde_json::to_string(&result).unwrap();
        let deserialized: CodeResult = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.data, "hello");
        assert_eq!(deserialized.corners.len(), 2);
    }

    #[test]
    fn test_image_to_luma_pixels_mono8() {
        let img = uniform_gray(10, 10, 128);
        let (pixels, w, h) = image_to_luma_pixels(&img).unwrap();
        assert_eq!(w, 10);
        assert_eq!(h, 10);
        assert_eq!(pixels.len(), 100);
        assert!(pixels.iter().all(|&p| p == 128));
    }

    #[test]
    fn test_image_to_luma_pixels_bgr() {
        let img = blank_bgr(10, 10);
        let (pixels, w, h) = image_to_luma_pixels(&img).unwrap();
        assert_eq!(w, 10);
        assert_eq!(h, 10);
        assert_eq!(pixels.len(), 100);
        assert!(pixels.iter().all(|&p| p == 0));
    }
}
