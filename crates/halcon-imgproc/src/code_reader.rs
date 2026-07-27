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

    // smoke test: verifies no crash on blank input
    #[test]
    fn test_find_qr_code_blank_image() {
        let img = blank_mono8(100, 100);
        let results = find_qr_code(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到 QR 码");
    }

    // smoke test: verifies no crash on blank input
    #[test]
    fn test_find_qr_code_bgr_image() {
        let img = blank_bgr(200, 200);
        let results = find_qr_code(&img).unwrap();
        assert!(results.is_empty(), "空白 BGR 图像不应检测到 QR 码");
    }

    // smoke test: verifies no crash on blank input
    #[test]
    fn test_find_bar_code_blank_image() {
        let img = blank_mono8(100, 100);
        let results = find_bar_code(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到条码");
    }

    // smoke test: verifies no crash on blank input
    #[test]
    fn test_find_bar_code_uniform_white() {
        let img = uniform_gray(200, 200, 255);
        let results = find_bar_code(&img).unwrap();
        assert!(results.is_empty(), "纯白图像不应检测到条码");
    }

    // smoke test: verifies no crash on blank input
    #[test]
    fn test_find_data_matrix_blank_image() {
        let img = blank_mono8(100, 100);
        let results = find_data_matrix(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到 Data Matrix");
    }

    // smoke test: verifies no crash on blank input
    #[test]
    fn test_detect_codes_blank_image() {
        let img = blank_mono8(100, 100);
        let results = detect_codes(&img).unwrap();
        assert!(results.is_empty(), "空白图像不应检测到任何码");
    }

    // smoke test: verifies no crash on blank input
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

    // ---- Helper: convert rxing BitMatrix to a scaled Mono8 HImage with quiet zone ----

    /// Renders a `BitMatrix` into a Mono8 `HImage`.
    ///
    /// Each module is scaled to `scale x scale` pixels and a `quiet_zone`-module
    /// white border is added around the code. The resulting image is large enough
    /// for the detectors to work reliably.
    fn bitmatrix_to_himage(
        bm: &rxing::common::BitMatrix,
        scale: u32,
        quiet_zone: u32,
    ) -> HImage {
        let bm_w = bm.width();
        let bm_h = bm.height();
        let img_w = (bm_w + 2 * quiet_zone) * scale;
        let img_h = (bm_h + 2 * quiet_zone) * scale;

        // Start with all-white (255)
        let mut pixels = vec![255u8; (img_w * img_h) as usize];

        for by in 0..bm_h {
            for bx in 0..bm_w {
                if bm.get(bx, by) {
                    // Black module
                    let px0 = ((bx + quiet_zone) * scale) as usize;
                    let py0 = ((by + quiet_zone) * scale) as usize;
                    for dy in 0..scale as usize {
                        for dx in 0..scale as usize {
                            pixels[(py0 + dy) * img_w as usize + (px0 + dx)] = 0;
                        }
                    }
                }
            }
        }

        HImage::new(&pixels, img_w, img_h, img_w, PixelFormat::Mono8).unwrap()
    }

    // ---- Real correctness tests using rxing encoding + decoding round-trip ----

    #[test]
    fn test_find_bar_code_real() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        let content = "Hello123";
        let writer = MultiFormatWriter::default();
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::CODE_128, 0, 0)
            .expect("Code128 encoding failed");

        // Scale up so the decoder can find it (scale=4, quiet_zone=10)
        let img = bitmatrix_to_himage(&bitmatrix, 4, 10);

        let results = find_bar_code(&img).expect("find_bar_code failed");
        assert!(
            !results.is_empty(),
            "Should detect at least one barcode in the generated image"
        );
        let decoded = &results[0].data;
        assert_eq!(
            decoded, content,
            "Decoded barcode text should match the encoded content"
        );
        assert!(matches!(results[0].code_type, CodeType::BarCode));
    }

    #[test]
    fn test_find_data_matrix_real() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        let content = "DataMatrix Test 42";
        let writer = MultiFormatWriter::default();
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::DATA_MATRIX, 0, 0)
            .expect("DataMatrix encoding failed");

        let img = bitmatrix_to_himage(&bitmatrix, 6, 10);

        let results = find_data_matrix(&img).expect("find_data_matrix failed");
        assert!(
            !results.is_empty(),
            "Should detect at least one Data Matrix in the generated image"
        );
        assert_eq!(
            results[0].data, content,
            "Decoded Data Matrix text should match the encoded content"
        );
        assert!(matches!(results[0].code_type, CodeType::DataMatrix));
    }

    #[test]
    fn test_find_qr_code_real() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        let content = "Hello Halcon";
        let writer = MultiFormatWriter::default();
        // QR code: encode at 0x0 to get minimum size, then scale up
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::QR_CODE, 0, 0)
            .expect("QR code encoding failed");

        // Use the rxing-decoded path (find_qr_code uses OpenCV QRCodeDetector,
        // which may need higher resolution). Scale=8, quiet_zone=4 gives a
        // crisp image the OpenCV detector can handle.
        let img = bitmatrix_to_himage(&bitmatrix, 8, 4);

        let results = find_qr_code(&img).expect("find_qr_code failed");
        assert!(
            !results.is_empty(),
            "Should detect at least one QR code in the generated image"
        );
        assert_eq!(
            results[0].data, content,
            "Decoded QR text should match the encoded content"
        );
        assert!(matches!(results[0].code_type, CodeType::QRCode));
    }

    #[test]
    fn test_detect_codes_finds_qr() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        let content = "detect_codes test";
        let writer = MultiFormatWriter::default();
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::QR_CODE, 0, 0)
            .expect("QR code encoding failed");

        let img = bitmatrix_to_himage(&bitmatrix, 8, 4);

        let results = detect_codes(&img).expect("detect_codes failed");
        // detect_codes tries QR, barcode, and DataMatrix. At minimum the QR
        // detector (OpenCV) should find the code.
        let qr_results: Vec<_> = results
            .iter()
            .filter(|r| matches!(r.code_type, CodeType::QRCode))
            .collect();
        assert!(
            !qr_results.is_empty(),
            "detect_codes should find the QR code via at least one detector"
        );
        assert_eq!(
            qr_results[0].data, content,
            "detect_codes decoded text should match"
        );
    }

    #[test]
    fn test_qr_code_position() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        let content = "position check";
        let writer = MultiFormatWriter::default();
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::QR_CODE, 0, 0)
            .expect("QR code encoding failed");

        let img = bitmatrix_to_himage(&bitmatrix, 8, 4);
        let img_w = img.width() as f64;
        let img_h = img.height() as f64;

        let results = find_qr_code(&img).expect("find_qr_code failed");
        assert!(!results.is_empty(), "Should detect a QR code");

        let center = &results[0].center;
        // The code is centered in the image (the quiet zone is symmetric).
        // Allow generous tolerance: center should be within 30% of image center.
        let cx = img_w / 2.0;
        let cy = img_h / 2.0;
        let tolerance_x = img_w * 0.3;
        let tolerance_y = img_h * 0.3;
        assert!(
            (center.x - cx).abs() < tolerance_x,
            "QR center x={} should be near image center x={} (tolerance={})",
            center.x,
            cx,
            tolerance_x,
        );
        assert!(
            (center.y - cy).abs() < tolerance_y,
            "QR center y={} should be near image center y={} (tolerance={})",
            center.y,
            cy,
            tolerance_y,
        );

        // Also verify corners are present (QR codes report 4 corner points)
        assert!(
            !results[0].corners.is_empty(),
            "QR code result should include corner points"
        );
    }

    #[test]
    fn test_find_bar_code_ean13_real() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        // EAN-13 requires exactly 12 digits (13th is check digit, auto-computed)
        let content = "5901234123457";
        let writer = MultiFormatWriter::default();
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::EAN_13, 0, 0)
            .expect("EAN-13 encoding failed");

        let img = bitmatrix_to_himage(&bitmatrix, 4, 10);

        let results = find_bar_code(&img).expect("find_bar_code failed");
        assert!(
            !results.is_empty(),
            "Should detect an EAN-13 barcode in the generated image"
        );
        assert_eq!(
            results[0].data, content,
            "Decoded EAN-13 text should match the encoded content"
        );
    }

    #[test]
    fn test_detect_codes_finds_barcode() {
        use rxing::{BarcodeFormat, MultiFormatWriter, Writer};

        let content = "DetectMe99";
        let writer = MultiFormatWriter::default();
        let bitmatrix = writer
            .encode(content, &BarcodeFormat::CODE_128, 0, 0)
            .expect("Code128 encoding failed");

        let img = bitmatrix_to_himage(&bitmatrix, 4, 10);

        let results = detect_codes(&img).expect("detect_codes failed");
        let bar_results: Vec<_> = results
            .iter()
            .filter(|r| matches!(r.code_type, CodeType::BarCode))
            .collect();
        assert!(
            !bar_results.is_empty(),
            "detect_codes should find the barcode"
        );
        assert_eq!(
            bar_results[0].data, content,
            "detect_codes barcode decoded text should match"
        );
    }
}
