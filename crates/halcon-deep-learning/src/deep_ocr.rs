//! Deep OCR — text detection and recognition
//!
//! Two-stage pipeline:
//! 1. Text detection: localize text regions in the image
//! 2. Text recognition: read characters from detected regions (CTC-based)

use halcon_core::{HImage, HResult, HalconError, Point2D};
use serde::{Deserialize, Serialize};

use crate::preprocess::preprocess_image;
use crate::runtime::DLModel;
use crate::{BBox, DLModelType};

/// Default character set for CTC decoding (index 0 = blank/CTC)
pub const DEFAULT_CHARSET: &str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ ";

/// A single detected text region
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextRegion {
    pub bbox: BBox,
    /// Oriented polygon corners (4 points for rotated text)
    pub polygon: Vec<Point2D>,
    /// Recognized text (empty until recognition stage)
    pub text: String,
    /// Recognition confidence
    pub confidence: f32,
}

/// Full OCR result for an image
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepOcrResult {
    pub text_regions: Vec<TextRegion>,
    /// All recognized text concatenated (regions joined by newline)
    pub full_text: String,
}

/// Run full OCR pipeline (detection + recognition).
///
/// - `detection_model`: text detection model (e.g., DBNet, EAST, CRAFT)
/// - `recognition_model`: text recognition model (e.g., CRNN)
pub fn deep_ocr(
    detection_model: &DLModel,
    recognition_model: &DLModel,
    image: &HImage,
    detection_threshold: f32,
) -> HResult<DeepOcrResult> {
    if detection_model.model_type() != DLModelType::OCRDetection {
        return Err(HalconError::InvalidParameter(format!(
            "Expected OCRDetection model, got {:?}",
            detection_model.model_type()
        )));
    }
    if recognition_model.model_type() != DLModelType::OCRRecognition {
        return Err(HalconError::InvalidParameter(format!(
            "Expected OCRRecognition model, got {:?}",
            recognition_model.model_type()
        )));
    }

    // Step 1: Detect text regions
    let mut text_regions = detect_text(detection_model, image, detection_threshold)?;

    // Step 2: Recognize text in each region
    for region in &mut text_regions {
        match recognize_text(recognition_model, image, region) {
            Ok(text) => {
                region.text = text;
            }
            Err(_) => {
                // Recognition failed for this region, leave text empty
            }
        }
    }

    // Build full text
    let full_text = text_regions
        .iter()
        .filter(|r| !r.text.is_empty())
        .map(|r| r.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    Ok(DeepOcrResult {
        text_regions,
        full_text,
    })
}

/// Run text detection only.
///
/// Supports:
/// - **DBNet/general**: output `[1, 1, H, W]` probability map — threshold, find contours, min-area rect
/// - **EAST-style**: output `[1, 5, H/4, W/4]` (4 distances + 1 angle per cell)
/// - **Box format fallback**: treat as detection output with bounding boxes
pub fn detect_text(
    model: &DLModel,
    image: &HImage,
    threshold: f32,
) -> HResult<Vec<TextRegion>> {
    if model.model_type() != DLModelType::OCRDetection {
        return Err(HalconError::InvalidParameter(format!(
            "Expected OCRDetection model, got {:?}",
            model.model_type()
        )));
    }

    let params = model.preprocess_params();
    let (src_w, src_h) = (image.width(), image.height());

    let tensor = preprocess_image(image, params)?;
    let outputs = model.infer(&tensor.into_dyn())?;

    if outputs.is_empty() {
        return Err(HalconError::Other("No output tensors".to_string()));
    }

    let output = &outputs[0];
    let shape = output.shape();

    if shape.len() == 4 && shape[1] == 1 {
        // DBNet-style: [1, 1, H, W] probability map
        let out_h = shape[2];
        let out_w = shape[3];
        parse_dbnet_output(output, out_h, out_w, src_w, src_h, threshold)
    } else if shape.len() == 4 && shape[1] == 5 {
        // EAST-style: [1, 5, H/4, W/4]
        let out_h = shape[2];
        let out_w = shape[3];
        parse_east_output(output, out_h, out_w, src_w, src_h, params.input_width, params.input_height, threshold)
    } else if shape.len() == 3 {
        // Box format fallback: [1, num_boxes, 5+] or [1, 5+, num_boxes]
        parse_box_format_text(output, src_w, src_h, threshold)
    } else {
        Err(HalconError::Other(format!(
            "Unsupported text detection output shape: {:?}",
            shape
        )))
    }
}

/// Parse DBNet-style probability map output.
/// Thresholds the map, finds connected regions, and fits bounding boxes.
fn parse_dbnet_output(
    output: &ndarray::ArrayD<f32>,
    out_h: usize,
    out_w: usize,
    src_w: u32,
    src_h: u32,
    threshold: f32,
) -> HResult<Vec<TextRegion>> {
    let scale_x = src_w as f32 / out_w as f32;
    let scale_y = src_h as f32 / out_h as f32;

    // Threshold to binary
    let mut binary = vec![0u8; out_h * out_w];
    for y in 0..out_h {
        for x in 0..out_w {
            if output[[0, 0, y, x]] > threshold {
                binary[y * out_w + x] = 255;
            }
        }
    }

    // Simple connected component labeling to find text blobs
    let regions = find_connected_components(&binary, out_w as u32, out_h as u32);

    let mut text_regions = Vec::new();
    for (min_x, min_y, max_x, max_y) in regions {
        let x1 = min_x as f32 * scale_x;
        let y1 = min_y as f32 * scale_y;
        let x2 = (max_x + 1) as f32 * scale_x;
        let y2 = (max_y + 1) as f32 * scale_y;

        // Clamp
        let x1 = x1.max(0.0).min(src_w as f32);
        let y1 = y1.max(0.0).min(src_h as f32);
        let x2 = x2.max(0.0).min(src_w as f32);
        let y2 = y2.max(0.0).min(src_h as f32);

        if (x2 - x1) < 2.0 || (y2 - y1) < 2.0 {
            continue;
        }

        // Compute average confidence in the region
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for ry in min_y..=max_y {
            for rx in min_x..=max_x {
                if binary[ry as usize * out_w + rx as usize] > 0 {
                    sum += output[[0, 0, ry as usize, rx as usize]];
                    count += 1;
                }
            }
        }
        let avg_conf = if count > 0 { sum / count as f32 } else { 0.0 };

        let polygon = vec![
            Point2D::new(x1 as f64, y1 as f64),
            Point2D::new(x2 as f64, y1 as f64),
            Point2D::new(x2 as f64, y2 as f64),
            Point2D::new(x1 as f64, y2 as f64),
        ];

        text_regions.push(TextRegion {
            bbox: BBox {
                x1, y1, x2, y2,
                confidence: avg_conf,
                class_id: 0,
                class_name: "text".to_string(),
            },
            polygon,
            text: String::new(),
            confidence: avg_conf,
        });
    }

    Ok(text_regions)
}

/// Simple connected component analysis on a binary image.
/// Returns bounding boxes as (min_x, min_y, max_x, max_y) for each component.
fn find_connected_components(binary: &[u8], width: u32, height: u32) -> Vec<(u32, u32, u32, u32)> {
    let w = width as usize;
    let h = height as usize;
    let mut labels = vec![0u32; w * h];
    let mut next_label = 1u32;
    let mut equiv: Vec<u32> = vec![0]; // index 0 unused

    // First pass
    for y in 0..h {
        for x in 0..w {
            if binary[y * w + x] == 0 {
                continue;
            }
            let above = if y > 0 { labels[(y - 1) * w + x] } else { 0 };
            let left = if x > 0 { labels[y * w + (x - 1)] } else { 0 };

            if above == 0 && left == 0 {
                labels[y * w + x] = next_label;
                equiv.push(next_label);
                next_label += 1;
            } else if above != 0 && left == 0 {
                labels[y * w + x] = find_root(&mut equiv, above);
            } else if above == 0 && left != 0 {
                labels[y * w + x] = find_root(&mut equiv, left);
            } else {
                let ra = find_root(&mut equiv, above);
                let rl = find_root(&mut equiv, left);
                let min_label = ra.min(rl);
                let max_label = ra.max(rl);
                labels[y * w + x] = min_label;
                if ra != rl {
                    equiv[max_label as usize] = min_label;
                }
            }
        }
    }

    // Second pass: flatten labels and compute bounding boxes
    let mut bboxes: std::collections::HashMap<u32, (u32, u32, u32, u32)> =
        std::collections::HashMap::new();

    for y in 0..h {
        for x in 0..w {
            let label = labels[y * w + x];
            if label == 0 {
                continue;
            }
            let root = find_root(&mut equiv, label);
            labels[y * w + x] = root;

            let entry = bboxes.entry(root).or_insert((x as u32, y as u32, x as u32, y as u32));
            entry.0 = entry.0.min(x as u32);
            entry.1 = entry.1.min(y as u32);
            entry.2 = entry.2.max(x as u32);
            entry.3 = entry.3.max(y as u32);
        }
    }

    bboxes.into_values().collect()
}

/// Union-Find root lookup with path compression
fn find_root(equiv: &mut Vec<u32>, mut label: u32) -> u32 {
    while equiv[label as usize] != label {
        equiv[label as usize] = equiv[equiv[label as usize] as usize];
        label = equiv[label as usize];
    }
    label
}

/// Parse EAST-style output: [1, 5, H/4, W/4]
/// Channel 0-3: distance to top/right/bottom/left edges
/// Channel 4: rotation angle
fn parse_east_output(
    output: &ndarray::ArrayD<f32>,
    out_h: usize,
    out_w: usize,
    src_w: u32,
    src_h: u32,
    input_w: u32,
    input_h: u32,
    threshold: f32,
) -> HResult<Vec<TextRegion>> {
    // EAST uses a separate score map, but if combined in 5 channels,
    // use the magnitude of distances as a confidence proxy
    let scale_x = src_w as f32 / input_w as f32;
    let scale_y = src_h as f32 / input_h as f32;
    let cell_size = 4.0; // EAST operates at 1/4 resolution

    let mut text_regions = Vec::new();

    for y in 0..out_h {
        for x in 0..out_w {
            let d_top = output[[0, 0, y, x]];
            let d_right = output[[0, 1, y, x]];
            let d_bottom = output[[0, 2, y, x]];
            let d_left = output[[0, 3, y, x]];
            let _angle = output[[0, 4, y, x]];

            // Use sum of distances as confidence proxy
            let height = d_top + d_bottom;
            let width = d_left + d_right;
            if height < 1.0 || width < 1.0 {
                continue;
            }

            let conf = (height * width).sqrt() / ((height + width) * 0.5);
            if conf < threshold {
                continue;
            }

            let cx = (x as f32 + 0.5) * cell_size;
            let cy = (y as f32 + 0.5) * cell_size;

            let x1 = (cx - d_left) * scale_x;
            let y1 = (cy - d_top) * scale_y;
            let x2 = (cx + d_right) * scale_x;
            let y2 = (cy + d_bottom) * scale_y;

            let x1 = x1.max(0.0).min(src_w as f32);
            let y1 = y1.max(0.0).min(src_h as f32);
            let x2 = x2.max(0.0).min(src_w as f32);
            let y2 = y2.max(0.0).min(src_h as f32);

            let polygon = vec![
                Point2D::new(x1 as f64, y1 as f64),
                Point2D::new(x2 as f64, y1 as f64),
                Point2D::new(x2 as f64, y2 as f64),
                Point2D::new(x1 as f64, y2 as f64),
            ];

            text_regions.push(TextRegion {
                bbox: BBox {
                    x1, y1, x2, y2,
                    confidence: conf,
                    class_id: 0,
                    class_name: "text".to_string(),
                },
                polygon,
                text: String::new(),
                confidence: conf,
            });
        }
    }

    Ok(text_regions)
}

/// Fallback: parse box-format text detection output
fn parse_box_format_text(
    output: &ndarray::ArrayD<f32>,
    src_w: u32,
    src_h: u32,
    threshold: f32,
) -> HResult<Vec<TextRegion>> {
    let shape = output.shape();
    let (num_boxes, num_features, transposed) = if shape[1] < shape[2] {
        (shape[2], shape[1], false)
    } else {
        (shape[1], shape[2], true)
    };

    if num_features < 5 {
        return Ok(Vec::new());
    }

    let mut text_regions = Vec::new();

    for i in 0..num_boxes {
        let get = |feat: usize| -> f32 {
            if transposed {
                output[[0, i, feat]]
            } else {
                output[[0, feat, i]]
            }
        };

        let cx = get(0);
        let cy = get(1);
        let w = get(2);
        let h = get(3);
        let conf = get(4);

        if conf < threshold {
            continue;
        }

        let x1 = (cx - w / 2.0).max(0.0).min(src_w as f32);
        let y1 = (cy - h / 2.0).max(0.0).min(src_h as f32);
        let x2 = (cx + w / 2.0).max(0.0).min(src_w as f32);
        let y2 = (cy + h / 2.0).max(0.0).min(src_h as f32);

        let polygon = vec![
            Point2D::new(x1 as f64, y1 as f64),
            Point2D::new(x2 as f64, y1 as f64),
            Point2D::new(x2 as f64, y2 as f64),
            Point2D::new(x1 as f64, y2 as f64),
        ];

        text_regions.push(TextRegion {
            bbox: BBox {
                x1, y1, x2, y2,
                confidence: conf,
                class_id: 0,
                class_name: "text".to_string(),
            },
            polygon,
            text: String::new(),
            confidence: conf,
        });
    }

    Ok(text_regions)
}

/// Run text recognition on a cropped text region.
///
/// Crops the text region from the image using the bbox, resizes to the recognition
/// model's input size (typically fixed height, variable width), runs inference,
/// and decodes the output using CTC greedy decoding.
pub fn recognize_text(
    model: &DLModel,
    image: &HImage,
    region: &TextRegion,
) -> HResult<String> {
    if model.model_type() != DLModelType::OCRRecognition {
        return Err(HalconError::InvalidParameter(format!(
            "Expected OCRRecognition model, got {:?}",
            model.model_type()
        )));
    }

    // Crop the text region from the image
    let bbox = &region.bbox;
    let crop_x = bbox.x1.max(0.0).floor() as u32;
    let crop_y = bbox.y1.max(0.0).floor() as u32;
    let crop_x2 = (bbox.x2.ceil() as u32).min(image.width());
    let crop_y2 = (bbox.y2.ceil() as u32).min(image.height());

    if crop_x >= crop_x2 || crop_y >= crop_y2 {
        return Ok(String::new());
    }

    let crop_w = crop_x2 - crop_x;
    let crop_h = crop_y2 - crop_y;

    let cropped = image.crop(crop_x, crop_y, crop_w, crop_h)?;

    // Preprocess the cropped image
    let tensor = preprocess_image(&cropped, model.preprocess_params())?;
    let outputs = model.infer(&tensor.into_dyn())?;

    if outputs.is_empty() {
        return Err(HalconError::Other("No output from recognition model".to_string()));
    }

    let output = &outputs[0];
    let shape = output.shape();

    // Parse output: typically [seq_len, 1, num_chars] or [1, seq_len, num_chars]
    let (seq_len, num_chars) = if shape.len() == 3 {
        if shape[1] == 1 {
            // [seq_len, 1, num_chars]
            (shape[0], shape[2])
        } else if shape[0] == 1 {
            // [1, seq_len, num_chars]
            (shape[1], shape[2])
        } else {
            (shape[0], shape[2])
        }
    } else if shape.len() == 2 {
        // [seq_len, num_chars]
        (shape[0], shape[1])
    } else {
        return Err(HalconError::Other(format!(
            "Unexpected recognition output shape: {:?}",
            shape
        )));
    };

    let data: Vec<f32> = output.iter().copied().collect();
    Ok(ctc_greedy_decode(&data, seq_len, num_chars, DEFAULT_CHARSET))
}

/// CTC greedy decoding.
///
/// - `output`: flattened logits of shape [seq_len, num_chars] (row-major)
/// - `seq_len`: number of time steps
/// - `num_chars`: vocabulary size (index 0 is the CTC blank token)
/// - `charset`: character string where index i maps to charset[i-1] (index 0 = blank)
///
/// Returns the decoded text string.
pub fn ctc_greedy_decode(output: &[f32], seq_len: usize, num_chars: usize, charset: &str) -> String {
    if seq_len == 0 || num_chars == 0 || output.len() < seq_len * num_chars {
        return String::new();
    }

    let charset_chars: Vec<char> = charset.chars().collect();
    let mut result = String::new();
    let mut prev_idx: Option<usize> = None;

    for t in 0..seq_len {
        let offset = t * num_chars;
        let row = &output[offset..offset + num_chars];

        // Argmax
        let mut max_idx = 0;
        let mut max_val = f32::NEG_INFINITY;
        for (i, &val) in row.iter().enumerate() {
            if val > max_val {
                max_val = val;
                max_idx = i;
            }
        }

        // Index 0 is blank
        if max_idx == 0 {
            prev_idx = Some(0);
            continue;
        }

        // Deduplicate consecutive same characters
        if Some(max_idx) == prev_idx {
            continue;
        }

        // Map to character (max_idx-1 because index 0 is blank)
        if max_idx - 1 < charset_chars.len() {
            result.push(charset_chars[max_idx - 1]);
        }

        prev_idx = Some(max_idx);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ctc_greedy_decode_simple() {
        // 5 time steps, 4 chars (0=blank, 1='a', 2='b', 3='c')
        let charset = "abc";
        // Time 0: 'a' (idx 1 highest)
        // Time 1: 'a' (idx 1 highest) -> deduplicate
        // Time 2: blank (idx 0 highest)
        // Time 3: 'b' (idx 2 highest)
        // Time 4: 'c' (idx 3 highest)
        let output = vec![
            0.1, 0.9, 0.0, 0.0, // t=0: 'a'
            0.1, 0.8, 0.0, 0.0, // t=1: 'a' (dup)
            0.9, 0.0, 0.0, 0.0, // t=2: blank
            0.0, 0.0, 0.9, 0.0, // t=3: 'b'
            0.0, 0.0, 0.0, 0.9, // t=4: 'c'
        ];
        let result = ctc_greedy_decode(&output, 5, 4, charset);
        assert_eq!(result, "abc");
    }

    #[test]
    fn test_ctc_greedy_decode_repeated_with_blank() {
        // "aa" requires a blank between the two a's
        let charset = "abc";
        let output = vec![
            0.1, 0.9, 0.0, 0.0, // t=0: 'a'
            0.9, 0.0, 0.0, 0.0, // t=1: blank
            0.1, 0.8, 0.0, 0.0, // t=2: 'a'
        ];
        let result = ctc_greedy_decode(&output, 3, 4, charset);
        assert_eq!(result, "aa");
    }

    #[test]
    fn test_ctc_greedy_decode_all_blank() {
        let charset = "abc";
        let output = vec![
            0.9, 0.1, 0.0, 0.0,
            0.9, 0.1, 0.0, 0.0,
            0.9, 0.1, 0.0, 0.0,
        ];
        let result = ctc_greedy_decode(&output, 3, 4, charset);
        assert_eq!(result, "");
    }

    #[test]
    fn test_ctc_greedy_decode_empty() {
        let result = ctc_greedy_decode(&[], 0, 0, "abc");
        assert_eq!(result, "");
    }

    #[test]
    fn test_ctc_greedy_decode_single_char() {
        let charset = "abc";
        let output = vec![0.0, 0.0, 0.9, 0.0]; // 'b'
        let result = ctc_greedy_decode(&output, 1, 4, charset);
        assert_eq!(result, "b");
    }

    #[test]
    fn test_ctc_greedy_decode_default_charset() {
        // Test with the full default charset
        // Index 1 -> '0', Index 2 -> '1', ..., Index 10 -> '9',
        // Index 11 -> 'a', etc.
        let num_chars = DEFAULT_CHARSET.len() + 1; // +1 for blank
        let seq_len = 3;
        let mut output = vec![0.0f32; seq_len * num_chars];

        // t=0: index 1 = '0'
        output[1] = 1.0;
        // t=1: index 11 = 'a'
        output[num_chars + 11] = 1.0;
        // t=2: index 37 = 'A'
        output[2 * num_chars + 37] = 1.0;

        let result = ctc_greedy_decode(&output, seq_len, num_chars, DEFAULT_CHARSET);
        assert_eq!(result, "0aA");
    }

    #[test]
    fn test_ctc_greedy_decode_long_repeated() {
        // "hello" encoded as: h-blank-e-l-l(dup)-blank-l-o
        let charset = "ehlo";
        // blank=0, e=1, h=2, l=3, o=4
        let output = vec![
            0.0, 0.0, 0.9, 0.0, 0.0, // t=0: 'h' (idx 2)
            0.0, 0.9, 0.0, 0.0, 0.0, // t=1: 'e' (idx 1)
            0.0, 0.0, 0.0, 0.9, 0.0, // t=2: 'l' (idx 3)
            0.0, 0.0, 0.0, 0.9, 0.0, // t=3: 'l' (idx 3, dup -> skip)
            0.9, 0.0, 0.0, 0.0, 0.0, // t=4: blank
            0.0, 0.0, 0.0, 0.9, 0.0, // t=5: 'l' (idx 3)
            0.0, 0.0, 0.0, 0.0, 0.9, // t=6: 'o' (idx 4)
        ];
        let result = ctc_greedy_decode(&output, 7, 5, charset);
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_text_region_struct() {
        let region = TextRegion {
            bbox: BBox {
                x1: 10.0, y1: 20.0, x2: 200.0, y2: 40.0,
                confidence: 0.95, class_id: 0, class_name: "text".to_string(),
            },
            polygon: vec![
                Point2D::new(10.0, 20.0),
                Point2D::new(200.0, 20.0),
                Point2D::new(200.0, 40.0),
                Point2D::new(10.0, 40.0),
            ],
            text: "Hello World".to_string(),
            confidence: 0.92,
        };
        assert_eq!(region.polygon.len(), 4);
        assert_eq!(region.text, "Hello World");
    }

    #[test]
    fn test_deep_ocr_result_full_text() {
        let result = DeepOcrResult {
            text_regions: vec![
                TextRegion {
                    bbox: BBox {
                        x1: 0.0, y1: 0.0, x2: 100.0, y2: 30.0,
                        confidence: 0.9, class_id: 0, class_name: "text".to_string(),
                    },
                    polygon: Vec::new(),
                    text: "Hello".to_string(),
                    confidence: 0.9,
                },
                TextRegion {
                    bbox: BBox {
                        x1: 0.0, y1: 40.0, x2: 100.0, y2: 70.0,
                        confidence: 0.85, class_id: 0, class_name: "text".to_string(),
                    },
                    polygon: Vec::new(),
                    text: "World".to_string(),
                    confidence: 0.85,
                },
            ],
            full_text: "Hello\nWorld".to_string(),
        };
        assert_eq!(result.text_regions.len(), 2);
        assert_eq!(result.full_text, "Hello\nWorld");
    }

    #[test]
    fn test_find_connected_components() {
        // 4x4 binary image with two separate blobs
        let binary = vec![
            255, 255, 0, 0,
            255, 255, 0, 0,
            0,   0,   0, 0,
            0,   0, 255, 255,
        ];
        let components = find_connected_components(&binary, 4, 4);
        assert_eq!(components.len(), 2);
    }

    #[test]
    fn test_find_connected_components_single() {
        let binary = vec![
            255, 255,
            255, 255,
        ];
        let components = find_connected_components(&binary, 2, 2);
        assert_eq!(components.len(), 1);
        let (min_x, min_y, max_x, max_y) = components[0];
        assert_eq!((min_x, min_y, max_x, max_y), (0, 0, 1, 1));
    }

    #[test]
    fn test_find_connected_components_empty() {
        let binary = vec![0u8; 9];
        let components = find_connected_components(&binary, 3, 3);
        assert_eq!(components.len(), 0);
    }
}
