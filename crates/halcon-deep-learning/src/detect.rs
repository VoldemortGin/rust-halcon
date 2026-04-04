use halcon_core::{HImage, HResult, HalconError};
use serde::{Deserialize, Serialize};

use crate::preprocess::{convert_to_rgb_f32, letterbox_resize};
use crate::runtime::DLModel;
use crate::{BBox, DLModelType};

/// Detection result for a single image
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResult {
    pub detections: Vec<BBox>,
    pub image_width: u32,
    pub image_height: u32,
}

/// Detect objects using a YOLO-compatible model
pub fn detect_objects(
    model: &DLModel,
    image: &HImage,
    confidence_threshold: f32,
    nms_threshold: f32,
) -> HResult<DetectionResult> {
    if model.model_type() != DLModelType::ObjectDetection {
        return Err(HalconError::InvalidParameter(format!(
            "Expected ObjectDetection model, got {:?}",
            model.model_type()
        )));
    }

    let params = model.preprocess_params();
    let (src_w, src_h) = (image.width(), image.height());

    // Step 1: Convert to RGB f32
    let rgb = convert_to_rgb_f32(image)?;

    // Step 2: Letterbox resize
    let (letterboxed, _scale, pad_x, pad_y, ratio) =
        letterbox_resize(&rgb, src_w, src_h, 3, params.input_width, params.input_height);

    // Step 3: Apply scale, mean/std normalization, HWC -> CHW, add batch dim
    let dst_w = params.input_width as usize;
    let dst_h = params.input_height as usize;
    let num_pixels = dst_h * dst_w;
    let mut chw_data = vec![0.0f32; 3 * num_pixels];

    for y in 0..dst_h {
        for x in 0..dst_w {
            let hwc_idx = (y * dst_w + x) * 3;
            for c in 0..3 {
                let val = letterboxed[hwc_idx + c];
                let normalized = (val * params.scale - params.mean[c]) / params.std[c];
                chw_data[c * num_pixels + y * dst_w + x] = normalized;
            }
        }
    }

    let input = ndarray::Array4::from_shape_vec(
        (1, 3, dst_h, dst_w),
        chw_data,
    )
    .map_err(|e| HalconError::Other(format!("Failed to create input tensor: {e}")))?;

    // Step 4: Run inference
    let outputs = model.infer(&input.into_dyn())?;
    if outputs.is_empty() {
        return Err(HalconError::Other("No output tensors".to_string()));
    }

    let output = &outputs[0];
    let shape = output.shape();

    // Step 5: Parse detections based on output format
    let mut detections = if shape.len() == 3 {
        if shape[1] < shape[2] {
            // YOLOv8/v11 format: [1, 4+num_classes, num_boxes]
            parse_yolov8_output(output, confidence_threshold)
        } else {
            // YOLOv5 format: [1, num_boxes, 5+num_classes]
            parse_yolov5_output(output, confidence_threshold)
        }
    } else {
        return Err(HalconError::Other(format!(
            "Unexpected output shape: {:?}",
            shape
        )));
    };

    // Step 6: Apply NMS
    nms(&mut detections, nms_threshold);

    // Step 7: Scale boxes back to original image coordinates
    let pad_x_int = pad_x.round();
    let pad_y_int = pad_y.round();
    let class_names = model.class_names();

    for det in &mut detections {
        // Remove padding offset and scale back
        det.x1 = (det.x1 - pad_x_int) / ratio;
        det.y1 = (det.y1 - pad_y_int) / ratio;
        det.x2 = (det.x2 - pad_x_int) / ratio;
        det.y2 = (det.y2 - pad_y_int) / ratio;

        // Clamp to image bounds
        det.x1 = det.x1.max(0.0).min(src_w as f32);
        det.y1 = det.y1.max(0.0).min(src_h as f32);
        det.x2 = det.x2.max(0.0).min(src_w as f32);
        det.y2 = det.y2.max(0.0).min(src_h as f32);

        // Assign class name
        if let Some(name) = class_names.get(det.class_id as usize) {
            det.class_name = name.clone();
        }
    }

    Ok(DetectionResult {
        detections,
        image_width: src_w,
        image_height: src_h,
    })
}

/// Parse YOLOv8/v11 output format: [1, 4+num_classes, num_boxes]
fn parse_yolov8_output(
    output: &ndarray::ArrayD<f32>,
    confidence_threshold: f32,
) -> Vec<BBox> {
    let shape = output.shape();
    let num_features = shape[1]; // 4 + num_classes
    let num_boxes = shape[2];
    let num_classes = num_features - 4;

    let mut detections = Vec::new();

    for i in 0..num_boxes {
        // Box center format: cx, cy, w, h
        let cx = output[[0, 0, i]];
        let cy = output[[0, 1, i]];
        let w = output[[0, 2, i]];
        let h = output[[0, 3, i]];

        // Find max class score
        let mut max_score = 0.0f32;
        let mut max_class = 0u32;
        for c in 0..num_classes {
            let score = output[[0, 4 + c, i]];
            if score > max_score {
                max_score = score;
                max_class = c as u32;
            }
        }

        if max_score >= confidence_threshold {
            detections.push(BBox {
                x1: cx - w / 2.0,
                y1: cy - h / 2.0,
                x2: cx + w / 2.0,
                y2: cy + h / 2.0,
                confidence: max_score,
                class_id: max_class,
                class_name: String::new(),
            });
        }
    }

    detections
}

/// Parse YOLOv5 output format: [1, num_boxes, 5+num_classes]
fn parse_yolov5_output(
    output: &ndarray::ArrayD<f32>,
    confidence_threshold: f32,
) -> Vec<BBox> {
    let shape = output.shape();
    let num_boxes = shape[1];
    let num_features = shape[2]; // 5 + num_classes
    let num_classes = num_features - 5;

    let mut detections = Vec::new();

    for i in 0..num_boxes {
        let obj_conf = output[[0, i, 4]];

        if obj_conf < confidence_threshold {
            continue;
        }

        let cx = output[[0, i, 0]];
        let cy = output[[0, i, 1]];
        let w = output[[0, i, 2]];
        let h = output[[0, i, 3]];

        // Find max class score
        let mut max_score = 0.0f32;
        let mut max_class = 0u32;
        for c in 0..num_classes {
            let score = output[[0, i, 5 + c]];
            if score > max_score {
                max_score = score;
                max_class = c as u32;
            }
        }

        let confidence = obj_conf * max_score;
        if confidence >= confidence_threshold {
            detections.push(BBox {
                x1: cx - w / 2.0,
                y1: cy - h / 2.0,
                x2: cx + w / 2.0,
                y2: cy + h / 2.0,
                confidence,
                class_id: max_class,
                class_name: String::new(),
            });
        }
    }

    detections
}

/// Non-Maximum Suppression
pub(crate) fn nms(boxes: &mut Vec<BBox>, iou_threshold: f32) {
    // Sort by confidence descending
    boxes.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap_or(std::cmp::Ordering::Equal));

    let mut keep = vec![true; boxes.len()];

    for i in 0..boxes.len() {
        if !keep[i] {
            continue;
        }
        for j in (i + 1)..boxes.len() {
            if !keep[j] {
                continue;
            }
            if boxes[i].class_id == boxes[j].class_id && iou(&boxes[i], &boxes[j]) > iou_threshold
            {
                keep[j] = false;
            }
        }
    }

    let mut idx = 0;
    boxes.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

/// Intersection over Union
pub(crate) fn iou(a: &BBox, b: &BBox) -> f32 {
    let inter_x1 = a.x1.max(b.x1);
    let inter_y1 = a.y1.max(b.y1);
    let inter_x2 = a.x2.min(b.x2);
    let inter_y2 = a.y2.min(b.y2);

    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter_area = inter_w * inter_h;

    let area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    let area_b = (b.x2 - b.x1) * (b.y2 - b.y1);

    let union_area = area_a + area_b - inter_area;
    if union_area <= 0.0 {
        return 0.0;
    }

    inter_area / union_area
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iou_identical() {
        let a = BBox {
            x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0,
            confidence: 0.9, class_id: 0, class_name: String::new(),
        };
        let result = iou(&a, &a);
        assert!((result - 1.0).abs() < 1e-5, "iou = {result}");
    }

    #[test]
    fn test_iou_no_overlap() {
        let a = BBox {
            x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0,
            confidence: 0.9, class_id: 0, class_name: String::new(),
        };
        let b = BBox {
            x1: 20.0, y1: 20.0, x2: 30.0, y2: 30.0,
            confidence: 0.8, class_id: 0, class_name: String::new(),
        };
        assert!((iou(&a, &b)).abs() < 1e-5);
    }

    #[test]
    fn test_iou_partial_overlap() {
        let a = BBox {
            x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0,
            confidence: 0.9, class_id: 0, class_name: String::new(),
        };
        let b = BBox {
            x1: 5.0, y1: 5.0, x2: 15.0, y2: 15.0,
            confidence: 0.8, class_id: 0, class_name: String::new(),
        };
        // Intersection: 5x5 = 25, Union: 100 + 100 - 25 = 175
        let result = iou(&a, &b);
        assert!((result - 25.0 / 175.0).abs() < 1e-5, "iou = {result}");
    }

    #[test]
    fn test_nms_removes_overlapping() {
        let mut boxes = vec![
            BBox {
                x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0,
                confidence: 0.9, class_id: 0, class_name: String::new(),
            },
            BBox {
                x1: 1.0, y1: 1.0, x2: 11.0, y2: 11.0,
                confidence: 0.8, class_id: 0, class_name: String::new(),
            },
            BBox {
                x1: 50.0, y1: 50.0, x2: 60.0, y2: 60.0,
                confidence: 0.7, class_id: 0, class_name: String::new(),
            },
        ];
        nms(&mut boxes, 0.3);
        // First two overlap heavily (same class), lower conf removed. Third kept.
        assert_eq!(boxes.len(), 2);
        assert!((boxes[0].confidence - 0.9).abs() < 1e-5);
        assert!((boxes[1].confidence - 0.7).abs() < 1e-5);
    }

    #[test]
    fn test_nms_different_classes_kept() {
        let mut boxes = vec![
            BBox {
                x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0,
                confidence: 0.9, class_id: 0, class_name: String::new(),
            },
            BBox {
                x1: 1.0, y1: 1.0, x2: 11.0, y2: 11.0,
                confidence: 0.8, class_id: 1, class_name: String::new(),
            },
        ];
        nms(&mut boxes, 0.3);
        // Different classes, both should be kept even though they overlap
        assert_eq!(boxes.len(), 2);
    }

    #[test]
    fn test_nms_empty() {
        let mut boxes: Vec<BBox> = Vec::new();
        nms(&mut boxes, 0.5);
        assert!(boxes.is_empty());
    }
}
