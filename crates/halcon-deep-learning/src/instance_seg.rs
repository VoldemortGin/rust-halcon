//! Instance segmentation inference (e.g., YOLO-Seg, Mask R-CNN)
//!
//! Detects individual objects and produces a per-instance binary mask.

use halcon_core::{HImage, HResult, HalconError};
use serde::{Deserialize, Serialize};

use crate::detect::nms;
use crate::preprocess::{convert_to_rgb_f32, letterbox_resize, resize_bilinear};
use crate::runtime::DLModel;
use crate::{BBox, DLModelType};

/// A single instance segmentation result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceResult {
    pub bbox: BBox,
    /// Binary mask for this instance (0 or 255), sized mask_width x mask_height
    pub mask: Vec<u8>,
    pub mask_width: u32,
    pub mask_height: u32,
}

/// Instance segmentation result for a full image
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstanceSegResult {
    pub instances: Vec<InstanceResult>,
    pub image_width: u32,
    pub image_height: u32,
}

/// Sigmoid activation
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Run instance segmentation on an image.
///
/// Expects YOLO-Seg output format:
/// - Output 0: `[1, 4+num_classes+32, num_boxes]` — detection boxes + class scores + 32 mask coefficients
/// - Output 1: `[1, 32, mask_h, mask_w]` — shared prototype masks
///
/// If the model produces only 1 output, falls back to detection-only mode (empty masks).
pub fn segment_instances(
    model: &DLModel,
    image: &HImage,
    conf_threshold: f32,
    nms_threshold: f32,
    mask_threshold: f32,
) -> HResult<InstanceSegResult> {
    if model.model_type() != DLModelType::InstanceSegmentation {
        return Err(HalconError::InvalidParameter(format!(
            "Expected InstanceSegmentation model, got {:?}",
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

    // Step 3: Normalize HWC -> CHW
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

    let input = ndarray::Array4::from_shape_vec((1, 3, dst_h, dst_w), chw_data)
        .map_err(|e| HalconError::Other(format!("Failed to create input tensor: {e}")))?;

    // Step 4: Run inference
    let outputs = model.infer(&input.into_dyn())?;
    if outputs.is_empty() {
        return Err(HalconError::Other("No output tensors".to_string()));
    }

    let output0 = &outputs[0];
    let shape0 = output0.shape();

    // Parse detection output: [1, 4+num_classes+32, num_boxes] (YOLOv8-seg)
    if shape0.len() != 3 {
        return Err(HalconError::Other(format!(
            "Unexpected detection output shape: {:?}",
            shape0
        )));
    }

    let has_masks = outputs.len() >= 2;
    let mask_coeffs_len: usize = if has_masks { 32 } else { 0 };

    // Determine format
    let (num_features, num_boxes, transposed) = if shape0[1] < shape0[2] {
        // YOLOv8 format: [1, features, boxes]
        (shape0[1], shape0[2], false)
    } else {
        // YOLOv5 format: [1, boxes, features]
        (shape0[2], shape0[1], true)
    };

    let num_classes = if has_masks {
        num_features.saturating_sub(4 + mask_coeffs_len)
    } else {
        num_features.saturating_sub(4)
    };

    if num_classes == 0 {
        return Ok(InstanceSegResult {
            instances: Vec::new(),
            image_width: src_w,
            image_height: src_h,
        });
    }

    // Parse detections with mask coefficients
    let mut detections: Vec<(BBox, Vec<f32>)> = Vec::new();

    for i in 0..num_boxes {
        let get = |feat: usize| -> f32 {
            if transposed {
                output0[[0, i, feat]]
            } else {
                output0[[0, feat, i]]
            }
        };

        let cx = get(0);
        let cy = get(1);
        let w = get(2);
        let h = get(3);

        // Find max class score
        let mut max_score = 0.0f32;
        let mut max_class = 0u32;
        for c in 0..num_classes {
            let score = get(4 + c);
            if score > max_score {
                max_score = score;
                max_class = c as u32;
            }
        }

        if max_score >= conf_threshold {
            let mut coeffs = Vec::with_capacity(mask_coeffs_len);
            for mc in 0..mask_coeffs_len {
                coeffs.push(get(4 + num_classes + mc));
            }

            detections.push((
                BBox {
                    x1: cx - w / 2.0,
                    y1: cy - h / 2.0,
                    x2: cx + w / 2.0,
                    y2: cy + h / 2.0,
                    confidence: max_score,
                    class_id: max_class,
                    class_name: String::new(),
                },
                coeffs,
            ));
        }
    }

    // Apply NMS on bbox part
    let mut bboxes: Vec<BBox> = detections.iter().map(|(b, _)| b.clone()).collect();

    // Build index mapping before NMS to recover coefficients after
    // nms sorts by confidence and removes suppressed boxes
    // We need to track which originals survive
    nms(&mut bboxes, nms_threshold);

    // Match surviving bboxes back to original detections by identity
    // (confidence + class_id + coordinates as key)
    let mut surviving: Vec<(BBox, Vec<f32>)> = Vec::new();
    for bbox in &bboxes {
        // Find matching original detection
        for (orig_bbox, orig_coeffs) in detections.iter() {
            if (orig_bbox.confidence - bbox.confidence).abs() < 1e-7
                && orig_bbox.class_id == bbox.class_id
                && (orig_bbox.x1 - bbox.x1).abs() < 1e-5
                && (orig_bbox.y1 - bbox.y1).abs() < 1e-5
            {
                surviving.push((bbox.clone(), orig_coeffs.clone()));
                break;
            }
        }
    }

    // Process masks
    let pad_x_round = pad_x.round();
    let pad_y_round = pad_y.round();
    let class_names = model.class_names();

    let mut instances = Vec::new();

    if has_masks && outputs.len() >= 2 {
        let protos = &outputs[1];
        let proto_shape = protos.shape();
        // Expected: [1, 32, mask_h, mask_w]
        if proto_shape.len() == 4 && proto_shape[1] == 32 {
            let proto_channels = proto_shape[1];
            let mask_h = proto_shape[2];
            let mask_w = proto_shape[3];

            for (mut bbox, coeffs) in surviving {
                // a. Multiply coefficients by prototype masks -> single mask [mask_h, mask_w]
                let mut mask_raw = vec![0.0f32; mask_h * mask_w];
                for py in 0..mask_h {
                    for px in 0..mask_w {
                        let mut val = 0.0f32;
                        for c in 0..proto_channels.min(coeffs.len()) {
                            val += coeffs[c] * protos[[0, c, py, px]];
                        }
                        mask_raw[py * mask_w + px] = sigmoid(val);
                    }
                }

                // b. Crop mask to bbox region (in model input coordinates)
                let scale_x = mask_w as f32 / params.input_width as f32;
                let scale_y = mask_h as f32 / params.input_height as f32;

                let mx1 = (bbox.x1 * scale_x).max(0.0).min(mask_w as f32 - 1.0);
                let my1 = (bbox.y1 * scale_y).max(0.0).min(mask_h as f32 - 1.0);
                let mx2 = (bbox.x2 * scale_x).max(0.0).min(mask_w as f32 - 1.0);
                let my2 = (bbox.y2 * scale_y).max(0.0).min(mask_h as f32 - 1.0);

                let crop_x1 = mx1.floor() as usize;
                let crop_y1 = my1.floor() as usize;
                let crop_x2 = (mx2.ceil() as usize).min(mask_w - 1);
                let crop_y2 = (my2.ceil() as usize).min(mask_h - 1);

                let crop_w = if crop_x2 >= crop_x1 { crop_x2 - crop_x1 + 1 } else { 1 };
                let crop_h = if crop_y2 >= crop_y1 { crop_y2 - crop_y1 + 1 } else { 1 };

                // Extract cropped region
                let mut cropped = vec![0.0f32; crop_h * crop_w];
                for cy in 0..crop_h {
                    for cx in 0..crop_w {
                        let src_y = crop_y1 + cy;
                        let src_x = crop_x1 + cx;
                        if src_y < mask_h && src_x < mask_w {
                            cropped[cy * crop_w + cx] = mask_raw[src_y * mask_w + src_x];
                        }
                    }
                }

                // c. Scale bbox back to original image coordinates
                bbox.x1 = (bbox.x1 - pad_x_round) / ratio;
                bbox.y1 = (bbox.y1 - pad_y_round) / ratio;
                bbox.x2 = (bbox.x2 - pad_x_round) / ratio;
                bbox.y2 = (bbox.y2 - pad_y_round) / ratio;

                bbox.x1 = bbox.x1.max(0.0).min(src_w as f32);
                bbox.y1 = bbox.y1.max(0.0).min(src_h as f32);
                bbox.x2 = bbox.x2.max(0.0).min(src_w as f32);
                bbox.y2 = bbox.y2.max(0.0).min(src_h as f32);

                if let Some(name) = class_names.get(bbox.class_id as usize) {
                    bbox.class_name = name.clone();
                }

                // d. Resize cropped mask to bbox size
                let bbox_w = (bbox.x2 - bbox.x1).round().max(1.0) as u32;
                let bbox_h = (bbox.y2 - bbox.y1).round().max(1.0) as u32;

                let resized_mask = resize_bilinear(
                    &cropped,
                    crop_w as u32,
                    crop_h as u32,
                    1,
                    bbox_w,
                    bbox_h,
                );

                // e. Threshold to binary mask
                let binary_mask: Vec<u8> = resized_mask
                    .iter()
                    .map(|&v| if v >= mask_threshold { 255 } else { 0 })
                    .collect();

                instances.push(InstanceResult {
                    bbox,
                    mask: binary_mask,
                    mask_width: bbox_w,
                    mask_height: bbox_h,
                });
            }
        } else {
            // Proto shape unexpected, fall back to detection-only
            for (mut bbox, _) in surviving {
                bbox.x1 = (bbox.x1 - pad_x_round) / ratio;
                bbox.y1 = (bbox.y1 - pad_y_round) / ratio;
                bbox.x2 = (bbox.x2 - pad_x_round) / ratio;
                bbox.y2 = (bbox.y2 - pad_y_round) / ratio;
                bbox.x1 = bbox.x1.max(0.0).min(src_w as f32);
                bbox.y1 = bbox.y1.max(0.0).min(src_h as f32);
                bbox.x2 = bbox.x2.max(0.0).min(src_w as f32);
                bbox.y2 = bbox.y2.max(0.0).min(src_h as f32);
                if let Some(name) = class_names.get(bbox.class_id as usize) {
                    bbox.class_name = name.clone();
                }
                instances.push(InstanceResult {
                    bbox,
                    mask: Vec::new(),
                    mask_width: 0,
                    mask_height: 0,
                });
            }
        }
    } else {
        // No mask output — detection only fallback
        for (mut bbox, _) in surviving {
            bbox.x1 = (bbox.x1 - pad_x_round) / ratio;
            bbox.y1 = (bbox.y1 - pad_y_round) / ratio;
            bbox.x2 = (bbox.x2 - pad_x_round) / ratio;
            bbox.y2 = (bbox.y2 - pad_y_round) / ratio;
            bbox.x1 = bbox.x1.max(0.0).min(src_w as f32);
            bbox.y1 = bbox.y1.max(0.0).min(src_h as f32);
            bbox.x2 = bbox.x2.max(0.0).min(src_w as f32);
            bbox.y2 = bbox.y2.max(0.0).min(src_h as f32);
            if let Some(name) = class_names.get(bbox.class_id as usize) {
                bbox.class_name = name.clone();
            }
            instances.push(InstanceResult {
                bbox,
                mask: Vec::new(),
                mask_width: 0,
                mask_height: 0,
            });
        }
    }

    Ok(InstanceSegResult {
        instances,
        image_width: src_w,
        image_height: src_h,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-5);
        assert!(sigmoid(10.0) > 0.999);
        assert!(sigmoid(-10.0) < 0.001);
        // Monotonically increasing
        assert!(sigmoid(1.0) > sigmoid(0.0));
        assert!(sigmoid(0.0) > sigmoid(-1.0));
    }

    #[test]
    fn test_nms_in_instance_seg_context() {
        // Simulate instance segmentation detections before NMS
        let mut boxes = vec![
            BBox {
                x1: 10.0, y1: 10.0, x2: 50.0, y2: 50.0,
                confidence: 0.95, class_id: 0, class_name: String::new(),
            },
            BBox {
                x1: 12.0, y1: 12.0, x2: 52.0, y2: 52.0,
                confidence: 0.85, class_id: 0, class_name: String::new(),
            },
            BBox {
                x1: 200.0, y1: 200.0, x2: 250.0, y2: 250.0,
                confidence: 0.90, class_id: 1, class_name: String::new(),
            },
            BBox {
                x1: 200.0, y1: 200.0, x2: 260.0, y2: 260.0,
                confidence: 0.80, class_id: 1, class_name: String::new(),
            },
        ];

        nms(&mut boxes, 0.5);

        // First pair overlaps heavily (same class) -> keep higher conf
        // Second pair overlaps heavily (same class) -> keep higher conf
        assert_eq!(boxes.len(), 2);
        assert!((boxes[0].confidence - 0.95).abs() < 1e-5);
        assert!((boxes[1].confidence - 0.90).abs() < 1e-5);
    }

    #[test]
    fn test_instance_result_struct() {
        let result = InstanceResult {
            bbox: BBox {
                x1: 10.0, y1: 20.0, x2: 100.0, y2: 200.0,
                confidence: 0.9, class_id: 0, class_name: "person".to_string(),
            },
            mask: vec![0, 255, 255, 0],
            mask_width: 2,
            mask_height: 2,
        };
        assert_eq!(result.mask.len(), 4);
        assert_eq!(result.mask_width, 2);
        assert_eq!(result.mask_height, 2);
        assert_eq!(result.mask[1], 255);
    }

    #[test]
    fn test_instance_seg_result_empty() {
        let result = InstanceSegResult {
            instances: Vec::new(),
            image_width: 640,
            image_height: 480,
        };
        assert!(result.instances.is_empty());
        assert_eq!(result.image_width, 640);
    }

    #[test]
    fn test_sigmoid_symmetry() {
        // sigmoid(x) + sigmoid(-x) = 1
        for x in [-5.0, -1.0, 0.0, 1.0, 5.0] {
            let sum = sigmoid(x) + sigmoid(-x);
            assert!((sum - 1.0).abs() < 1e-5, "sigmoid({x}) + sigmoid({}) = {sum}", -x);
        }
    }

    #[test]
    fn test_mask_thresholding() {
        // Simulate sigmoid output and threshold
        let raw_scores = vec![0.1, 0.6, 0.3, 0.9, 0.5, 0.2];
        let threshold = 0.5;
        let binary: Vec<u8> = raw_scores
            .iter()
            .map(|&v| if v >= threshold { 255 } else { 0 })
            .collect();
        assert_eq!(binary, vec![0, 255, 0, 255, 255, 0]);
    }
}
