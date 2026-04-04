//! Semantic segmentation inference
//!
//! Placeholder module for semantic segmentation models.
//! Will be implemented to support common segmentation architectures.

use halcon_core::{HImage, HResult, HalconError};
use serde::{Deserialize, Serialize};

use crate::preprocess::preprocess_image;
use crate::runtime::DLModel;
use crate::DLModelType;

/// Segmentation result containing per-pixel class labels
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentationResult {
    /// Per-pixel class ID map (height x width)
    pub class_map: Vec<u32>,
    pub width: u32,
    pub height: u32,
    pub num_classes: u32,
}

/// Run semantic segmentation on an image
pub fn segment_image(model: &DLModel, image: &HImage) -> HResult<SegmentationResult> {
    if model.model_type() != DLModelType::SemanticSegmentation {
        return Err(HalconError::InvalidParameter(format!(
            "Expected SemanticSegmentation model, got {:?}",
            model.model_type()
        )));
    }

    let tensor = preprocess_image(image, model.preprocess_params())?;
    let outputs = model.infer(&tensor.into_dyn())?;

    if outputs.is_empty() {
        return Err(HalconError::Other(
            "Model produced no output tensors".to_string(),
        ));
    }

    let output = &outputs[0];
    let shape = output.shape();

    // Expected shape: [1, num_classes, H, W]
    if shape.len() != 4 {
        return Err(HalconError::Other(format!(
            "Expected 4D output [N,C,H,W], got shape {:?}",
            shape
        )));
    }

    let num_classes = shape[1] as u32;
    let out_h = shape[2] as u32;
    let out_w = shape[3] as u32;

    // Argmax across class dimension
    let mut class_map = vec![0u32; (out_h * out_w) as usize];
    for y in 0..out_h as usize {
        for x in 0..out_w as usize {
            let mut max_val = f32::NEG_INFINITY;
            let mut max_class = 0u32;
            for c in 0..num_classes as usize {
                let val = output[[0, c, y, x]];
                if val > max_val {
                    max_val = val;
                    max_class = c as u32;
                }
            }
            class_map[y * out_w as usize + x] = max_class;
        }
    }

    Ok(SegmentationResult {
        class_map,
        width: out_w,
        height: out_h,
        num_classes,
    })
}
