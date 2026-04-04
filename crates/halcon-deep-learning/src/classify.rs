use halcon_core::{HImage, HResult, HalconError};
use serde::{Deserialize, Serialize};

use crate::preprocess::preprocess_image;
use crate::runtime::DLModel;
use crate::DLModelType;

/// Classification result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyResult {
    pub class_id: u32,
    pub class_name: String,
    pub confidence: f32,
    pub top_k: Vec<(u32, String, f32)>,
}

/// Classify an image using a loaded classification model
pub fn classify_image(model: &DLModel, image: &HImage, top_k: usize) -> HResult<ClassifyResult> {
    if model.model_type() != DLModelType::Classification {
        return Err(HalconError::InvalidParameter(format!(
            "Expected Classification model, got {:?}",
            model.model_type()
        )));
    }

    // Preprocess
    let tensor = preprocess_image(image, model.preprocess_params())?;
    let input = tensor.into_dyn();

    // Run inference
    let outputs = model.infer(&input)?;
    if outputs.is_empty() {
        return Err(HalconError::Other(
            "Model produced no output tensors".to_string(),
        ));
    }

    // Get logits from first output, flatten
    let logits: Vec<f32> = outputs[0].iter().copied().collect();
    if logits.is_empty() {
        return Err(HalconError::Other("Empty model output".to_string()));
    }

    // Apply softmax
    let probs = softmax(&logits);

    // Sort by probability descending
    let mut indexed: Vec<(u32, f32)> = probs.iter().copied().enumerate().map(|(i, p)| (i as u32, p)).collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let class_names = model.class_names();
    let k = top_k.min(indexed.len());

    let top_k_results: Vec<(u32, String, f32)> = indexed[..k]
        .iter()
        .map(|&(id, conf)| {
            let name = class_names
                .get(id as usize)
                .cloned()
                .unwrap_or_default();
            (id, name, conf)
        })
        .collect();

    let (best_id, _, best_conf) = &top_k_results[0];
    let best_name = class_names
        .get(*best_id as usize)
        .cloned()
        .unwrap_or_default();

    Ok(ClassifyResult {
        class_id: *best_id,
        class_name: best_name,
        confidence: *best_conf,
        top_k: top_k_results,
    })
}

/// Compute softmax probabilities from logits
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum == 0.0 {
        return vec![0.0; logits.len()];
    }
    exps.iter().map(|&e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_softmax_basic() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs = softmax(&logits);
        assert_eq!(probs.len(), 3);

        // Sum should be ~1.0
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum = {sum}");

        // Values should be increasing
        assert!(probs[0] < probs[1]);
        assert!(probs[1] < probs[2]);
    }

    #[test]
    fn test_softmax_uniform() {
        let logits = vec![0.0, 0.0, 0.0, 0.0];
        let probs = softmax(&logits);
        for &p in &probs {
            assert!((p - 0.25).abs() < 1e-5);
        }
    }

    #[test]
    fn test_softmax_empty() {
        let probs = softmax(&[]);
        assert!(probs.is_empty());
    }

    #[test]
    fn test_softmax_large_values() {
        // Should not overflow due to max subtraction
        let logits = vec![1000.0, 1001.0, 1002.0];
        let probs = softmax(&logits);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum = {sum}");
        assert!(probs[2] > probs[1]);
        assert!(probs[1] > probs[0]);
    }

    #[test]
    fn test_softmax_negative_values() {
        let logits = vec![-1.0, -2.0, -3.0];
        let probs = softmax(&logits);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs[0] > probs[1]);
        assert!(probs[1] > probs[2]);
    }
}
