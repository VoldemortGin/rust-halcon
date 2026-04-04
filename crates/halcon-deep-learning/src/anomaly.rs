//! Anomaly detection inference
//!
//! Supports anomaly detection models that output anomaly score maps,
//! reconstruction-based outputs, or single global scores.

use halcon_core::{HImage, HRegion, HResult, HalconError, PixelFormat, Run};
use serde::{Deserialize, Serialize};

use crate::preprocess::{preprocess_image, resize_bilinear};
use crate::runtime::DLModel;
use crate::DLModelType;

/// Anomaly detection result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyResult {
    /// Global anomaly score (higher = more anomalous)
    pub score: f32,
    /// Per-pixel anomaly score map (height x width), values typically 0.0-1.0
    pub score_map: Vec<f32>,
    pub score_width: u32,
    pub score_height: u32,
    /// Whether the image is considered anomalous
    pub is_anomalous: bool,
    /// The threshold used for the anomalous decision
    pub threshold: f32,
}

/// Detect anomalies in an image.
///
/// Supports common output formats:
/// - Score map `[1, 1, H, W]` or `[1, H, W]`: per-pixel anomaly scores
/// - Reconstruction `[1, C, H, W]` where C matches input channels: compute MSE per pixel
/// - Global score `[1, 1]` or `[1]`: single anomaly score, no spatial map
pub fn detect_anomaly(
    model: &DLModel,
    image: &HImage,
    threshold: f32,
) -> HResult<AnomalyResult> {
    if model.model_type() != DLModelType::AnomalyDetection {
        return Err(HalconError::InvalidParameter(format!(
            "Expected AnomalyDetection model, got {:?}",
            model.model_type()
        )));
    }

    let params = model.preprocess_params();
    let tensor = preprocess_image(image, params)?;
    let outputs = model.infer(&tensor.clone().into_dyn())?;

    if outputs.is_empty() {
        return Err(HalconError::Other(
            "Model produced no output tensors".to_string(),
        ));
    }

    let output = &outputs[0];
    let shape = output.shape();

    let (raw_h, raw_w, score_map) = if shape.len() == 4 && shape[1] == 1 {
        // Score map output [1, 1, H, W]
        let h = shape[2] as u32;
        let w = shape[3] as u32;
        let map: Vec<f32> = output.iter().copied().collect();
        (h, w, map)
    } else if shape.len() == 4 && shape[1] == 3 {
        // Reconstruction-based: [1, C, H, W] — compute MSE against input
        let h = shape[2];
        let w = shape[3];
        let c = shape[1];
        let num_pixels = h * w;
        let mut mse_map = vec![0.0f32; num_pixels];

        for py in 0..h {
            for px in 0..w {
                let mut sum_sq = 0.0f32;
                for ch in 0..c {
                    let recon = output[[0, ch, py, px]];
                    let orig = tensor[[0, ch, py, px]];
                    let diff = recon - orig;
                    sum_sq += diff * diff;
                }
                mse_map[py * w + px] = (sum_sq / c as f32).sqrt();
            }
        }
        (h as u32, w as u32, mse_map)
    } else if shape.len() == 3 && shape[0] == 1 {
        // [1, H, W]
        let h = shape[1] as u32;
        let w = shape[2] as u32;
        let map: Vec<f32> = output.iter().copied().collect();
        (h, w, map)
    } else if (shape.len() == 2 && shape[0] == 1 && shape[1] == 1)
        || (shape.len() == 1 && shape[0] == 1)
        || (shape.len() == 1 && shape[0] <= 2)
    {
        // Global score only
        let score = output.iter().copied().next().unwrap_or(0.0);
        return Ok(AnomalyResult {
            score,
            score_map: Vec::new(),
            score_width: 0,
            score_height: 0,
            is_anomalous: score > threshold,
            threshold,
        });
    } else {
        // Unknown format — try to treat as flattened score map
        let total = output.len();
        let map: Vec<f32> = output.iter().copied().collect();
        // Assume square if possible
        let side = (total as f64).sqrt() as u32;
        if side * side == total as u32 && side > 0 {
            (side, side, map)
        } else {
            // Treat as 1D score map
            (1, total as u32, map)
        }
    };

    // Global score = max of score map
    let global_score = score_map
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    // Resize score map to original image size if different
    let (src_w, src_h) = (image.width(), image.height());
    let (final_w, final_h, final_map) = if raw_w != src_w || raw_h != src_h {
        let resized = resize_bilinear(&score_map, raw_w, raw_h, 1, src_w, src_h);
        (src_w, src_h, resized)
    } else {
        (raw_w, raw_h, score_map)
    };

    Ok(AnomalyResult {
        score: global_score,
        score_map: final_map,
        score_width: final_w,
        score_height: final_h,
        is_anomalous: global_score > threshold,
        threshold,
    })
}

/// Convert anomaly score map to a Region containing pixels above the threshold.
pub fn anomaly_to_region(result: &AnomalyResult, threshold: f32) -> HRegion {
    if result.score_map.is_empty() || result.score_width == 0 || result.score_height == 0 {
        return HRegion::empty();
    }

    let w = result.score_width;
    let h = result.score_height;
    let mut runs = Vec::new();

    for row in 0..h {
        let row_offset = row as usize * w as usize;
        let mut col = 0u32;
        while col < w {
            // Skip pixels below threshold
            if result.score_map[row_offset + col as usize] <= threshold {
                col += 1;
                continue;
            }
            // Found start of a run
            let col_start = col;
            while col < w && result.score_map[row_offset + col as usize] > threshold {
                col += 1;
            }
            runs.push(Run::new(row, col_start, col - 1));
        }
    }

    HRegion::from_runs(runs)
}

/// Convert anomaly score map to a heatmap image for visualization.
///
/// Applies a blue->green->yellow->red colormap based on score magnitude.
/// The output is an Rgb24 HImage with the same dimensions as the score map.
pub fn anomaly_heatmap(result: &AnomalyResult) -> HResult<HImage> {
    if result.score_map.is_empty() || result.score_width == 0 || result.score_height == 0 {
        return Err(HalconError::InvalidParameter(
            "Cannot create heatmap from empty score map".to_string(),
        ));
    }

    let w = result.score_width;
    let h = result.score_height;

    // Normalize scores to [0, 1]
    let min_score = result
        .score_map
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let max_score = result
        .score_map
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let range = max_score - min_score;

    let stride = w * 3;
    let mut pixels = vec![0u8; (stride * h) as usize];

    for y in 0..h {
        for x in 0..w {
            let idx = y as usize * w as usize + x as usize;
            let normalized = if range > 1e-8 {
                (result.score_map[idx] - min_score) / range
            } else {
                0.0
            };
            let (r, g, b) = score_to_color(normalized);
            let pixel_idx = (y * stride + x * 3) as usize;
            pixels[pixel_idx] = r;
            pixels[pixel_idx + 1] = g;
            pixels[pixel_idx + 2] = b;
        }
    }

    HImage::new(&pixels, w, h, stride, PixelFormat::Rgb24)
}

/// Map a normalized score [0, 1] to an RGB color using a blue->green->yellow->red colormap.
fn score_to_color(t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);

    if t < 0.25 {
        // Blue -> Cyan: (0,0,255) -> (0,255,255)
        let f = t / 0.25;
        (0, (255.0 * f) as u8, 255)
    } else if t < 0.5 {
        // Cyan -> Green: (0,255,255) -> (0,255,0)
        let f = (t - 0.25) / 0.25;
        (0, 255, (255.0 * (1.0 - f)) as u8)
    } else if t < 0.75 {
        // Green -> Yellow: (0,255,0) -> (255,255,0)
        let f = (t - 0.5) / 0.25;
        ((255.0 * f) as u8, 255, 0)
    } else {
        // Yellow -> Red: (255,255,0) -> (255,0,0)
        let f = (t - 0.75) / 0.25;
        (255, (255.0 * (1.0 - f)) as u8, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anomaly_result_is_anomalous() {
        let result = AnomalyResult {
            score: 0.8,
            score_map: vec![0.1, 0.8, 0.3, 0.9],
            score_width: 2,
            score_height: 2,
            is_anomalous: true,
            threshold: 0.5,
        };
        assert!(result.is_anomalous);
        assert_eq!(result.threshold, 0.5);
    }

    #[test]
    fn test_anomaly_to_region_basic() {
        let result = AnomalyResult {
            score: 0.9,
            score_map: vec![
                0.1, 0.8, 0.9, 0.2,
                0.7, 0.6, 0.3, 0.1,
                0.1, 0.1, 0.1, 0.1,
            ],
            score_width: 4,
            score_height: 3,
            is_anomalous: true,
            threshold: 0.5,
        };

        let region = anomaly_to_region(&result, 0.5);
        // Row 0: cols 1,2 are > 0.5
        // Row 1: cols 0,1 are > 0.5
        // Row 2: none
        assert!(!region.is_empty());
        assert!(region.contains(0, 1));
        assert!(region.contains(0, 2));
        assert!(region.contains(1, 0));
        assert!(region.contains(1, 1));
        assert!(!region.contains(0, 0));
        assert!(!region.contains(2, 0));
        assert_eq!(region.area(), 4);
    }

    #[test]
    fn test_anomaly_to_region_empty() {
        let result = AnomalyResult {
            score: 0.1,
            score_map: vec![0.1, 0.2, 0.3, 0.4],
            score_width: 2,
            score_height: 2,
            is_anomalous: false,
            threshold: 0.5,
        };
        let region = anomaly_to_region(&result, 0.5);
        assert!(region.is_empty());
    }

    #[test]
    fn test_anomaly_to_region_all_above() {
        let result = AnomalyResult {
            score: 0.9,
            score_map: vec![0.9, 0.8, 0.7, 0.6],
            score_width: 2,
            score_height: 2,
            is_anomalous: true,
            threshold: 0.5,
        };
        let region = anomaly_to_region(&result, 0.5);
        assert_eq!(region.area(), 4);
    }

    #[test]
    fn test_anomaly_to_region_empty_map() {
        let result = AnomalyResult {
            score: 0.0,
            score_map: Vec::new(),
            score_width: 0,
            score_height: 0,
            is_anomalous: false,
            threshold: 0.5,
        };
        let region = anomaly_to_region(&result, 0.5);
        assert!(region.is_empty());
    }

    #[test]
    fn test_anomaly_heatmap_dimensions() {
        let result = AnomalyResult {
            score: 0.8,
            score_map: vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.3, 0.6, 0.9, 0.1],
            score_width: 3,
            score_height: 3,
            is_anomalous: true,
            threshold: 0.5,
        };

        let heatmap = anomaly_heatmap(&result).unwrap();
        assert_eq!(heatmap.width(), 3);
        assert_eq!(heatmap.height(), 3);
        assert_eq!(heatmap.format(), PixelFormat::Rgb24);
    }

    #[test]
    fn test_anomaly_heatmap_color_range() {
        // Uniform zero scores should produce consistent color
        let result = AnomalyResult {
            score: 0.0,
            score_map: vec![0.0; 4],
            score_width: 2,
            score_height: 2,
            is_anomalous: false,
            threshold: 0.5,
        };

        let heatmap = anomaly_heatmap(&result).unwrap();
        let data = heatmap.data();
        // All pixels should have the same color (score=0 maps to blue)
        // When range is 0, normalized = 0.0 -> blue (0, 0, 255)
        assert_eq!(data[0], 0); // R
        assert_eq!(data[1], 0); // G
        assert_eq!(data[2], 255); // B
    }

    #[test]
    fn test_anomaly_heatmap_empty_map_error() {
        let result = AnomalyResult {
            score: 0.0,
            score_map: Vec::new(),
            score_width: 0,
            score_height: 0,
            is_anomalous: false,
            threshold: 0.5,
        };
        assert!(anomaly_heatmap(&result).is_err());
    }

    #[test]
    fn test_score_to_color_endpoints() {
        // t=0 -> blue
        let (r, g, b) = score_to_color(0.0);
        assert_eq!((r, g, b), (0, 0, 255));

        // t=1 -> red
        let (r, g, b) = score_to_color(1.0);
        assert_eq!((r, g, b), (255, 0, 0));

        // t=0.5 -> green
        let (r, g, b) = score_to_color(0.5);
        assert_eq!((r, g, b), (0, 255, 0));
    }

    #[test]
    fn test_score_to_color_clamping() {
        // Values outside [0,1] should be clamped
        let (r1, g1, b1) = score_to_color(-0.5);
        let (r2, g2, b2) = score_to_color(0.0);
        assert_eq!((r1, g1, b1), (r2, g2, b2));

        let (r3, g3, b3) = score_to_color(1.5);
        let (r4, g4, b4) = score_to_color(1.0);
        assert_eq!((r3, g3, b3), (r4, g4, b4));
    }

    #[test]
    fn test_score_map_parsing_logic() {
        // Simulate different output shapes and verify which branch is taken
        // Score map [1, 1, H, W] -> spatial map
        // We test via the AnomalyResult directly
        let map = vec![0.1, 0.5, 0.3, 0.9, 0.2, 0.7];
        let max_score = map.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!((max_score - 0.9).abs() < 1e-5);

        // Global score only scenario
        let single = vec![0.42f32];
        let global = single.iter().copied().next().unwrap_or(0.0);
        assert!((global - 0.42).abs() < 1e-5);
    }
}
