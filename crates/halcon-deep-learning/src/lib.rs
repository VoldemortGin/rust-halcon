//! halcon-deep-learning: Deep learning inference for rust-halcon
//!
//! Supports multiple inference backends:
//! - **ONNX Runtime** (default): CUDA, CoreML, and CPU execution providers
//! - **Apple MLX** (opt-in, macOS only): native Apple Silicon performance

pub mod anomaly;
pub mod backend;
pub mod classify;
pub mod deep_ocr;
pub mod detect;
pub mod instance_seg;
#[cfg(feature = "mlx")]
pub mod mlx_backend;
#[cfg(feature = "onnx")]
pub mod onnx_backend;
pub mod preprocess;
pub mod runtime;
pub mod segment;

use serde::{Deserialize, Serialize};

/// Bounding box for detection results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub confidence: f32,
    pub class_id: u32,
    pub class_name: String,
}

/// Deep learning model type
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum DLModelType {
    Classification,
    ObjectDetection,
    SemanticSegmentation,
    InstanceSegmentation,
    AnomalyDetection,
    OCRDetection,
    OCRRecognition,
}

/// Common preprocessing parameters
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessParams {
    pub input_width: u32,
    pub input_height: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub scale: f32,
    pub swap_rb: bool,
}

impl PreprocessParams {
    /// Standard ImageNet normalization (224x224, mean/std from torchvision)
    pub fn imagenet() -> Self {
        Self {
            input_width: 224,
            input_height: 224,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            scale: 1.0 / 255.0,
            swap_rb: false,
        }
    }

    /// YOLO normalization (0-1 range, no mean/std)
    pub fn yolo(width: u32, height: u32) -> Self {
        Self {
            input_width: width,
            input_height: height,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
            scale: 1.0 / 255.0,
            swap_rb: false,
        }
    }

    /// Simple 0-1 normalization
    pub fn normalize_01(width: u32, height: u32) -> Self {
        Self {
            input_width: width,
            input_height: height,
            mean: [0.0, 0.0, 0.0],
            std: [1.0, 1.0, 1.0],
            scale: 1.0 / 255.0,
            swap_rb: false,
        }
    }
}

// Re-exports
pub use anomaly::{anomaly_heatmap, anomaly_to_region, detect_anomaly, AnomalyResult};
pub use backend::{available_backends, BackendInfo, ExecutionProvider, InferenceBackend};
pub use classify::{classify_image, ClassifyResult};
pub use deep_ocr::{
    ctc_greedy_decode, deep_ocr, detect_text, recognize_text, DeepOcrResult, TextRegion,
    DEFAULT_CHARSET,
};
pub use detect::{detect_objects, DetectionResult};
pub use instance_seg::{segment_instances, InstanceResult, InstanceSegResult};
pub use runtime::DLModel;
pub use segment::{segment_image, SegmentationResult};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_imagenet_params() {
        let p = PreprocessParams::imagenet();
        assert_eq!(p.input_width, 224);
        assert_eq!(p.input_height, 224);
        assert!((p.scale - 1.0 / 255.0).abs() < 1e-7);
        assert!((p.mean[0] - 0.485).abs() < 1e-7);
        assert!((p.std[0] - 0.229).abs() < 1e-7);
        assert!(!p.swap_rb);
    }

    #[test]
    fn test_yolo_params() {
        let p = PreprocessParams::yolo(640, 640);
        assert_eq!(p.input_width, 640);
        assert_eq!(p.input_height, 640);
        assert!((p.mean[0]).abs() < 1e-7);
        assert!((p.std[0] - 1.0).abs() < 1e-7);
        assert!((p.scale - 1.0 / 255.0).abs() < 1e-7);
    }

    #[test]
    fn test_normalize_01_params() {
        let p = PreprocessParams::normalize_01(320, 320);
        assert_eq!(p.input_width, 320);
        assert_eq!(p.input_height, 320);
        assert!((p.mean[0]).abs() < 1e-7);
        assert!((p.std[0] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn test_available_backends() {
        let backends = available_backends();
        assert!(!backends.is_empty());
        // With default features, ONNX should be available
        #[cfg(feature = "onnx")]
        {
            let onnx = backends.iter().find(|b| b.name == "ONNX Runtime");
            assert!(onnx.is_some());
            assert!(onnx.unwrap().available);
            assert!(onnx.unwrap().providers.contains(&"CPU".to_string()));
        }
    }
}
