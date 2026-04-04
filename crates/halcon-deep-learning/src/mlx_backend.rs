//! Apple MLX backend (stub implementation).
//!
//! Provides native Apple Silicon inference via `mlx-rs`.
//! Currently a placeholder — specific model architectures will be added
//! incrementally.

#![cfg(feature = "mlx")]

use halcon_core::{HResult, HalconError};
use ndarray::ArrayD;

use crate::backend::InferenceBackend;

/// Apple MLX inference backend.
///
/// MLX does not load ONNX files directly; instead, model architectures must be
/// defined in code and weights loaded from safetensors files.  This stub
/// compiles and satisfies the [`InferenceBackend`] trait so that the rest of
/// the crate can be developed against it.  Actual model architecture
/// implementations (MobileNet, ResNet, YOLO, etc.) will be added later.
pub struct MlxBackend {
    model_path: String,
}

impl MlxBackend {
    /// Create a new MLX backend pointing at a weights directory / file.
    ///
    /// Currently accepts the path but does not load any weights — every call
    /// to [`infer`](InferenceBackend::infer) will return an error describing
    /// which model architecture is needed.
    pub fn new(path: &str) -> HResult<Self> {
        Ok(Self {
            model_path: path.to_string(),
        })
    }
}

impl InferenceBackend for MlxBackend {
    fn infer(&self, _input: &ArrayD<f32>) -> HResult<Vec<ArrayD<f32>>> {
        Err(HalconError::Other(format!(
            "MLX backend: model architecture not yet implemented for '{}'. \
             MLX requires model architectures to be defined in code. \
             Supported architectures will be added incrementally.",
            self.model_path,
        )))
    }

    fn backend_name(&self) -> &str {
        "Apple MLX"
    }

    fn execution_provider(&self) -> &str {
        "MLX"
    }
}
