//! Backend trait for abstracting inference engines.
//!
//! Provides a common interface for ONNX Runtime, Apple MLX, and potentially
//! other backends.

use halcon_core::HResult;
use ndarray::ArrayD;
use serde::{Deserialize, Serialize};

/// Execution provider preference for inference backends.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ExecutionProvider {
    /// CPU-only execution (always available)
    CPU,
    /// NVIDIA CUDA GPU acceleration
    CUDA { device_id: i32 },
    /// Apple CoreML (Neural Engine / GPU / CPU)
    CoreML { use_neural_engine: bool },
    /// Apple MLX framework (Apple Silicon native)
    MLX,
    /// Automatically select the best available provider
    Auto,
}

/// Backend-agnostic inference session.
///
/// Implementations wrap a loaded model and provide a uniform `infer` method
/// regardless of the underlying runtime (ONNX Runtime, MLX, etc.).
pub trait InferenceBackend: Send + Sync {
    /// Run inference on a preprocessed input tensor.
    ///
    /// - `input`: NCHW f32 tensor (batch, channels, height, width)
    /// - Returns: list of output tensors
    fn infer(&self, input: &ArrayD<f32>) -> HResult<Vec<ArrayD<f32>>>;

    /// Get the name of this backend (e.g. "ONNX Runtime", "Apple MLX").
    fn backend_name(&self) -> &str;

    /// Get the active execution provider (e.g. "CPU", "CUDA", "CoreML").
    fn execution_provider(&self) -> &str;
}

/// Information about an available backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendInfo {
    pub name: String,
    pub providers: Vec<String>,
    pub available: bool,
}

/// Query which backends and execution providers are compiled in.
pub fn available_backends() -> Vec<BackendInfo> {
    let mut backends = Vec::new();

    #[cfg(feature = "onnx")]
    {
        #[allow(unused_mut)]
        let mut providers = vec!["CPU".to_string()];
        #[cfg(feature = "onnx-cuda")]
        providers.push("CUDA".to_string());
        #[cfg(feature = "onnx-tensorrt")]
        providers.push("TensorRT".to_string());
        #[cfg(feature = "onnx-coreml")]
        providers.push("CoreML".to_string());

        backends.push(BackendInfo {
            name: "ONNX Runtime".to_string(),
            providers,
            available: true,
        });
    }

    #[cfg(feature = "mlx")]
    {
        backends.push(BackendInfo {
            name: "Apple MLX".to_string(),
            providers: vec!["MLX".to_string()],
            available: true,
        });
    }

    // If no backend is compiled in, report that.
    if backends.is_empty() {
        backends.push(BackendInfo {
            name: "None".to_string(),
            providers: Vec::new(),
            available: false,
        });
    }

    backends
}
