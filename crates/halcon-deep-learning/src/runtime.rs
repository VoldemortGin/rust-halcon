//! Model runtime — wraps an [`InferenceBackend`] with model metadata.

use halcon_core::HResult;
use ndarray::ArrayD;

use crate::backend::{ExecutionProvider, InferenceBackend};
use crate::{DLModelType, PreprocessParams};

/// A loaded deep learning model ready for inference.
///
/// Combines a backend-agnostic inference session with model metadata
/// (type, preprocessing parameters, class names).
pub struct DLModel {
    backend: Box<dyn InferenceBackend>,
    model_type: DLModelType,
    preprocess: PreprocessParams,
    class_names: Vec<String>,
}

impl DLModel {
    /// Load a model with the given execution provider.
    ///
    /// The appropriate backend is selected automatically based on the provider
    /// and compiled features:
    /// - [`ExecutionProvider::MLX`] selects the MLX backend (requires `mlx` feature).
    /// - All other providers select the ONNX Runtime backend (requires `onnx` feature).
    /// - [`ExecutionProvider::Auto`] tries the best available ONNX provider.
    pub fn load(
        path: &str,
        model_type: DLModelType,
        preprocess: PreprocessParams,
        provider: ExecutionProvider,
    ) -> HResult<Self> {
        Self::load_with_classes(path, model_type, preprocess, Vec::new(), provider)
    }

    /// Load a model with class names and execution provider.
    pub fn load_with_classes(
        path: &str,
        model_type: DLModelType,
        preprocess: PreprocessParams,
        class_names: Vec<String>,
        provider: ExecutionProvider,
    ) -> HResult<Self> {
        let backend: Box<dyn InferenceBackend> = match &provider {
            #[cfg(feature = "mlx")]
            ExecutionProvider::MLX => {
                Box::new(crate::mlx_backend::MlxBackend::new(path)?)
            }
            #[cfg(not(feature = "mlx"))]
            ExecutionProvider::MLX => {
                return Err(halcon_core::HalconError::Other(
                    "MLX backend not available: compile with the `mlx` feature".to_string(),
                ));
            }
            #[cfg(feature = "onnx")]
            _ => {
                Box::new(crate::onnx_backend::OnnxBackend::new(path, &provider)?)
            }
            #[cfg(not(feature = "onnx"))]
            _ => {
                return Err(halcon_core::HalconError::Other(
                    "ONNX backend not available: compile with the `onnx` feature".to_string(),
                ));
            }
        };

        Ok(Self {
            backend,
            model_type,
            preprocess,
            class_names,
        })
    }

    /// Create a model from an explicit backend instance.
    pub fn load_with_backend(
        backend: Box<dyn InferenceBackend>,
        model_type: DLModelType,
        preprocess: PreprocessParams,
    ) -> Self {
        Self {
            backend,
            model_type,
            preprocess,
            class_names: Vec::new(),
        }
    }

    /// Get model type.
    pub fn model_type(&self) -> DLModelType {
        self.model_type
    }

    /// Get input dimensions (width, height).
    pub fn input_size(&self) -> (u32, u32) {
        (self.preprocess.input_width, self.preprocess.input_height)
    }

    /// Get preprocessing parameters.
    pub fn preprocess_params(&self) -> &PreprocessParams {
        &self.preprocess
    }

    /// Get class names.
    pub fn class_names(&self) -> &[String] {
        &self.class_names
    }

    /// Set class names.
    pub fn set_class_names(&mut self, names: Vec<String>) {
        self.class_names = names;
    }

    /// Run raw inference — delegates to the underlying backend.
    ///
    /// Input: NCHW f32 tensor.
    /// Output: list of output tensors as `ArrayD<f32>`.
    pub fn infer(&self, input: &ArrayD<f32>) -> HResult<Vec<ArrayD<f32>>> {
        self.backend.infer(input)
    }

    /// Name of the active backend (e.g. "ONNX Runtime").
    pub fn backend_name(&self) -> &str {
        self.backend.backend_name()
    }

    /// Active execution provider (e.g. "CPU", "CUDA").
    pub fn execution_provider(&self) -> &str {
        self.backend.execution_provider()
    }
}
