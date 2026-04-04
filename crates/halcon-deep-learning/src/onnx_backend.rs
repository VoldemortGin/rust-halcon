//! ONNX Runtime backend implementation.
//!
//! Supports CPU, CUDA, TensorRT, and CoreML execution providers
//! depending on compiled features.

#![cfg(feature = "onnx")]

use std::sync::Mutex;

use halcon_core::{HResult, HalconError};
use ndarray::ArrayD;
use ort::session::Session;
use ort::value::{TensorRef, Value};

use crate::backend::{ExecutionProvider, InferenceBackend};

/// ONNX Runtime inference backend.
pub struct OnnxBackend {
    session: Mutex<Session>,
    provider_name: String,
}

impl OnnxBackend {
    /// Create a new ONNX Runtime session from a model file.
    ///
    /// The execution provider is selected based on `provider`:
    /// - [`ExecutionProvider::CUDA`]: uses CUDA EP (requires `onnx-cuda` feature)
    /// - [`ExecutionProvider::CoreML`]: uses CoreML EP (requires `onnx-coreml` feature)
    /// - [`ExecutionProvider::Auto`]: tries CUDA, then CoreML, then falls back to CPU
    /// - Anything else: CPU
    pub fn new(path: &str, provider: &ExecutionProvider) -> HResult<Self> {
        let mut builder = Session::builder()
            .map_err(|e| HalconError::Other(format!("ORT session builder: {e}")))?;

        let provider_name = match provider {
            ExecutionProvider::CUDA { device_id } => {
                #[cfg(feature = "onnx-cuda")]
                {
                    builder = builder
                        .with_execution_providers([
                            ort::ep::CUDA::default()
                                .with_device_id(*device_id)
                                .build(),
                        ])
                        .map_err(|e| HalconError::Other(format!("CUDA EP: {e}")))?;
                    format!("CUDA(device={})", device_id)
                }
                #[cfg(not(feature = "onnx-cuda"))]
                {
                    let _ = device_id;
                    "CPU".to_string()
                }
            }
            ExecutionProvider::CoreML { use_neural_engine } => {
                #[cfg(feature = "onnx-coreml")]
                {
                    let mut coreml = ort::ep::CoreML::default();
                    if *use_neural_engine {
                        coreml = coreml.with_ane_only();
                    }
                    builder = builder
                        .with_execution_providers([coreml.build()])
                        .map_err(|e| HalconError::Other(format!("CoreML EP: {e}")))?;
                    if *use_neural_engine {
                        "CoreML(ANE)".to_string()
                    } else {
                        "CoreML".to_string()
                    }
                }
                #[cfg(not(feature = "onnx-coreml"))]
                {
                    let _ = use_neural_engine;
                    "CPU".to_string()
                }
            }
            ExecutionProvider::Auto => {
                #[allow(unused_mut)]
                let mut providers = Vec::new();
                #[allow(unused_mut)]
                let mut name = "CPU".to_string();

                #[cfg(feature = "onnx-cuda")]
                {
                    providers.push(ort::ep::CUDA::default().build());
                    name = "Auto(CUDA>CoreML>CPU)".to_string();
                }
                #[cfg(feature = "onnx-coreml")]
                {
                    providers.push(ort::ep::CoreML::default().build());
                    if name == "CPU" {
                        name = "Auto(CoreML>CPU)".to_string();
                    }
                }

                if !providers.is_empty() {
                    builder = builder
                        .with_execution_providers(providers)
                        .map_err(|e| HalconError::Other(format!("Auto EP: {e}")))?;
                }

                name
            }
            _ => "CPU".to_string(),
        };

        let session = builder
            .commit_from_file(path)
            .map_err(|e| HalconError::Other(format!("Failed to load model from '{path}': {e}")))?;

        Ok(Self {
            session: Mutex::new(session),
            provider_name,
        })
    }
}

impl InferenceBackend for OnnxBackend {
    fn infer(&self, input: &ArrayD<f32>) -> HResult<Vec<ArrayD<f32>>> {
        let input_ref = TensorRef::<f32>::from_array_view(input)
            .map_err(|e| HalconError::Other(format!("Failed to create input tensor: {e}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|e| HalconError::Other(format!("Failed to lock session: {e}")))?;

        let outputs = session
            .run(ort::inputs![input_ref])
            .map_err(|e| HalconError::Other(format!("Inference failed: {e}")))?;

        let mut result = Vec::new();
        for i in 0..outputs.len() {
            let value: &Value = &outputs[i];
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| HalconError::Other(format!("Failed to extract output tensor: {e}")))?;

            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let array = ArrayD::from_shape_vec(ndarray::IxDyn(&dims), data.to_vec())
                .map_err(|e| HalconError::Other(format!("Failed to create ndarray: {e}")))?;

            result.push(array);
        }

        Ok(result)
    }

    fn backend_name(&self) -> &str {
        "ONNX Runtime"
    }

    fn execution_provider(&self) -> &str {
        &self.provider_name
    }
}
