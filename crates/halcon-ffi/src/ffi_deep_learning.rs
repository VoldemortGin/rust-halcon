//! FFI bindings for deep learning inference.

use std::ffi::{c_char, CStr, CString};
use std::ptr;

use halcon_core::HImage;
use halcon_deep_learning::{
    anomaly_heatmap, available_backends, classify_image, detect_anomaly, detect_objects,
    segment_image, DLModel, DLModelType, ExecutionProvider, PreprocessParams, SegmentationResult,
};

use crate::{ffi_try, set_error};

// ---------------------------------------------------------------------------
// Model lifecycle
// ---------------------------------------------------------------------------

/// Load a deep learning model from the given path.
///
/// `model_type`: 0=Classification, 1=ObjectDetection, 2=SemanticSegmentation,
///               3=InstanceSegmentation, 4=AnomalyDetection, 5=OCRDetection, 6=OCRRecognition
///
/// `execution_provider`: 0=CPU, 1=CUDA(device 0), 2=CoreML(Neural Engine), 3=Auto
///
/// Returns an opaque `DLModel` pointer. Must be freed with `halcon_dl_model_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_model_load(
    path: *const c_char,
    model_type: u32,
    execution_provider: u32,
    input_width: u32,
    input_height: u32,
) -> *mut DLModel {
    if path.is_null() {
        set_error("null pointer: path");
        return ptr::null_mut();
    }

    let model = ffi_try!({
        let path_str = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))?;

        let mt = u32_to_dl_model_type(model_type)?;
        let ep = u32_to_execution_provider(execution_provider)?;
        let pp = preprocess_params_for(mt, input_width, input_height);

        DLModel::load(path_str, mt, pp, ep)
    });

    Box::into_raw(Box::new(model))
}

/// Free a `DLModel`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_model_free(model: *mut DLModel) {
    if !model.is_null() {
        unsafe {
            drop(Box::from_raw(model));
        }
    }
}

/// Set class names on a loaded model.
///
/// `names` is an array of `count` C strings.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_model_set_class_names(
    model: *mut DLModel,
    names: *const *const c_char,
    count: u32,
) {
    if model.is_null() || names.is_null() {
        set_error("null pointer");
        return;
    }

    let m = unsafe { &mut *model };
    let mut class_names = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let name_ptr = unsafe { *names.add(i) };
        if name_ptr.is_null() {
            class_names.push(String::new());
        } else {
            match unsafe { CStr::from_ptr(name_ptr) }.to_str() {
                Ok(s) => class_names.push(s.to_owned()),
                Err(_) => class_names.push(String::new()),
            }
        }
    }
    m.set_class_names(class_names);
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

/// Classify an image. Returns a JSON string with results.
///
/// The caller must free the returned string with `halcon_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_classify(
    model: *const DLModel,
    image: *const HImage,
    top_k: u32,
) -> *mut c_char {
    if model.is_null() || image.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let json = ffi_try!({
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let result = classify_image(m, img, top_k as usize)?;
        serde_json::to_string(&result)
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))
    });

    cstring_into_raw(json)
}

// ---------------------------------------------------------------------------
// Object Detection
// ---------------------------------------------------------------------------

/// Detect objects in an image. Returns a JSON string with detections.
///
/// The caller must free the returned string with `halcon_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_detect(
    model: *const DLModel,
    image: *const HImage,
    conf_threshold: f32,
    nms_threshold: f32,
) -> *mut c_char {
    if model.is_null() || image.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let json = ffi_try!({
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let result = detect_objects(m, img, conf_threshold, nms_threshold)?;
        serde_json::to_string(&result)
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))
    });

    cstring_into_raw(json)
}

// ---------------------------------------------------------------------------
// Semantic Segmentation
// ---------------------------------------------------------------------------

/// Run semantic segmentation. Returns a Mono8 label image.
///
/// Each pixel value is the class ID (0..num_classes-1).
/// The caller must free the returned image with `halcon_image_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_segment(
    model: *const DLModel,
    image: *const HImage,
) -> *mut HImage {
    if model.is_null() || image.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let label_image = ffi_try!({
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let result = segment_image(m, img)?;
        segmentation_to_mono8(&result)
    });

    Box::into_raw(Box::new(label_image))
}

// ---------------------------------------------------------------------------
// Anomaly Detection
// ---------------------------------------------------------------------------

/// Detect anomaly in an image. Returns a JSON string with score and is_anomalous.
///
/// The caller must free the returned string with `halcon_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_detect_anomaly(
    model: *const DLModel,
    image: *const HImage,
    threshold: f32,
) -> *mut c_char {
    if model.is_null() || image.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let json = ffi_try!({
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let result = detect_anomaly(m, img, threshold)?;
        // Serialize a lightweight summary (without the full score_map)
        let summary = serde_json::json!({
            "score": result.score,
            "is_anomalous": result.is_anomalous,
            "threshold": result.threshold,
            "score_width": result.score_width,
            "score_height": result.score_height,
        });
        serde_json::to_string(&summary)
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))
    });

    cstring_into_raw(json)
}

/// Generate an anomaly heatmap image (Rgb24).
///
/// The caller must free the returned image with `halcon_image_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_anomaly_heatmap(
    model: *const DLModel,
    image: *const HImage,
    threshold: f32,
) -> *mut HImage {
    if model.is_null() || image.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let heatmap = ffi_try!({
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let result = detect_anomaly(m, img, threshold)?;
        anomaly_heatmap(&result)
    });

    Box::into_raw(Box::new(heatmap))
}

// ---------------------------------------------------------------------------
// Backend Info
// ---------------------------------------------------------------------------

/// Query available inference backends. Returns a JSON array string.
///
/// The caller must free the returned string with `halcon_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dl_available_backends() -> *mut c_char {
    let json = match std::panic::catch_unwind(|| {
        let backends = available_backends();
        serde_json::to_string(&backends)
    }) {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            set_error(&e.to_string());
            return ptr::null_mut();
        }
        Err(_) => {
            set_error("Rust panic caught at FFI boundary");
            return ptr::null_mut();
        }
    };

    cstring_into_raw(json)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a Rust `String` to a `*mut c_char` (caller-owned).
fn cstring_into_raw(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_error(&e.to_string());
            ptr::null_mut()
        }
    }
}

/// Convert a `SegmentationResult` class map to a Mono8 `HImage`.
fn segmentation_to_mono8(result: &SegmentationResult) -> halcon_core::HResult<HImage> {
    let w = result.width;
    let h = result.height;
    let pixels: Vec<u8> = result
        .class_map
        .iter()
        .map(|&c| c.min(255) as u8)
        .collect();
    HImage::new(&pixels, w, h, w, halcon_core::PixelFormat::Mono8)
}

/// Map u32 to `DLModelType`.
pub(crate) fn u32_to_dl_model_type(v: u32) -> halcon_core::HResult<DLModelType> {
    match v {
        0 => Ok(DLModelType::Classification),
        1 => Ok(DLModelType::ObjectDetection),
        2 => Ok(DLModelType::SemanticSegmentation),
        3 => Ok(DLModelType::InstanceSegmentation),
        4 => Ok(DLModelType::AnomalyDetection),
        5 => Ok(DLModelType::OCRDetection),
        6 => Ok(DLModelType::OCRRecognition),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "Unknown DL model type ID: {v}"
        ))),
    }
}

/// Map u32 to `ExecutionProvider`.
pub(crate) fn u32_to_execution_provider(v: u32) -> halcon_core::HResult<ExecutionProvider> {
    match v {
        0 => Ok(ExecutionProvider::CPU),
        1 => Ok(ExecutionProvider::CUDA { device_id: 0 }),
        2 => Ok(ExecutionProvider::CoreML {
            use_neural_engine: true,
        }),
        3 => Ok(ExecutionProvider::Auto),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "Unknown execution provider ID: {v}"
        ))),
    }
}

/// Select appropriate preprocessing parameters for the model type.
fn preprocess_params_for(mt: DLModelType, width: u32, height: u32) -> PreprocessParams {
    match mt {
        DLModelType::Classification => {
            let mut p = PreprocessParams::imagenet();
            p.input_width = width;
            p.input_height = height;
            p
        }
        DLModelType::ObjectDetection | DLModelType::InstanceSegmentation => {
            PreprocessParams::yolo(width, height)
        }
        _ => PreprocessParams::normalize_01(width, height),
    }
}
