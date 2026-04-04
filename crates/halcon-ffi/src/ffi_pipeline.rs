//! FFI bindings for pipeline execution.

use std::ffi::{c_char, CStr, CString};
use std::ptr;

use halcon_core::HImage;
use halcon_pipeline::{Pipeline, PipelineValue};

use crate::{ffi_try, set_error};

/// 从 JSON 字符串创建 Pipeline
#[unsafe(no_mangle)]
pub extern "C" fn halcon_pipeline_from_json(json: *const c_char) -> *mut Pipeline {
    if json.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }
    let pipeline = ffi_try!({
        let json_str = unsafe { CStr::from_ptr(json) }
            .to_str()
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))?;
        Pipeline::from_json(json_str)
    });
    Box::into_raw(Box::new(pipeline))
}

/// 释放 Pipeline
#[unsafe(no_mangle)]
pub extern "C" fn halcon_pipeline_free(pipeline: *mut Pipeline) {
    if !pipeline.is_null() {
        unsafe {
            drop(Box::from_raw(pipeline));
        }
    }
}

/// 将 Pipeline 序列化为 JSON 字符串
///
/// 返回的字符串必须用 `halcon_string_free` 释放。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_pipeline_to_json(pipeline: *const Pipeline) -> *mut c_char {
    if pipeline.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }
    let json = ffi_try!({
        let p = unsafe { &*pipeline };
        p.to_json()
    });
    match CString::new(json) {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_error(&e.to_string());
            ptr::null_mut()
        }
    }
}

/// 释放由 FFI 函数返回的字符串
#[unsafe(no_mangle)]
pub extern "C" fn halcon_string_free(s: *mut c_char) {
    if !s.is_null() {
        unsafe {
            drop(CString::from_raw(s));
        }
    }
}

/// 执行 Pipeline，返回 JSON 格式的结果
///
/// 输入图像作为 Pipeline 的初始输入。
/// 返回 JSON 字符串，包含每个步骤的输出和执行时间。
/// 返回的字符串必须用 `halcon_string_free` 释放。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_pipeline_execute(
    pipeline: *const Pipeline,
    input: *const HImage,
) -> *mut c_char {
    if pipeline.is_null() || input.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let json = ffi_try!({
        let p = unsafe { &*pipeline };
        let img = unsafe { &*input };
        let input_val = PipelineValue::Image(img.clone());
        let results = p.execute(input_val)?;

        // Build a JSON summary of results
        let summary: Vec<serde_json::Value> = results
            .iter()
            .map(|r| {
                serde_json::json!({
                    "step_id": r.step_id,
                    "duration_ms": r.duration_ms,
                    "output_type": match &r.output {
                        PipelineValue::Image(_) => "Image",
                        PipelineValue::Region(_) => "Region",
                        PipelineValue::Regions(rs) => {
                            // Include count info for regions
                            return serde_json::json!({
                                "step_id": r.step_id,
                                "duration_ms": r.duration_ms,
                                "output_type": "Regions",
                                "count": rs.len(),
                            });
                        }
                        PipelineValue::Number(n) => {
                            return serde_json::json!({
                                "step_id": r.step_id,
                                "duration_ms": r.duration_ms,
                                "output_type": "Number",
                                "value": n,
                            });
                        }
                        PipelineValue::Text(s) => {
                            return serde_json::json!({
                                "step_id": r.step_id,
                                "duration_ms": r.duration_ms,
                                "output_type": "Text",
                                "value": s,
                            });
                        }
                    },
                })
            })
            .collect();

        let json_str = serde_json::to_string(&summary)
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))?;
        Ok::<String, halcon_core::HalconError>(json_str)
    });

    match CString::new(json) {
        Ok(cs) => cs.into_raw(),
        Err(e) => {
            set_error(&e.to_string());
            ptr::null_mut()
        }
    }
}
