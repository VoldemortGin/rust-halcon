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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    // ── 1. pipeline from JSON + to_json + free ────────────────────────────

    #[test]
    fn test_pipeline_from_json_roundtrip() {
        unsafe {
            let json = CString::new(
                r#"{"steps":[{"id":"thresh","op":"Threshold","params":{"low":100,"high":255}}]}"#,
            )
            .unwrap();

            let pipeline = halcon_pipeline_from_json(json.as_ptr());
            assert!(!pipeline.is_null(), "pipeline_from_json should return non-null");

            let json_out = halcon_pipeline_to_json(pipeline);
            assert!(!json_out.is_null(), "pipeline_to_json should return non-null");

            // Verify the string contains "Threshold"
            let out_str = CStr::from_ptr(json_out).to_str().unwrap();
            assert!(
                out_str.contains("Threshold"),
                "JSON output should contain 'Threshold', got: {out_str}"
            );

            halcon_string_free(json_out);
            halcon_pipeline_free(pipeline);
        }
    }

    // ── 2. invalid JSON → null + error ────────────────────────────────────

    #[test]
    fn test_pipeline_invalid_json_returns_null() {
        let json = CString::new("this is not valid json {{{").unwrap();
        let pipeline = halcon_pipeline_from_json(json.as_ptr());
        assert!(pipeline.is_null(), "invalid JSON should return null");

        let err = crate::halcon_last_error();
        assert!(!err.is_null(), "error should be set after invalid JSON");
    }

    // ── 3. pipeline execute ───────────────────────────────────────────────

    #[test]
    fn test_pipeline_execute() {
        unsafe {
            let json = CString::new(
                r#"{"steps":[{"id":"thresh","op":"Threshold","params":{"low":100,"high":255}}]}"#,
            )
            .unwrap();

            let pipeline = halcon_pipeline_from_json(json.as_ptr());
            assert!(!pipeline.is_null());

            // Create an image with some bright pixels
            let width = 100u32;
            let height = 100u32;
            let stride = width;
            let mut pixels = vec![0u8; (stride * height) as usize];
            for r in 20..80u32 {
                for c in 20..80u32 {
                    pixels[(r * stride + c) as usize] = 200;
                }
            }
            let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 0);
            assert!(!img.is_null());

            let result = halcon_pipeline_execute(pipeline, img);
            assert!(!result.is_null(), "pipeline_execute should return non-null result");

            // Result should be valid JSON
            let result_str = CStr::from_ptr(result).to_str().unwrap();
            assert!(
                result_str.starts_with('['),
                "result should be JSON array, got: {result_str}"
            );
            assert!(
                result_str.contains("thresh"),
                "result should contain step id 'thresh', got: {result_str}"
            );

            halcon_string_free(result);
            halcon_image_free(img);
            halcon_pipeline_free(pipeline);
        }
    }

    // ── 4. null pointer safety ────────────────────────────────────────────

    #[test]
    fn test_pipeline_free_null() {
        halcon_pipeline_free(std::ptr::null_mut()); // should not crash
    }

    #[test]
    fn test_string_free_null() {
        halcon_string_free(std::ptr::null_mut()); // should not crash
    }

    #[test]
    fn test_pipeline_to_json_null() {
        let result = halcon_pipeline_to_json(std::ptr::null());
        assert!(result.is_null(), "to_json on null should return null");
    }

    #[test]
    fn test_pipeline_execute_null() {
        let result = halcon_pipeline_execute(std::ptr::null(), std::ptr::null());
        assert!(result.is_null(), "execute on null should return null");
    }
}
