//! halcon-ffi: C FFI 导出层
//!
//! 所有 Rust 功能通过本 crate 导出为 C ABI 函数，
//! 供 SwiftUI 等前端通过不透明句柄调用。
//!
//! 设计原则：
//! - 不透明句柄模式：外部只持有指针，不知道内部结构
//! - 错误通过返回 null 指针或错误码表示
//! - 线程局部存储保存最近一次错误信息
//! - 所有函数都 catch_unwind，绝不让 panic 穿越 FFI 边界

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::ptr;

use halcon_core::PixelFormat;

// === Sub-modules ===

pub mod ffi_image;
pub mod ffi_filter;
pub mod ffi_threshold;
pub mod ffi_edge;
pub mod ffi_morphology;
pub mod ffi_color;
pub mod ffi_contour;
pub mod ffi_region;
pub mod ffi_arithmetic;
pub mod ffi_histogram;
pub mod ffi_transform;
pub mod ffi_measure;
pub mod ffi_matching;
pub mod ffi_pipeline;
pub mod ffi_deep_learning;

// === 线程局部错误存储 ===

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

pub(crate) fn set_error(msg: &str) {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = CString::new(msg).ok();
    });
}

pub(crate) fn clear_error() {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = None;
    });
}

/// 获取最近一次错误信息。返回 null 表示无错误。
/// 返回的字符串指针在下次调用任何 halcon_ 函数前有效。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_last_error() -> *const c_char {
    LAST_ERROR.with(|e| {
        e.borrow()
            .as_ref()
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    })
}

/// 安全包装：catch_unwind + Result 处理
macro_rules! ffi_try {
    ($body:expr) => {{
        $crate::clear_error();
        match ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| $body)) {
            Ok(Ok(val)) => val,
            Ok(Err(e)) => {
                $crate::set_error(&e.to_string());
                return ::std::ptr::null_mut();
            }
            Err(_) => {
                $crate::set_error("Rust panic caught at FFI boundary");
                return ::std::ptr::null_mut();
            }
        }
    }};
}

macro_rules! ffi_try_val {
    ($default:expr, $body:expr) => {{
        $crate::clear_error();
        match ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| $body)) {
            Ok(Ok(val)) => val,
            Ok(Err(e)) => {
                $crate::set_error(&e.to_string());
                return $default;
            }
            Err(_) => {
                $crate::set_error("Rust panic caught at FFI boundary");
                return $default;
            }
        }
    }};
}

pub(crate) use ffi_try;
pub(crate) use ffi_try_val;

// === 辅助函数 ===

pub(crate) fn u32_to_pixel_format(v: u32) -> halcon_core::HResult<PixelFormat> {
    match v {
        0 => Ok(PixelFormat::Mono8),
        1 => Ok(PixelFormat::Mono16),
        2 => Ok(PixelFormat::Float32),
        3 => Ok(PixelFormat::Rgb24),
        4 => Ok(PixelFormat::Bgr24),
        5 => Ok(PixelFormat::Rgba32),
        6 => Ok(PixelFormat::Bgra32),
        _ => Err(halcon_core::HalconError::UnsupportedFormat(format!(
            "未知格式 ID: {}",
            v
        ))),
    }
}

pub(crate) fn pixel_format_to_u32(f: PixelFormat) -> u32 {
    match f {
        PixelFormat::Mono8 => 0,
        PixelFormat::Mono16 => 1,
        PixelFormat::Float32 => 2,
        PixelFormat::Rgb24 => 3,
        PixelFormat::Bgr24 => 4,
        PixelFormat::Rgba32 => 5,
        PixelFormat::Bgra32 => 6,
    }
}

/// 将 u32 转换为结构元素形状
///
/// 0=Rect, 1=Cross, 2=Ellipse
pub(crate) fn u32_to_kernel_shape(v: u32) -> halcon_core::HResult<halcon_imgproc::KernelShape> {
    match v {
        0 => Ok(halcon_imgproc::KernelShape::Rect),
        1 => Ok(halcon_imgproc::KernelShape::Cross),
        2 => Ok(halcon_imgproc::KernelShape::Ellipse),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知结构元素形状 ID: {}",
            v
        ))),
    }
}

/// 将 u32 转换为轮廓查找模式
///
/// 0=External, 1=List, 2=CComp, 3=Tree
pub(crate) fn u32_to_retrieval_mode(v: u32) -> halcon_core::HResult<halcon_imgproc::RetrievalMode> {
    match v {
        0 => Ok(halcon_imgproc::RetrievalMode::External),
        1 => Ok(halcon_imgproc::RetrievalMode::List),
        2 => Ok(halcon_imgproc::RetrievalMode::CComp),
        3 => Ok(halcon_imgproc::RetrievalMode::Tree),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知轮廓查找模式 ID: {}",
            v
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::{halcon_image_free, halcon_image_zeros};

    #[test]
    fn test_error_set_on_failure() {
        // Call with invalid format (99) → should fail and set error
        let img = halcon_image_zeros(10, 10, 99);
        assert!(img.is_null());

        let err = halcon_last_error();
        assert!(!err.is_null(), "expected error to be set after failure");
        let msg = unsafe { std::ffi::CStr::from_ptr(err) }.to_str().unwrap();
        assert!(!msg.is_empty(), "error message should not be empty");
    }

    #[test]
    fn test_error_cleared_on_success() {
        // First, trigger an error
        let bad = halcon_image_zeros(10, 10, 99);
        assert!(bad.is_null());
        assert!(!halcon_last_error().is_null());

        // Now make a successful call — error should be cleared
        let good = halcon_image_zeros(10, 10, 0);
        assert!(!good.is_null());

        let err = halcon_last_error();
        assert!(err.is_null(), "error should be cleared after successful call");

        halcon_image_free(good);
    }

    #[test]
    fn test_no_error_initially() {
        // On a fresh thread, halcon_last_error should return null.
        // We run this in a new thread to guarantee clean state.
        let handle = std::thread::spawn(|| {
            let err = halcon_last_error();
            assert!(err.is_null(), "expected no error on fresh thread");
        });
        handle.join().unwrap();
    }
}
