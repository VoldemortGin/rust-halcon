//! FFI bindings for 1D measurement / caliper tools.

use halcon_core::HImage;
use halcon_imgproc::{EdgeTransition, MeasureHandle};

use crate::{ffi_try_val, set_error};

/// 将 u32 转换为 EdgeTransition 枚举
///
/// 0=Positive, 1=Negative, 2=All
fn u32_to_edge_transition(v: u32) -> halcon_core::HResult<EdgeTransition> {
    match v {
        0 => Ok(EdgeTransition::Positive),
        1 => Ok(EdgeTransition::Negative),
        2 => Ok(EdgeTransition::All),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知边缘过渡类型 ID: {}",
            v
        ))),
    }
}

// === MeasureHandle lifecycle ===

/// 创建测量句柄
#[unsafe(no_mangle)]
pub extern "C" fn halcon_measure_create(
    center_row: f64,
    center_col: f64,
    length1: f64,
    length2: f64,
    angle: f64,
) -> *mut MeasureHandle {
    Box::into_raw(Box::new(MeasureHandle::new(
        center_row, center_col, length1, length2, angle,
    )))
}

/// 释放测量句柄
#[unsafe(no_mangle)]
pub extern "C" fn halcon_measure_free(handle: *mut MeasureHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

// === Measurement operations ===

/// 在图像上沿测量方向查找边缘
///
/// 结果写入预分配的数组中：rows, cols, amplitudes。
/// `max_edges` 为预分配数组的容量。
/// `num_edges` 被写入实际找到的边缘数。
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_measure_pos(
    image: *const HImage,
    handle: *const MeasureHandle,
    sigma: f64,
    threshold: f64,
    transition: u32,
    rows: *mut f64,
    cols: *mut f64,
    amplitudes: *mut f64,
    max_edges: u32,
    num_edges: *mut u32,
) -> i32 {
    if image.is_null()
        || handle.is_null()
        || rows.is_null()
        || cols.is_null()
        || amplitudes.is_null()
        || num_edges.is_null()
    {
        set_error("null pointer");
        return -1;
    }

    ffi_try_val!(-1, {
        let img = unsafe { &*image };
        let h = unsafe { &*handle };
        let trans = u32_to_edge_transition(transition)?;
        let edges = halcon_imgproc::measure_pos(img, h, sigma, threshold, trans)?;

        let n = edges.len().min(max_edges as usize);
        unsafe {
            *num_edges = n as u32;
            for i in 0..n {
                *rows.add(i) = edges[i].row;
                *cols.add(i) = edges[i].col;
                *amplitudes.add(i) = edges[i].amplitude;
            }
        }
        Ok::<i32, halcon_core::HalconError>(0)
    })
}
