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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    // ── 1. create + free ──────────────────────────────────────────────────

    #[test]
    fn test_measure_create_and_free() {
        let handle = halcon_measure_create(50.0, 50.0, 20.0, 5.0, 0.0);
        assert!(!handle.is_null(), "measure_create should return non-null");
        halcon_measure_free(handle);
    }

    // ── 2. measure_pos with vertical edge ─────────────────────────────────

    #[test]
    fn test_measure_pos_finds_edge() {
        // Create a 100x100 image with a vertical edge at col 50
        // Left half = 0, right half = 255
        let width = 100u32;
        let height = 100u32;
        let stride = width;
        let mut pixels = vec![0u8; (stride * height) as usize];
        for r in 0..height {
            for c in 50..width {
                pixels[(r * stride + c) as usize] = 255;
            }
        }
        let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 0);
        assert!(!img.is_null());

        // Horizontal scan through center: row=50, col=50, half-length along scan=30, half-width=5, angle=0
        let handle = halcon_measure_create(50.0, 50.0, 30.0, 5.0, 0.0);
        assert!(!handle.is_null());

        let mut rows = [0.0f64; 10];
        let mut cols = [0.0f64; 10];
        let mut amplitudes = [0.0f64; 10];
        let mut num_edges = 0u32;

        let ret = halcon_measure_pos(
            img,
            handle,
            1.0,   // sigma
            10.0,  // threshold
            2,     // EdgeTransition::All
            rows.as_mut_ptr(),
            cols.as_mut_ptr(),
            amplitudes.as_mut_ptr(),
            10,
            &mut num_edges,
        );
        assert_eq!(ret, 0, "measure_pos should succeed");
        assert!(num_edges > 0, "should find at least one edge, got {num_edges}");

        // Edge should be near col 50
        let found_near_50 = (0..num_edges as usize).any(|i| (cols[i] - 50.0).abs() < 5.0);
        assert!(
            found_near_50,
            "expected an edge near col 50, edges at cols: {:?}",
            &cols[..num_edges as usize]
        );

        halcon_measure_free(handle);
        halcon_image_free(img);
    }

    // ── 3. null pointer: free ─────────────────────────────────────────────

    #[test]
    fn test_measure_free_null_is_noop() {
        halcon_measure_free(std::ptr::null_mut()); // should not crash
    }

    // ── 4. null pointer: measure_pos ──────────────────────────────────────

    #[test]
    fn test_measure_pos_null_returns_error() {
        let mut rows = [0.0f64; 10];
        let mut cols = [0.0f64; 10];
        let mut amplitudes = [0.0f64; 10];
        let mut num_edges = 0u32;

        let ret = halcon_measure_pos(
            std::ptr::null(),
            std::ptr::null(),
            1.0,
            10.0,
            2,
            rows.as_mut_ptr(),
            cols.as_mut_ptr(),
            amplitudes.as_mut_ptr(),
            10,
            &mut num_edges,
        );
        assert_eq!(ret, -1, "measure_pos with null should return -1");
    }
}
