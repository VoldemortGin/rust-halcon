//! FFI bindings for histogram and gray value analysis.

use std::ptr;

use halcon_core::{HImage, HRegion};

use crate::{ffi_try_val, set_error};

/// 计算区域内的灰度直方图（256 bins，仅 Mono8）
///
/// 返回指向 u32[count] 数组的指针。`count` 被写入元素个数（通常 256）。
/// 调用方必须用 `halcon_histo_free` 释放返回的数组。
/// `region` 可以为 null，此时计算全图直方图。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_gray_histo(
    image: *const HImage,
    region: *const HRegion,
    count: *mut u32,
) -> *mut u32 {
    if image.is_null() || count.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let hist = if region.is_null() {
        // Full image histogram
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let img = unsafe { &*image };
            halcon_imgproc::gray_histo_full(img)
        })) {
            Ok(Ok(h)) => h,
            Ok(Err(e)) => {
                set_error(&e.to_string());
                return ptr::null_mut();
            }
            Err(_) => {
                set_error("Rust panic caught at FFI boundary");
                return ptr::null_mut();
            }
        }
    } else {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let img = unsafe { &*image };
            let reg = unsafe { &*region };
            halcon_imgproc::gray_histo(img, reg)
        })) {
            Ok(Ok(h)) => h,
            Ok(Err(e)) => {
                set_error(&e.to_string());
                return ptr::null_mut();
            }
            Err(_) => {
                set_error("Rust panic caught at FFI boundary");
                return ptr::null_mut();
            }
        }
    };

    let n = hist.len();
    unsafe { *count = n as u32; }

    let mut boxed = hist.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    ptr
}

/// 释放由 halcon_gray_histo 返回的直方图数组
#[unsafe(no_mangle)]
pub extern "C" fn halcon_histo_free(histo: *mut u32) {
    if !histo.is_null() {
        unsafe {
            // Reconstruct the boxed slice (256 elements)
            drop(Vec::from_raw_parts(histo, 256, 256));
        }
    }
}

/// 计算区域内灰度值的最值
///
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_min_max_gray(
    image: *const HImage,
    region: *const HRegion,
    min_out: *mut f64,
    max_out: *mut f64,
) -> i32 {
    if image.is_null() || region.is_null() || min_out.is_null() || max_out.is_null() {
        set_error("null pointer");
        return -1;
    }
    ffi_try_val!(-1, {
        let img = unsafe { &*image };
        let reg = unsafe { &*region };
        let (min_val, max_val) = halcon_imgproc::min_max_gray(img, reg)?;
        unsafe {
            *min_out = min_val;
            *max_out = max_val;
        }
        Ok::<i32, halcon_core::HalconError>(0)
    })
}

/// 计算区域内灰度均值
///
/// 失败时返回 NaN。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_mean_gray(image: *const HImage, region: *const HRegion) -> f64 {
    if image.is_null() || region.is_null() {
        set_error("null pointer");
        return f64::NAN;
    }
    ffi_try_val!(f64::NAN, {
        let img = unsafe { &*image };
        let reg = unsafe { &*region };
        halcon_imgproc::mean_gray(img, reg)
    })
}

/// 计算区域内灰度均值和标准差
///
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_intensity(
    image: *const HImage,
    region: *const HRegion,
    mean_out: *mut f64,
    dev_out: *mut f64,
) -> i32 {
    if image.is_null() || region.is_null() || mean_out.is_null() || dev_out.is_null() {
        set_error("null pointer");
        return -1;
    }
    ffi_try_val!(-1, {
        let img = unsafe { &*image };
        let reg = unsafe { &*region };
        let (mean, dev) = halcon_imgproc::intensity(img, reg)?;
        unsafe {
            *mean_out = mean;
            *dev_out = dev;
        }
        Ok::<i32, halcon_core::HalconError>(0)
    })
}
