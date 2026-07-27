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

#[cfg(test)]
mod tests {
    use crate::ffi_image::*;
    use crate::ffi_region::*;

    use super::*;

    /// Create a 10x10 Mono8 image where every pixel is 128.
    fn make_uniform_128_image() -> *mut HImage {
        let width: u32 = 10;
        let height: u32 = 10;
        let data = vec![128u8; (width * height) as usize];
        halcon_image_create(data.as_ptr(), width, height, width, 0)
    }

    /// Create a full-image region by thresholding 0..=255 (selects all pixels).
    fn make_full_region(img: *const HImage) -> *mut HRegion {
        halcon_threshold_to_region(img, 0, 255)
    }

    #[test]
    fn test_gray_histo_uniform() {
        let img = make_uniform_128_image();
        assert!(!img.is_null());

        let region = make_full_region(img);
        assert!(!region.is_null());

        let mut count: u32 = 0;
        let histo = halcon_gray_histo(img, region, &mut count);
        assert!(!histo.is_null());
        assert_eq!(count, 256);

        // All 100 pixels (10x10) should be in bin 128
        let bins = unsafe { std::slice::from_raw_parts(histo, 256) };
        assert_eq!(bins[128], 100);
        // All other bins should be zero
        for (i, &v) in bins.iter().enumerate() {
            if i != 128 {
                assert_eq!(v, 0, "bin {i} should be 0 but was {v}");
            }
        }

        halcon_histo_free(histo);
        halcon_region_free(region);
        halcon_image_free(img);
    }

    #[test]
    fn test_gray_histo_full_image_no_region() {
        let img = make_uniform_128_image();
        assert!(!img.is_null());

        let mut count: u32 = 0;
        // Pass null region to compute full-image histogram
        let histo = halcon_gray_histo(img, ptr::null(), &mut count);
        assert!(!histo.is_null());
        assert_eq!(count, 256);

        let bins = unsafe { std::slice::from_raw_parts(histo, 256) };
        assert_eq!(bins[128], 100);

        halcon_histo_free(histo);
        halcon_image_free(img);
    }

    #[test]
    fn test_min_max_gray_uniform() {
        let img = make_uniform_128_image();
        assert!(!img.is_null());

        let region = make_full_region(img);
        assert!(!region.is_null());

        let mut min_val: f64 = 0.0;
        let mut max_val: f64 = 0.0;
        let ret = halcon_min_max_gray(img, region, &mut min_val, &mut max_val);
        assert_eq!(ret, 0);
        assert!((min_val - 128.0).abs() < 1e-6, "min was {min_val}");
        assert!((max_val - 128.0).abs() < 1e-6, "max was {max_val}");

        halcon_region_free(region);
        halcon_image_free(img);
    }

    #[test]
    fn test_mean_gray_uniform() {
        let img = make_uniform_128_image();
        assert!(!img.is_null());

        let region = make_full_region(img);
        assert!(!region.is_null());

        let mean = halcon_mean_gray(img, region);
        assert!((mean - 128.0).abs() < 1e-6, "mean was {mean}");

        halcon_region_free(region);
        halcon_image_free(img);
    }

    #[test]
    fn test_intensity_uniform() {
        let img = make_uniform_128_image();
        assert!(!img.is_null());

        let region = make_full_region(img);
        assert!(!region.is_null());

        let mut mean: f64 = 0.0;
        let mut dev: f64 = 0.0;
        let ret = halcon_intensity(img, region, &mut mean, &mut dev);
        assert_eq!(ret, 0);
        assert!((mean - 128.0).abs() < 1e-6, "mean was {mean}");
        assert!(dev.abs() < 1e-6, "dev was {dev}");

        halcon_region_free(region);
        halcon_image_free(img);
    }
}
