//! FFI bindings for threshold operations.

use halcon_core::HImage;

use crate::ffi_try;

/// 全局阈值二值化
#[unsafe(no_mangle)]
pub extern "C" fn halcon_threshold(image: *const HImage, low: u8, high: u8) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::threshold(img, low, high)
    });
    Box::into_raw(Box::new(result))
}

/// Otsu 自动阈值二值化
///
/// 自动计算最佳阈值，返回二值图像。
/// 如果 `out_threshold` 非空，将计算得到的阈值写入该指针。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_otsu_threshold(
    image: *const HImage,
    out_threshold: *mut f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::otsu_threshold(img)
    });
    let (binary_img, thresh_val) = result;
    if !out_threshold.is_null() {
        unsafe {
            *out_threshold = thresh_val;
        }
    }
    Box::into_raw(Box::new(binary_img))
}

/// 自适应阈值二值化
///
/// - `use_gaussian`: 非零使用高斯加权均值，0 使用简单均值
#[unsafe(no_mangle)]
pub extern "C" fn halcon_adaptive_threshold(
    image: *const HImage,
    block_size: i32,
    constant: f64,
    use_gaussian: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::adaptive_threshold(img, block_size, constant, use_gaussian != 0)
    });
    Box::into_raw(Box::new(result))
}
