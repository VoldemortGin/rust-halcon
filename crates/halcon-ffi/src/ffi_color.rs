//! FFI bindings for color conversion and histogram equalization.

use halcon_core::HImage;

use crate::ffi_try;

/// RGB 转灰度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_rgb_to_gray(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_io::rgb_to_gray(img)
    });
    Box::into_raw(Box::new(result))
}

/// 灰度转 RGB
#[unsafe(no_mangle)]
pub extern "C" fn halcon_gray_to_rgb(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_io::gray_to_rgb(img)
    });
    Box::into_raw(Box::new(result))
}

/// 直方图均衡化
#[unsafe(no_mangle)]
pub extern "C" fn halcon_equalize_hist(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::equalize_hist(img)
    });
    Box::into_raw(Box::new(result))
}
