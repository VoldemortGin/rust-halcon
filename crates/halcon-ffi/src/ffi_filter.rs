//! FFI bindings for filter operations (blur, bilateral).

use halcon_core::HImage;

use crate::ffi_try;

/// 高斯模糊
#[unsafe(no_mangle)]
pub extern "C" fn halcon_gaussian_blur(
    image: *const HImage,
    ksize: i32,
    sigma: f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::gaussian_blur(img, ksize, sigma)
    });
    Box::into_raw(Box::new(result))
}

/// 中值滤波
#[unsafe(no_mangle)]
pub extern "C" fn halcon_median_blur(image: *const HImage, ksize: i32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::median_blur(img, ksize)
    });
    Box::into_raw(Box::new(result))
}

/// 均值滤波
#[unsafe(no_mangle)]
pub extern "C" fn halcon_mean_blur(image: *const HImage, ksize: i32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::mean_blur(img, ksize)
    });
    Box::into_raw(Box::new(result))
}

/// 双边滤波
#[unsafe(no_mangle)]
pub extern "C" fn halcon_bilateral_filter(
    image: *const HImage,
    d: i32,
    sigma_color: f64,
    sigma_space: f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::bilateral_filter(img, d, sigma_color, sigma_space)
    });
    Box::into_raw(Box::new(result))
}
