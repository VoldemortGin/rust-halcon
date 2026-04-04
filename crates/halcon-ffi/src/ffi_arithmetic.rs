//! FFI bindings for image arithmetic operations.

use halcon_core::HImage;

use crate::ffi_try;

/// 逐像素饱和加法
#[unsafe(no_mangle)]
pub extern "C" fn halcon_add_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::add_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素饱和减法
#[unsafe(no_mangle)]
pub extern "C" fn halcon_sub_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::sub_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素乘法
#[unsafe(no_mangle)]
pub extern "C" fn halcon_mult_image(
    a: *const HImage,
    b: *const HImage,
    scale: f64,
) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::mult_image(a, b, scale)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素绝对差
#[unsafe(no_mangle)]
pub extern "C" fn halcon_abs_diff_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::abs_diff_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素取最大值
#[unsafe(no_mangle)]
pub extern "C" fn halcon_max_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::max_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素取最小值
#[unsafe(no_mangle)]
pub extern "C" fn halcon_min_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::min_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 线性缩放
#[unsafe(no_mangle)]
pub extern "C" fn halcon_scale_image(
    image: *const HImage,
    factor: f64,
    offset: f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::scale_image(img, factor, offset)
    });
    Box::into_raw(Box::new(result))
}

/// 像素反转
#[unsafe(no_mangle)]
pub extern "C" fn halcon_invert_image(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::invert_image(img)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素按位与 (仅 Mono8)
#[unsafe(no_mangle)]
pub extern "C" fn halcon_and_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::and_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素按位或 (仅 Mono8)
#[unsafe(no_mangle)]
pub extern "C" fn halcon_or_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::or_image(a, b)
    });
    Box::into_raw(Box::new(result))
}

/// 逐像素按位异或 (仅 Mono8)
#[unsafe(no_mangle)]
pub extern "C" fn halcon_xor_image(a: *const HImage, b: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let a = unsafe { &*a };
        let b = unsafe { &*b };
        halcon_imgproc::xor_image(a, b)
    });
    Box::into_raw(Box::new(result))
}
