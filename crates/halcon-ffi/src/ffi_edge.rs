//! FFI bindings for edge detection operations.

use halcon_core::HImage;

use crate::ffi_try;

/// Canny 边缘检测
#[unsafe(no_mangle)]
pub extern "C" fn halcon_canny(
    image: *const HImage,
    threshold1: f64,
    threshold2: f64,
    aperture_size: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::canny(img, threshold1, threshold2, aperture_size)
    });
    Box::into_raw(Box::new(result))
}

/// Sobel 边缘检测
#[unsafe(no_mangle)]
pub extern "C" fn halcon_sobel(
    image: *const HImage,
    dx: i32,
    dy: i32,
    ksize: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::sobel(img, dx, dy, ksize)
    });
    Box::into_raw(Box::new(result))
}

/// Laplacian 边缘检测
#[unsafe(no_mangle)]
pub extern "C" fn halcon_laplacian(image: *const HImage, ksize: i32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::laplacian(img, ksize)
    });
    Box::into_raw(Box::new(result))
}
