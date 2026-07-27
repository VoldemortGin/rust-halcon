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

#[cfg(test)]
mod tests {
    use crate::ffi_image::*;

    use super::*;

    fn make_50x50_mono8() -> *mut HImage {
        halcon_image_zeros(50, 50, 0)
    }

    #[test]
    fn test_canny() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_canny(img, 50.0, 150.0, 3);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_sobel() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_sobel(img, 1, 0, 3);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_laplacian() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_laplacian(img, 3);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }
}
