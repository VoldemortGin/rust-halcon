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

#[cfg(test)]
mod tests {
    use crate::ffi_image::*;

    use super::*;

    fn make_50x50_mono8() -> *mut HImage {
        halcon_image_zeros(50, 50, 0)
    }

    #[test]
    fn test_gaussian_blur() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_gaussian_blur(img, 3, 1.0);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_median_blur() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_median_blur(img, 3);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_mean_blur() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_mean_blur(img, 3);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_bilateral_filter() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_bilateral_filter(img, 5, 50.0, 50.0);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_gaussian_blur_even_ksize_returns_null() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_gaussian_blur(img, 4, 1.0);
        // Even kernel size should fail
        assert!(out.is_null());

        // Verify error was set
        let err = crate::halcon_last_error();
        assert!(!err.is_null());

        halcon_image_free(img);
    }
}
