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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    #[test]
    fn test_rgb_to_gray() {
        let rgb = halcon_image_zeros(10, 10, 3); // Rgb24 = 3
        assert!(!rgb.is_null());
        assert_eq!(halcon_image_format(rgb), 3);

        let gray = halcon_rgb_to_gray(rgb);
        assert!(!gray.is_null(), "halcon_rgb_to_gray returned null");
        assert_eq!(halcon_image_format(gray), 0); // Mono8
        assert_eq!(halcon_image_width(gray), 10);
        assert_eq!(halcon_image_height(gray), 10);

        halcon_image_free(gray);
        halcon_image_free(rgb);
    }

    #[test]
    fn test_gray_to_rgb() {
        let gray = halcon_image_zeros(10, 10, 0); // Mono8 = 0
        assert!(!gray.is_null());
        assert_eq!(halcon_image_format(gray), 0);

        let rgb = halcon_gray_to_rgb(gray);
        assert!(!rgb.is_null(), "halcon_gray_to_rgb returned null");
        assert_eq!(halcon_image_format(rgb), 3); // Rgb24
        assert_eq!(halcon_image_width(rgb), 10);
        assert_eq!(halcon_image_height(rgb), 10);

        halcon_image_free(rgb);
        halcon_image_free(gray);
    }

    #[test]
    fn test_equalize_hist() {
        let img = halcon_image_zeros(10, 10, 0); // Mono8
        assert!(!img.is_null());

        let result = halcon_equalize_hist(img);
        assert!(!result.is_null(), "halcon_equalize_hist returned null");
        assert_eq!(halcon_image_format(result), 0); // Still Mono8
        assert_eq!(halcon_image_width(result), 10);
        assert_eq!(halcon_image_height(result), 10);

        halcon_image_free(result);
        halcon_image_free(img);
    }
}
