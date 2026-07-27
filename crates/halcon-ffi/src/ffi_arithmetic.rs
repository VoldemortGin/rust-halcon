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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    const W: u32 = 10;
    const H: u32 = 10;
    const STRIDE: u32 = 10; // Mono8, no padding

    /// Create a 10x10 Mono8 image filled with a constant value.
    fn make_mono8(val: u8) -> *mut HImage {
        let pixels = vec![val; (STRIDE * H) as usize];
        let img = halcon_image_create(pixels.as_ptr(), W, H, STRIDE, 0);
        assert!(!img.is_null(), "failed to create mono8 image with val={val}");
        img
    }

    /// Read back the first pixel from an image pointer.
    fn first_pixel(img: *const HImage) -> u8 {
        let ptr = halcon_image_data_ptr(img);
        assert!(!ptr.is_null());
        unsafe { *ptr }
    }

    /// Read back all pixel bytes from an image.
    fn all_pixels(img: *const HImage) -> Vec<u8> {
        let ptr = halcon_image_data_ptr(img);
        let len = halcon_image_data_len(img);
        assert!(!ptr.is_null());
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    #[test]
    fn test_add_image() {
        let a = make_mono8(100);
        let b = make_mono8(50);
        let result = halcon_add_image(a, b);
        assert!(!result.is_null());
        // 100 + 50 = 150
        assert_eq!(first_pixel(result), 150);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_add_image_saturates() {
        let a = make_mono8(200);
        let b = make_mono8(200);
        let result = halcon_add_image(a, b);
        assert!(!result.is_null());
        // 200 + 200 = 400 → saturated to 255
        assert_eq!(first_pixel(result), 255);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_sub_image() {
        let a = make_mono8(100);
        let b = make_mono8(30);
        let result = halcon_sub_image(a, b);
        assert!(!result.is_null());
        // 100 - 30 = 70
        assert_eq!(first_pixel(result), 70);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_sub_image_saturates() {
        let a = make_mono8(10);
        let b = make_mono8(50);
        let result = halcon_sub_image(a, b);
        assert!(!result.is_null());
        // 10 - 50 → saturated to 0
        assert_eq!(first_pixel(result), 0);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_mult_image() {
        let a = make_mono8(10);
        let b = make_mono8(5);
        // scale = 1.0 → 10 * 5 * 1.0 = 50
        let result = halcon_mult_image(a, b, 1.0);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 50);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_mult_image_with_scale() {
        let a = make_mono8(10);
        let b = make_mono8(20);
        // scale = 0.5 → 10 * 20 * 0.5 = 100
        let result = halcon_mult_image(a, b, 0.5);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 100);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_abs_diff_image() {
        let a = make_mono8(30);
        let b = make_mono8(80);
        let result = halcon_abs_diff_image(a, b);
        assert!(!result.is_null());
        // |30 - 80| = 50
        assert_eq!(first_pixel(result), 50);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_max_image() {
        let a = make_mono8(40);
        let b = make_mono8(90);
        let result = halcon_max_image(a, b);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 90);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_min_image() {
        let a = make_mono8(40);
        let b = make_mono8(90);
        let result = halcon_min_image(a, b);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 40);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_scale_image() {
        let a = make_mono8(50);
        // factor=2.0, offset=10.0 → 50*2+10 = 110
        let result = halcon_scale_image(a, 2.0, 10.0);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 110);
        halcon_image_free(result);
        halcon_image_free(a);
    }

    #[test]
    fn test_invert_image() {
        let a = make_mono8(100);
        let result = halcon_invert_image(a);
        assert!(!result.is_null());
        // 255 - 100 = 155
        assert_eq!(first_pixel(result), 155);
        halcon_image_free(result);
        halcon_image_free(a);
    }

    #[test]
    fn test_and_image() {
        let a = make_mono8(0b1111_0000);
        let b = make_mono8(0b1010_1010);
        let result = halcon_and_image(a, b);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 0b1010_0000);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_or_image() {
        let a = make_mono8(0b1111_0000);
        let b = make_mono8(0b1010_1010);
        let result = halcon_or_image(a, b);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 0b1111_1010);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_xor_image() {
        let a = make_mono8(0b1111_0000);
        let b = make_mono8(0b1010_1010);
        let result = halcon_xor_image(a, b);
        assert!(!result.is_null());
        assert_eq!(first_pixel(result), 0b0101_1010);
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }

    #[test]
    fn test_all_pixels_consistent() {
        // Verify that ALL pixels in the result are correct, not just the first.
        let a = make_mono8(100);
        let b = make_mono8(50);
        let result = halcon_add_image(a, b);
        assert!(!result.is_null());
        let pixels = all_pixels(result);
        assert!(pixels.iter().all(|&p| p == 150), "not all pixels are 150");
        halcon_image_free(result);
        halcon_image_free(a);
        halcon_image_free(b);
    }
}
