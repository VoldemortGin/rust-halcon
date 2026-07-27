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

#[cfg(test)]
mod tests {
    use crate::ffi_image::*;

    use super::*;

    /// Create a 50x50 Mono8 image where the top half has pixel value 200
    /// and the bottom half has pixel value 50.
    fn make_half_bright_image() -> *mut HImage {
        let width: u32 = 50;
        let height: u32 = 50;
        let mut data = vec![0u8; (width * height) as usize];
        for row in 0..height {
            for col in 0..width {
                let idx = (row * width + col) as usize;
                data[idx] = if row < height / 2 { 200 } else { 50 };
            }
        }
        halcon_image_create(data.as_ptr(), width, height, width, 0)
    }

    #[test]
    fn test_threshold() {
        let img = make_half_bright_image();
        assert!(!img.is_null());

        let out = halcon_threshold(img, 100, 255);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_otsu_threshold() {
        let img = make_half_bright_image();
        assert!(!img.is_null());

        let mut thresh: f64 = 0.0;
        let out = halcon_otsu_threshold(img, &mut thresh);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);
        // Otsu should pick a threshold between the two modes (50 and 200)
        assert!(thresh > 40.0 && thresh < 210.0, "threshold was {thresh}");

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_otsu_threshold_null_out_ptr() {
        let img = make_half_bright_image();
        assert!(!img.is_null());

        // Passing null for out_threshold should still succeed
        let out = halcon_otsu_threshold(img, std::ptr::null_mut());
        assert!(!out.is_null());

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_adaptive_threshold() {
        let img = make_half_bright_image();
        assert!(!img.is_null());

        let out = halcon_adaptive_threshold(img, 11, 2.0, 1);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }
}
