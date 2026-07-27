//! FFI bindings for morphological operations.

use halcon_core::HImage;

use crate::{ffi_try, u32_to_kernel_shape};

/// 膨胀
#[unsafe(no_mangle)]
pub extern "C" fn halcon_dilate(
    image: *const HImage,
    ksize: i32,
    iterations: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::dilate(img, ksize, halcon_imgproc::KernelShape::Rect, iterations)
    });
    Box::into_raw(Box::new(result))
}

/// 腐蚀
#[unsafe(no_mangle)]
pub extern "C" fn halcon_erode(
    image: *const HImage,
    ksize: i32,
    iterations: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::erode(img, ksize, halcon_imgproc::KernelShape::Rect, iterations)
    });
    Box::into_raw(Box::new(result))
}

/// 开运算（先腐蚀后膨胀，去除小亮点）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_opening(image: *const HImage, ksize: i32, shape: u32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let ks = u32_to_kernel_shape(shape)?;
        halcon_imgproc::opening(img, ksize, ks)
    });
    Box::into_raw(Box::new(result))
}

/// 闭运算（先膨胀后腐蚀，填充小暗洞）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_closing(image: *const HImage, ksize: i32, shape: u32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let ks = u32_to_kernel_shape(shape)?;
        halcon_imgproc::closing(img, ksize, ks)
    });
    Box::into_raw(Box::new(result))
}

/// 顶帽变换（提取比邻域亮的区域）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_top_hat(image: *const HImage, ksize: i32, shape: u32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let ks = u32_to_kernel_shape(shape)?;
        halcon_imgproc::top_hat(img, ksize, ks)
    });
    Box::into_raw(Box::new(result))
}

/// 黑帽变换（提取比邻域暗的区域）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_black_hat(image: *const HImage, ksize: i32, shape: u32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let ks = u32_to_kernel_shape(shape)?;
        halcon_imgproc::black_hat(img, ksize, ks)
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
    fn test_dilate() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_dilate(img, 3, 1);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_erode() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        let out = halcon_erode(img, 3, 1);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);

        halcon_image_free(out);
        halcon_image_free(img);
    }

    #[test]
    fn test_opening_shapes() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        // shape=0 Rect
        let out = halcon_opening(img, 3, 0);
        assert!(!out.is_null());
        assert_eq!(halcon_image_width(out), 50);
        assert_eq!(halcon_image_height(out), 50);
        halcon_image_free(out);

        // shape=1 Cross
        let out = halcon_opening(img, 3, 1);
        assert!(!out.is_null());
        halcon_image_free(out);

        // shape=2 Ellipse
        let out = halcon_opening(img, 3, 2);
        assert!(!out.is_null());
        halcon_image_free(out);

        halcon_image_free(img);
    }

    #[test]
    fn test_closing_shapes() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        for shape in 0..=2u32 {
            let out = halcon_closing(img, 3, shape);
            assert!(!out.is_null(), "closing failed for shape={shape}");
            assert_eq!(halcon_image_width(out), 50);
            assert_eq!(halcon_image_height(out), 50);
            halcon_image_free(out);
        }

        halcon_image_free(img);
    }

    #[test]
    fn test_top_hat_shapes() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        for shape in 0..=2u32 {
            let out = halcon_top_hat(img, 3, shape);
            assert!(!out.is_null(), "top_hat failed for shape={shape}");
            assert_eq!(halcon_image_width(out), 50);
            assert_eq!(halcon_image_height(out), 50);
            halcon_image_free(out);
        }

        halcon_image_free(img);
    }

    #[test]
    fn test_black_hat_shapes() {
        let img = make_50x50_mono8();
        assert!(!img.is_null());

        for shape in 0..=2u32 {
            let out = halcon_black_hat(img, 3, shape);
            assert!(!out.is_null(), "black_hat failed for shape={shape}");
            assert_eq!(halcon_image_width(out), 50);
            assert_eq!(halcon_image_height(out), 50);
            halcon_image_free(out);
        }

        halcon_image_free(img);
    }
}
