//! FFI bindings for image lifecycle, accessors, and crop operations.

use std::ffi::{c_char, CStr};
use std::ptr;

use halcon_core::HImage;

use crate::{ffi_try, ffi_try_val, pixel_format_to_u32, set_error, u32_to_pixel_format};

/// 从文件路径读取图像
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_read(path: *const c_char) -> *mut HImage {
    let img = ffi_try!({
        let path = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))?;
        halcon_io::read_image(path)
    });
    Box::into_raw(Box::new(img))
}

/// 将图像写入文件
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_write(image: *const HImage, path: *const c_char) -> i32 {
    if image.is_null() || path.is_null() {
        set_error("null pointer");
        return -1;
    }
    ffi_try_val!(-1, {
        let image = unsafe { &*image };
        let path = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|e| halcon_core::HalconError::Other(e.to_string()))?;
        halcon_io::write_image(image, path)?;
        Ok::<i32, halcon_core::HalconError>(0)
    })
}

/// 从原始像素数据创建图像（拷贝数据）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_create(
    data: *const u8,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
) -> *mut HImage {
    let img = ffi_try!({
        if data.is_null() {
            return Err(halcon_core::HalconError::InvalidParameter(
                "data pointer is null".into(),
            ));
        }
        let pf = u32_to_pixel_format(format)?;
        let len = stride as usize * height as usize;
        let slice = unsafe { std::slice::from_raw_parts(data, len) };
        HImage::new(slice, width, height, stride, pf)
    });
    Box::into_raw(Box::new(img))
}

/// 创建空白图像
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_zeros(width: u32, height: u32, format: u32) -> *mut HImage {
    let img = ffi_try!({
        let pf = u32_to_pixel_format(format)?;
        HImage::zeros(width, height, pf)
    });
    Box::into_raw(Box::new(img))
}

/// 释放图像
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_free(image: *mut HImage) {
    if !image.is_null() {
        unsafe {
            drop(Box::from_raw(image));
        }
    }
}

/// 获取图像数据指针（零拷贝读取）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_data_ptr(image: *const HImage) -> *const u8 {
    if image.is_null() {
        return ptr::null();
    }
    unsafe { (*image).as_ptr() }
}

/// 获取图像数据长度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_data_len(image: *const HImage) -> usize {
    if image.is_null() {
        return 0;
    }
    unsafe { (*image).data_len() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_width(image: *const HImage) -> u32 {
    if image.is_null() {
        return 0;
    }
    unsafe { (*image).width() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_height(image: *const HImage) -> u32 {
    if image.is_null() {
        return 0;
    }
    unsafe { (*image).height() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_stride(image: *const HImage) -> u32 {
    if image.is_null() {
        return 0;
    }
    unsafe { (*image).stride() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_format(image: *const HImage) -> u32 {
    if image.is_null() {
        return u32::MAX;
    }
    pixel_format_to_u32(unsafe { (*image).format() })
}

/// 裁剪图像
#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_crop(
    image: *const HImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        img.crop(x, y, w, h)
    });
    Box::into_raw(Box::new(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::halcon_last_error;

    /// Read back pixel data from an image pointer as a byte vec.
    fn read_pixels(img: *const HImage, len: usize) -> Vec<u8> {
        let ptr = halcon_image_data_ptr(img);
        assert!(!ptr.is_null());
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    // ── 1. zeros → getters → free ──────────────────────────────────────

    #[test]
    fn test_zeros_mono8_lifecycle() {
        let img = halcon_image_zeros(100, 100, 0); // Mono8
        assert!(!img.is_null(), "halcon_image_zeros returned null");
        assert_eq!(halcon_image_width(img), 100);
        assert_eq!(halcon_image_height(img), 100);
        assert!(halcon_image_stride(img) >= 100); // stride >= width * bpp
        assert_eq!(halcon_image_format(img), 0); // Mono8
        halcon_image_free(img);
    }

    #[test]
    fn test_zeros_mono16() {
        let img = halcon_image_zeros(50, 30, 1); // Mono16
        assert!(!img.is_null());
        assert_eq!(halcon_image_width(img), 50);
        assert_eq!(halcon_image_height(img), 30);
        assert!(halcon_image_stride(img) >= 100); // 50 * 2
        assert_eq!(halcon_image_format(img), 1);
        halcon_image_free(img);
    }

    #[test]
    fn test_zeros_rgb24() {
        let img = halcon_image_zeros(20, 10, 3); // Rgb24
        assert!(!img.is_null());
        assert_eq!(halcon_image_width(img), 20);
        assert_eq!(halcon_image_height(img), 10);
        assert!(halcon_image_stride(img) >= 60); // 20 * 3
        assert_eq!(halcon_image_format(img), 3);
        halcon_image_free(img);
    }

    #[test]
    fn test_zeros_rgba32() {
        let img = halcon_image_zeros(8, 8, 5); // Rgba32
        assert!(!img.is_null());
        assert_eq!(halcon_image_width(img), 8);
        assert_eq!(halcon_image_height(img), 8);
        assert!(halcon_image_stride(img) >= 32); // 8 * 4
        assert_eq!(halcon_image_format(img), 5);
        halcon_image_free(img);
    }

    // ── 2. create with known data → data_ptr / data_len → read back ────

    #[test]
    fn test_create_and_readback() {
        let width: u32 = 4;
        let height: u32 = 3;
        let bpp: u32 = 1; // Mono8
        let stride = width * bpp;
        let pixels: Vec<u8> = (0..stride * height).map(|i| (i % 256) as u8).collect();

        let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 0);
        assert!(!img.is_null(), "halcon_image_create returned null");

        let len = halcon_image_data_len(img);
        assert_eq!(len, (stride * height) as usize);

        let readback = read_pixels(img, len);
        assert_eq!(readback, pixels);

        halcon_image_free(img);
    }

    #[test]
    fn test_create_rgb24_readback() {
        let width: u32 = 3;
        let height: u32 = 2;
        let stride = width * 3; // Rgb24: 3 bytes per pixel
        let pixels: Vec<u8> = (0..(stride * height)).map(|i| ((i * 7) % 256) as u8).collect();

        let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 3);
        assert!(!img.is_null());
        assert_eq!(halcon_image_format(img), 3);

        let len = halcon_image_data_len(img);
        assert_eq!(len, pixels.len());

        let readback = read_pixels(img, len);
        assert_eq!(readback, pixels);

        halcon_image_free(img);
    }

    // ── 3. crop → verify cropped dimensions ────────────────────────────

    #[test]
    fn test_crop_dimensions() {
        let img = halcon_image_zeros(100, 80, 0); // Mono8
        assert!(!img.is_null());

        let cropped = halcon_image_crop(img, 10, 20, 30, 40);
        assert!(!cropped.is_null(), "halcon_image_crop returned null");
        assert_eq!(halcon_image_width(cropped), 30);
        assert_eq!(halcon_image_height(cropped), 40);
        assert_eq!(halcon_image_format(cropped), 0);

        halcon_image_free(cropped);
        halcon_image_free(img);
    }

    // ── 4. invalid format → null + last_error ──────────────────────────

    #[test]
    fn test_zeros_invalid_format_returns_null() {
        let img = halcon_image_zeros(10, 10, 99); // invalid format
        assert!(img.is_null(), "expected null for invalid format");

        let err = halcon_last_error();
        assert!(!err.is_null(), "expected non-null error after failure");
    }

    // ── 5. free on null is a no-op (must not crash) ────────────────────

    #[test]
    fn test_free_null_is_noop() {
        halcon_image_free(std::ptr::null_mut()); // should not crash
    }

    // ── 6. getters on null pointers return defaults ────────────────────

    #[test]
    fn test_getters_on_null() {
        assert_eq!(halcon_image_width(std::ptr::null()), 0);
        assert_eq!(halcon_image_height(std::ptr::null()), 0);
        assert_eq!(halcon_image_stride(std::ptr::null()), 0);
        assert_eq!(halcon_image_format(std::ptr::null()), u32::MAX);
        assert_eq!(halcon_image_data_len(std::ptr::null()), 0);
        assert!(halcon_image_data_ptr(std::ptr::null()).is_null());
    }
}
