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
