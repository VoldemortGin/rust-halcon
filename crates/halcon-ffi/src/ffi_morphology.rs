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
