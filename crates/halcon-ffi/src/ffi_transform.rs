//! FFI bindings for affine/projective transform operations and HomMat2D.

use halcon_core::{HImage, HomMat2D};

use crate::{ffi_try, set_error};

/// 将 u32 转换为 Interpolation 枚举
///
/// 0=NearestNeighbor, 1=Bilinear, 2=Bicubic
fn u32_to_interpolation(v: u32) -> halcon_core::HResult<halcon_imgproc::Interpolation> {
    match v {
        0 => Ok(halcon_imgproc::Interpolation::NearestNeighbor),
        1 => Ok(halcon_imgproc::Interpolation::Bilinear),
        2 => Ok(halcon_imgproc::Interpolation::Bicubic),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知插值方式 ID: {}",
            v
        ))),
    }
}

// === HomMat2D lifecycle ===

/// 创建单位变换矩阵
#[unsafe(no_mangle)]
pub extern "C" fn halcon_hom_mat2d_identity() -> *mut HomMat2D {
    Box::into_raw(Box::new(HomMat2D::identity()))
}

/// 创建平移变换矩阵
#[unsafe(no_mangle)]
pub extern "C" fn halcon_hom_mat2d_translate(tx: f64, ty: f64) -> *mut HomMat2D {
    Box::into_raw(Box::new(HomMat2D::identity().translate(tx, ty)))
}

/// 创建旋转变换矩阵
#[unsafe(no_mangle)]
pub extern "C" fn halcon_hom_mat2d_rotate(angle: f64, cx: f64, cy: f64) -> *mut HomMat2D {
    Box::into_raw(Box::new(HomMat2D::identity().rotate(angle, cx, cy)))
}

/// 创建缩放变换矩阵
#[unsafe(no_mangle)]
pub extern "C" fn halcon_hom_mat2d_scale(
    sx: f64,
    sy: f64,
    cx: f64,
    cy: f64,
) -> *mut HomMat2D {
    Box::into_raw(Box::new(HomMat2D::identity().scale(sx, sy, cx, cy)))
}

/// 矩阵复合：返回 a * b
#[unsafe(no_mangle)]
pub extern "C" fn halcon_hom_mat2d_compose(
    a: *const HomMat2D,
    b: *const HomMat2D,
) -> *mut HomMat2D {
    if a.is_null() || b.is_null() {
        set_error("null pointer");
        return std::ptr::null_mut();
    }
    let a = unsafe { &*a };
    let b = unsafe { &*b };
    Box::into_raw(Box::new(a.compose(b)))
}

/// 释放 HomMat2D
#[unsafe(no_mangle)]
pub extern "C" fn halcon_hom_mat2d_free(mat: *mut HomMat2D) {
    if !mat.is_null() {
        unsafe {
            drop(Box::from_raw(mat));
        }
    }
}

// === Image transforms ===

/// 仿射变换图像（输出尺寸与输入相同）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_affine_trans_image(
    image: *const HImage,
    mat: *const HomMat2D,
    interpolation: u32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let m = unsafe { &*mat };
        let interp = u32_to_interpolation(interpolation)?;
        halcon_imgproc::affine_trans_image(img, m, interp)
    });
    Box::into_raw(Box::new(result))
}

/// 投影变换图像（指定输出尺寸）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_projective_trans_image(
    image: *const HImage,
    mat: *const HomMat2D,
    interpolation: u32,
    width: u32,
    height: u32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let m = unsafe { &*mat };
        let interp = u32_to_interpolation(interpolation)?;
        halcon_imgproc::projective_trans_image(img, m, interp, width, height)
    });
    Box::into_raw(Box::new(result))
}
