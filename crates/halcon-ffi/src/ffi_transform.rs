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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    // ── 1. identity ───────────────────────────────────────────────────────

    #[test]
    fn test_hom_mat2d_identity() {
        let mat = halcon_hom_mat2d_identity();
        assert!(!mat.is_null(), "identity should return non-null");
        halcon_hom_mat2d_free(mat);
    }

    // ── 2. translate ──────────────────────────────────────────────────────

    #[test]
    fn test_hom_mat2d_translate() {
        let mat = halcon_hom_mat2d_translate(10.0, 20.0);
        assert!(!mat.is_null(), "translate should return non-null");
        halcon_hom_mat2d_free(mat);
    }

    // ── 3. rotate ─────────────────────────────────────────────────────────

    #[test]
    fn test_hom_mat2d_rotate() {
        let mat = halcon_hom_mat2d_rotate(std::f64::consts::FRAC_PI_2, 0.0, 0.0);
        assert!(!mat.is_null(), "rotate should return non-null");
        halcon_hom_mat2d_free(mat);
    }

    // ── 4. scale ──────────────────────────────────────────────────────────

    #[test]
    fn test_hom_mat2d_scale() {
        let mat = halcon_hom_mat2d_scale(2.0, 2.0, 0.0, 0.0);
        assert!(!mat.is_null(), "scale should return non-null");
        halcon_hom_mat2d_free(mat);
    }

    // ── 5. compose ────────────────────────────────────────────────────────

    #[test]
    fn test_hom_mat2d_compose() {
        let a = halcon_hom_mat2d_translate(10.0, 20.0);
        let b = halcon_hom_mat2d_scale(2.0, 2.0, 0.0, 0.0);
        assert!(!a.is_null());
        assert!(!b.is_null());

        let c = halcon_hom_mat2d_compose(a, b);
        assert!(!c.is_null(), "compose should return non-null");

        halcon_hom_mat2d_free(c);
        halcon_hom_mat2d_free(b);
        halcon_hom_mat2d_free(a);
    }

    // ── 6. affine_trans_image ─────────────────────────────────────────────

    #[test]
    fn test_affine_trans_image() {
        let img = halcon_image_zeros(100, 100, 0); // Mono8
        assert!(!img.is_null());

        let mat = halcon_hom_mat2d_identity();
        assert!(!mat.is_null());

        // interpolation 0 = NearestNeighbor
        let result = halcon_affine_trans_image(img, mat, 0);
        assert!(!result.is_null(), "affine_trans should return non-null");
        assert_eq!(halcon_image_width(result), 100);
        assert_eq!(halcon_image_height(result), 100);

        halcon_image_free(result);
        halcon_hom_mat2d_free(mat);
        halcon_image_free(img);
    }

    // ── 7. null pointer: free ─────────────────────────────────────────────

    #[test]
    fn test_free_null_is_noop() {
        halcon_hom_mat2d_free(std::ptr::null_mut()); // should not crash
    }

    // ── 8. null pointer: compose ──────────────────────────────────────────

    #[test]
    fn test_compose_null_returns_null() {
        let mat = halcon_hom_mat2d_identity();
        let result = halcon_hom_mat2d_compose(std::ptr::null(), mat);
        assert!(result.is_null(), "compose with null should return null");
        halcon_hom_mat2d_free(mat);
    }
}
