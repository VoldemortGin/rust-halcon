//! FFI bindings for template matching (NCC and Shape-based).

use halcon_core::HImage;
use halcon_imgproc::{NccModel, ShapeModel};

use crate::{ffi_try_val, set_error};

// === NCC Model ===

/// 创建 NCC 模板匹配模型
#[unsafe(no_mangle)]
pub extern "C" fn halcon_create_ncc_model(
    template_img: *const HImage,
    num_levels: u32,
    angle_start: f64,
    angle_extent: f64,
    angle_step: f64,
) -> *mut NccModel {
    if template_img.is_null() {
        set_error("null pointer");
        return std::ptr::null_mut();
    }
    let model = ffi_try_val!(std::ptr::null_mut(), {
        let img = unsafe { &*template_img };
        NccModel::new(img, num_levels, angle_start, angle_extent, angle_step)
    });
    Box::into_raw(Box::new(model))
}

/// 释放 NCC 模型
#[unsafe(no_mangle)]
pub extern "C" fn halcon_ncc_model_free(model: *mut NccModel) {
    if !model.is_null() {
        unsafe {
            drop(Box::from_raw(model));
        }
    }
}

/// 在图像中查找 NCC 模板匹配
///
/// 结果写入预分配的数组中：rows, cols, angles, scores。
/// `max_matches` 为预分配数组的容量。
/// `num_matches` 被写入实际匹配数。
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_find_ncc_model(
    model: *const NccModel,
    image: *const HImage,
    min_score: f64,
    max_matches: u32,
    rows: *mut f64,
    cols: *mut f64,
    angles: *mut f64,
    scores: *mut f64,
    num_matches: *mut u32,
) -> i32 {
    if model.is_null()
        || image.is_null()
        || rows.is_null()
        || cols.is_null()
        || angles.is_null()
        || scores.is_null()
        || num_matches.is_null()
    {
        set_error("null pointer");
        return -1;
    }

    ffi_try_val!(-1, {
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let results = m.find(img, min_score, max_matches as usize)?;

        let n = results.len().min(max_matches as usize);
        unsafe {
            *num_matches = n as u32;
            for i in 0..n {
                *rows.add(i) = results[i].row;
                *cols.add(i) = results[i].col;
                *angles.add(i) = results[i].angle;
                *scores.add(i) = results[i].score;
            }
        }
        Ok::<i32, halcon_core::HalconError>(0)
    })
}

// === Shape Model ===

/// 创建形状匹配模型
#[unsafe(no_mangle)]
pub extern "C" fn halcon_create_shape_model(
    template_img: *const HImage,
    num_levels: u32,
    angle_start: f64,
    angle_extent: f64,
    angle_step: f64,
    scale_min: f64,
    scale_max: f64,
    scale_step: f64,
    min_contrast: f64,
) -> *mut ShapeModel {
    if template_img.is_null() {
        set_error("null pointer");
        return std::ptr::null_mut();
    }
    let model = ffi_try_val!(std::ptr::null_mut(), {
        let img = unsafe { &*template_img };
        ShapeModel::new(
            img,
            num_levels,
            angle_start,
            angle_extent,
            angle_step,
            scale_min,
            scale_max,
            scale_step,
            min_contrast,
        )
    });
    Box::into_raw(Box::new(model))
}

/// 释放形状模型
#[unsafe(no_mangle)]
pub extern "C" fn halcon_shape_model_free(model: *mut ShapeModel) {
    if !model.is_null() {
        unsafe {
            drop(Box::from_raw(model));
        }
    }
}

/// 在图像中查找形状匹配
///
/// 结果写入预分配的数组中：rows, cols, angles, scales, scores。
/// `max_matches` 为预分配数组的容量。
/// `num_matches` 被写入实际匹配数。
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_find_shape_model(
    model: *const ShapeModel,
    image: *const HImage,
    min_score: f64,
    max_matches: u32,
    rows: *mut f64,
    cols: *mut f64,
    angles: *mut f64,
    scales: *mut f64,
    scores: *mut f64,
    num_matches: *mut u32,
) -> i32 {
    if model.is_null()
        || image.is_null()
        || rows.is_null()
        || cols.is_null()
        || angles.is_null()
        || scales.is_null()
        || scores.is_null()
        || num_matches.is_null()
    {
        set_error("null pointer");
        return -1;
    }

    ffi_try_val!(-1, {
        let m = unsafe { &*model };
        let img = unsafe { &*image };
        let results = m.find(img, min_score, max_matches as usize)?;

        let n = results.len().min(max_matches as usize);
        unsafe {
            *num_matches = n as u32;
            for i in 0..n {
                *rows.add(i) = results[i].row;
                *cols.add(i) = results[i].col;
                *angles.add(i) = results[i].angle;
                *scales.add(i) = results[i].scale;
                *scores.add(i) = results[i].score;
            }
        }
        Ok::<i32, halcon_core::HalconError>(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    /// Helper: create a Mono8 image of given size filled with `fill_val`,
    /// then draw a bright rectangle [r1..r2, c1..c2] with value `rect_val`.
    unsafe fn make_gray_with_rect(
        width: u32,
        height: u32,
        fill_val: u8,
        r1: u32,
        c1: u32,
        r2: u32,
        c2: u32,
        rect_val: u8,
    ) -> *mut HImage {
        let stride = width;
        let mut pixels = vec![fill_val; (stride * height) as usize];
        for r in r1..r2 {
            for c in c1..c2 {
                pixels[(r * stride + c) as usize] = rect_val;
            }
        }
        let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 0);
        assert!(!img.is_null());
        img
    }

    // ── 1. NCC model lifecycle + find ─────────────────────────────────────

    #[test]
    fn test_ncc_model_create_find_free() {
        unsafe {
            // Template: 40x40 with dark border, bright 30x30 center
            let tmpl = make_gray_with_rect(40, 40, 30, 5, 5, 35, 35, 220);

            // Scene: 200x200 dark, bright square placed at (row=60, col=80)
            let scene = make_gray_with_rect(200, 200, 30, 60, 80, 90, 110, 220);

            let model = halcon_create_ncc_model(
                tmpl,
                1,   // num_levels
                0.0, // angle_start
                0.0, // angle_extent
                0.0, // angle_step (no rotation search)
            );
            assert!(!model.is_null(), "create_ncc_model should return non-null");

            let mut rows = [0.0f64; 10];
            let mut cols = [0.0f64; 10];
            let mut angles = [0.0f64; 10];
            let mut scores = [0.0f64; 10];
            let mut num_matches = 0u32;

            let ret = halcon_find_ncc_model(
                model,
                scene,
                0.5, // min_score
                10,  // max_matches
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
                angles.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut num_matches,
            );
            assert_eq!(ret, 0, "find_ncc_model should succeed");
            assert!(num_matches >= 1, "should find at least 1 match, got {num_matches}");

            // Best match should be near the placed location
            assert!(
                (rows[0] - 75.0).abs() < 10.0,
                "row mismatch: expected ~75, got {}",
                rows[0]
            );
            assert!(
                (cols[0] - 95.0).abs() < 10.0,
                "col mismatch: expected ~95, got {}",
                cols[0]
            );

            halcon_ncc_model_free(model);
            halcon_image_free(scene);
            halcon_image_free(tmpl);
        }
    }

    // ── 2. Shape model lifecycle + find ───────────────────────────────────

    #[test]
    fn test_shape_model_create_find_free() {
        unsafe {
            // Template: white rectangle on black
            let tmpl = make_gray_with_rect(40, 40, 0, 5, 5, 35, 35, 255);

            // Scene: same rectangle at known position
            let scene = make_gray_with_rect(200, 200, 0, 80, 60, 110, 90, 255);

            let model = halcon_create_shape_model(
                tmpl,
                1,    // num_levels
                0.0,  // angle_start
                0.0,  // angle_extent
                0.0,  // angle_step
                1.0,  // scale_min
                1.0,  // scale_max
                0.0,  // scale_step
                30.0, // min_contrast
            );
            assert!(!model.is_null(), "create_shape_model should return non-null");

            let mut rows = [0.0f64; 10];
            let mut cols = [0.0f64; 10];
            let mut angles = [0.0f64; 10];
            let mut scales = [0.0f64; 10];
            let mut scores = [0.0f64; 10];
            let mut num_matches = 0u32;

            let ret = halcon_find_shape_model(
                model,
                scene,
                0.3, // min_score
                10,
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
                angles.as_mut_ptr(),
                scales.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut num_matches,
            );
            assert_eq!(ret, 0, "find_shape_model should succeed");
            if num_matches > 0 {
                assert!(scores[0] > 0.0, "score should be positive");
            }

            halcon_shape_model_free(model);
            halcon_image_free(scene);
            halcon_image_free(tmpl);
        }
    }

    // ── 3. null pointer safety ────────────────────────────────────────────

    #[test]
    fn test_ncc_model_free_null() {
        halcon_ncc_model_free(std::ptr::null_mut()); // should not crash
    }

    #[test]
    fn test_shape_model_free_null() {
        halcon_shape_model_free(std::ptr::null_mut()); // should not crash
    }

    #[test]
    fn test_create_ncc_model_null_image() {
        let model = halcon_create_ncc_model(std::ptr::null(), 1, 0.0, 0.0, 0.0);
        assert!(model.is_null(), "null image should return null model");
    }

    #[test]
    fn test_find_ncc_model_null_returns_error() {
        let mut rows = [0.0f64; 10];
        let mut cols = [0.0f64; 10];
        let mut angles = [0.0f64; 10];
        let mut scores = [0.0f64; 10];
        let mut num_matches = 0u32;

        let ret = halcon_find_ncc_model(
            std::ptr::null(),
            std::ptr::null(),
            0.5,
            10,
            rows.as_mut_ptr(),
            cols.as_mut_ptr(),
            angles.as_mut_ptr(),
            scores.as_mut_ptr(),
            &mut num_matches,
        );
        assert_eq!(ret, -1);
    }
}
