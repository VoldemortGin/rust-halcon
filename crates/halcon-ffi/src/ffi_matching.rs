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
