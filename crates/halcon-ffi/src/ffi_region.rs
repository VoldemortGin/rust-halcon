//! FFI bindings for region operations (existing + new).

use std::ptr;

use halcon_core::{connection, select_shape, HImage, HRegion, ShapeFeature};

use crate::{ffi_try, set_error};

// === Existing region FFI ===

/// 通过阈值直接生成区域（不经过中间二值图像）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_threshold_to_region(
    image: *const HImage,
    low: u8,
    high: u8,
) -> *mut HRegion {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::threshold_to_region(img, low, high)
    });
    Box::into_raw(Box::new(result))
}

/// 释放区域
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_free(region: *mut HRegion) {
    if !region.is_null() {
        unsafe {
            drop(Box::from_raw(region));
        }
    }
}

/// 获取区域面积（像素数）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_area(region: *const HRegion) -> u64 {
    if region.is_null() {
        return 0;
    }
    unsafe { (*region).area() }
}

/// 获取区域外接矩形
///
/// 成功返回 0，失败（空区域或空指针）返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_bounding_box(
    region: *const HRegion,
    row1: *mut u32,
    col1: *mut u32,
    row2: *mut u32,
    col2: *mut u32,
) -> i32 {
    if region.is_null() || row1.is_null() || col1.is_null() || row2.is_null() || col2.is_null() {
        set_error("null pointer");
        return -1;
    }
    let r = unsafe { &*region };
    match r.bounding_box() {
        Some((r1, c1, r2, c2)) => {
            unsafe {
                *row1 = r1;
                *col1 = c1;
                *row2 = r2;
                *col2 = c2;
            }
            0
        }
        None => {
            set_error("空区域，无外接矩形");
            -1
        }
    }
}

/// 获取区域质心
///
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_centroid(
    region: *const HRegion,
    row: *mut f64,
    col: *mut f64,
) -> i32 {
    if region.is_null() || row.is_null() || col.is_null() {
        set_error("null pointer");
        return -1;
    }
    let r = unsafe { &*region };
    match r.centroid() {
        Some((cr, cc)) => {
            unsafe {
                *row = cr;
                *col = cc;
            }
            0
        }
        None => {
            set_error("空区域，无质心");
            -1
        }
    }
}

// === NEW: Connected components ===

/// 连通域分析
///
/// 返回一个指向 HRegion* 数组的指针，`count` 被写入元素个数。
/// 调用方必须用 `halcon_regions_free` 释放返回的数组。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_connection(
    region: *const HRegion,
    count: *mut u32,
) -> *mut *mut HRegion {
    if region.is_null() || count.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }
    let r = unsafe { &*region };
    let components = connection(r);
    let n = components.len();
    unsafe { *count = n as u32; }

    if n == 0 {
        return ptr::null_mut();
    }

    // Allocate array of pointers
    let mut ptrs: Vec<*mut HRegion> = components
        .into_iter()
        .map(|r| Box::into_raw(Box::new(r)))
        .collect();
    let ptr = ptrs.as_mut_ptr();
    std::mem::forget(ptrs);
    ptr
}

/// 释放由 halcon_connection / halcon_select_shape 返回的区域数组
#[unsafe(no_mangle)]
pub extern "C" fn halcon_regions_free(regions: *mut *mut HRegion, count: u32) {
    if regions.is_null() {
        return;
    }
    let n = count as usize;
    unsafe {
        let slice = std::slice::from_raw_parts_mut(regions, n);
        for ptr in slice.iter() {
            if !ptr.is_null() {
                drop(Box::from_raw(*ptr));
            }
        }
        // Free the array itself (was allocated via Vec)
        drop(Vec::from_raw_parts(regions, n, n));
    }
}

// === NEW: Shape features ===

/// 区域周长
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_perimeter(region: *const HRegion) -> f64 {
    if region.is_null() {
        return 0.0;
    }
    unsafe { (*region).perimeter() }
}

/// 区域紧凑度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_compactness(region: *const HRegion) -> f64 {
    if region.is_null() {
        return 0.0;
    }
    unsafe { (*region).compactness() }
}

/// 区域圆度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_circularity(region: *const HRegion) -> f64 {
    if region.is_null() {
        return 0.0;
    }
    unsafe { (*region).circularity() }
}

/// 区域矩形度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_rectangularity(region: *const HRegion) -> f64 {
    if region.is_null() {
        return 0.0;
    }
    unsafe { (*region).rectangularity() }
}

/// 区域主轴方向角（弧度）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_orientation(region: *const HRegion) -> f64 {
    if region.is_null() {
        return 0.0;
    }
    unsafe { (*region).orientation() }
}

/// 区域纵横比
#[unsafe(no_mangle)]
pub extern "C" fn halcon_region_aspect_ratio(region: *const HRegion) -> f64 {
    if region.is_null() {
        return 0.0;
    }
    unsafe { (*region).aspect_ratio() }
}

// === NEW: Select shape ===

fn u32_to_shape_feature(v: u32) -> halcon_core::HResult<ShapeFeature> {
    match v {
        0 => Ok(ShapeFeature::Area),
        1 => Ok(ShapeFeature::Compactness),
        2 => Ok(ShapeFeature::Circularity),
        3 => Ok(ShapeFeature::Rectangularity),
        4 => Ok(ShapeFeature::Orientation),
        5 => Ok(ShapeFeature::AspectRatio),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知形状特征 ID: {}",
            v
        ))),
    }
}

/// 按形状特征筛选区域
///
/// `regions` 是 HRegion* 指针数组，`count` 为输入元素数。
/// 返回新的 HRegion* 数组，`out_count` 被写入结果数。
/// 用 `halcon_regions_free` 释放结果。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_select_shape(
    regions: *const *const HRegion,
    count: u32,
    feature: u32,
    min: f64,
    max: f64,
    out_count: *mut u32,
) -> *mut *mut HRegion {
    if regions.is_null() || out_count.is_null() {
        set_error("null pointer");
        return ptr::null_mut();
    }

    let feat = match u32_to_shape_feature(feature) {
        Ok(f) => f,
        Err(e) => {
            set_error(&e.to_string());
            return ptr::null_mut();
        }
    };

    let n = count as usize;
    let slice = unsafe { std::slice::from_raw_parts(regions, n) };
    let region_refs: Vec<HRegion> = slice
        .iter()
        .map(|&p| unsafe { (*p).clone() })
        .collect();

    let selected = select_shape(&region_refs, feat, min, max);
    let out_n = selected.len();
    unsafe { *out_count = out_n as u32; }

    if out_n == 0 {
        return ptr::null_mut();
    }

    let mut ptrs: Vec<*mut HRegion> = selected
        .into_iter()
        .map(|r| Box::into_raw(Box::new(r)))
        .collect();
    let ptr = ptrs.as_mut_ptr();
    std::mem::forget(ptrs);
    ptr
}

// === NEW: Reduce domain ===

/// 将图像限制在区域内（区域外像素设为 0）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_reduce_domain(
    image: *const HImage,
    region: *const HRegion,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let reg = unsafe { &*region };
        halcon_imgproc::reduce_domain(img, reg)
    });
    Box::into_raw(Box::new(result))
}
