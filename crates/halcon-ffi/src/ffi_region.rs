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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    /// Helper: create a 100x100 Mono8 image where a rectangle [r1..r2, c1..c2]
    /// is bright (200) and the rest is dark (0).
    unsafe fn make_rect_image(
        width: u32,
        height: u32,
        r1: u32,
        c1: u32,
        r2: u32,
        c2: u32,
        bright: u8,
    ) -> *mut HImage {
        let stride = width;
        let mut pixels = vec![0u8; (stride * height) as usize];
        for r in r1..r2 {
            for c in c1..c2 {
                pixels[(r * stride + c) as usize] = bright;
            }
        }
        let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 0);
        assert!(!img.is_null(), "make_rect_image: image creation failed");
        img
    }

    // ── 1. threshold → area → free ────────────────────────────────────────

    #[test]
    fn test_threshold_to_region_and_area() {
        unsafe {
            // Bright rectangle from row 10..60, col 20..70 => 50*50 = 2500 pixels
            let img = make_rect_image(100, 100, 10, 20, 60, 70, 200);
            let region = halcon_threshold_to_region(img, 100, 255);
            assert!(!region.is_null(), "threshold should return non-null region");

            let area = halcon_region_area(region);
            assert_eq!(area, 2500, "expected 50*50=2500 bright pixels, got {area}");

            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 2. bounding_box ───────────────────────────────────────────────────

    #[test]
    fn test_region_bounding_box() {
        unsafe {
            let img = make_rect_image(100, 100, 10, 20, 60, 70, 200);
            let region = halcon_threshold_to_region(img, 100, 255);
            assert!(!region.is_null());

            let mut row1 = 0u32;
            let mut col1 = 0u32;
            let mut row2 = 0u32;
            let mut col2 = 0u32;
            let ret = halcon_region_bounding_box(
                region, &mut row1, &mut col1, &mut row2, &mut col2,
            );
            assert_eq!(ret, 0, "bounding_box should succeed");
            assert_eq!(row1, 10);
            assert_eq!(col1, 20);
            // bounding_box returns inclusive end or exclusive end — verify
            // The rectangle spans rows 10..59 and cols 20..69 (inclusive)
            assert!(row2 == 59 || row2 == 60, "row2 should be 59 or 60, got {row2}");
            assert!(col2 == 69 || col2 == 70, "col2 should be 69 or 70, got {col2}");

            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 3. centroid ───────────────────────────────────────────────────────

    #[test]
    fn test_region_centroid() {
        unsafe {
            // Rectangle rows 10..60, cols 20..70 => center should be around (34.5, 44.5)
            let img = make_rect_image(100, 100, 10, 20, 60, 70, 200);
            let region = halcon_threshold_to_region(img, 100, 255);
            assert!(!region.is_null());

            let mut row = 0.0f64;
            let mut col = 0.0f64;
            let ret = halcon_region_centroid(region, &mut row, &mut col);
            assert_eq!(ret, 0, "centroid should succeed");
            assert!(
                (row - 34.5).abs() < 1.0,
                "centroid row expected ~34.5, got {row}"
            );
            assert!(
                (col - 44.5).abs() < 1.0,
                "centroid col expected ~44.5, got {col}"
            );

            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 4. connection ─────────────────────────────────────────────────────

    #[test]
    fn test_connection_two_components() {
        unsafe {
            // Two separate bright rectangles on a 100x100 image
            let stride = 100u32;
            let mut pixels = vec![0u8; (stride * 100) as usize];
            // Rect 1: rows 5..15, cols 5..15 => 10*10 = 100 px
            for r in 5..15u32 {
                for c in 5..15u32 {
                    pixels[(r * stride + c) as usize] = 200;
                }
            }
            // Rect 2: rows 60..80, cols 60..80 => 20*20 = 400 px
            for r in 60..80u32 {
                for c in 60..80u32 {
                    pixels[(r * stride + c) as usize] = 200;
                }
            }
            let img = halcon_image_create(pixels.as_ptr(), 100, 100, stride, 0);
            assert!(!img.is_null());

            let region = halcon_threshold_to_region(img, 100, 255);
            assert!(!region.is_null());

            let mut count = 0u32;
            let components = halcon_connection(region, &mut count);
            assert!(!components.is_null(), "connection should return non-null");
            assert_eq!(count, 2, "expected 2 connected components, got {count}");

            // Check areas of each component (order may vary)
            let mut areas: Vec<u64> = Vec::new();
            for i in 0..count {
                let comp = *components.add(i as usize);
                assert!(!comp.is_null());
                areas.push(halcon_region_area(comp));
            }
            areas.sort();
            assert_eq!(areas, vec![100, 400], "expected areas [100, 400], got {areas:?}");

            halcon_regions_free(components, count);
            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 5. select_shape ───────────────────────────────────────────────────

    #[test]
    fn test_select_shape_by_area() {
        unsafe {
            // Same two-component image as above
            let stride = 100u32;
            let mut pixels = vec![0u8; (stride * 100) as usize];
            for r in 5..15u32 {
                for c in 5..15u32 {
                    pixels[(r * stride + c) as usize] = 200;
                }
            }
            for r in 60..80u32 {
                for c in 60..80u32 {
                    pixels[(r * stride + c) as usize] = 200;
                }
            }
            let img = halcon_image_create(pixels.as_ptr(), 100, 100, stride, 0);
            let region = halcon_threshold_to_region(img, 100, 255);
            let mut count = 0u32;
            let components = halcon_connection(region, &mut count);
            assert_eq!(count, 2);

            // Select by area: only components with area >= 200 (should get just the 400-px one)
            let mut out_count = 0u32;
            let selected = halcon_select_shape(
                components as *const *const HRegion,
                count,
                0, // ShapeFeature::Area
                200.0,
                f64::MAX,
                &mut out_count,
            );
            assert_eq!(out_count, 1, "expected 1 selected region, got {out_count}");
            assert!(!selected.is_null());

            let sel_area = halcon_region_area(*selected);
            assert_eq!(sel_area, 400);

            halcon_regions_free(selected, out_count);
            halcon_regions_free(components, count);
            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 6. reduce_domain ──────────────────────────────────────────────────

    #[test]
    fn test_reduce_domain() {
        unsafe {
            let img = make_rect_image(100, 100, 10, 20, 60, 70, 200);
            let region = halcon_threshold_to_region(img, 100, 255);
            assert!(!region.is_null());

            let reduced = halcon_reduce_domain(img, region);
            assert!(!reduced.is_null(), "reduce_domain should return non-null");
            assert_eq!(halcon_image_width(reduced), 100);
            assert_eq!(halcon_image_height(reduced), 100);

            halcon_image_free(reduced);
            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 7. shape features ─────────────────────────────────────────────────

    #[test]
    fn test_shape_features() {
        unsafe {
            // 50x50 solid rectangle
            let img = make_rect_image(100, 100, 10, 20, 60, 70, 200);
            let region = halcon_threshold_to_region(img, 100, 255);
            assert!(!region.is_null());

            let perimeter = halcon_region_perimeter(region);
            assert!(perimeter > 0.0, "perimeter should be > 0, got {perimeter}");
            assert!(!perimeter.is_nan(), "perimeter should not be NaN");

            let compactness = halcon_region_compactness(region);
            assert!(compactness > 0.0, "compactness should be > 0, got {compactness}");
            assert!(!compactness.is_nan(), "compactness should not be NaN");

            let circularity = halcon_region_circularity(region);
            assert!(circularity >= 0.0 && circularity <= 1.0,
                "circularity should be in [0, 1], got {circularity}");

            let rectangularity = halcon_region_rectangularity(region);
            assert!(rectangularity >= 0.0 && rectangularity <= 1.1,
                "rectangularity should be in [0, ~1], got {rectangularity}");

            let orientation = halcon_region_orientation(region);
            assert!(!orientation.is_nan(), "orientation should not be NaN");
            assert!(orientation.abs() <= std::f64::consts::PI,
                "orientation should be in [-PI, PI], got {orientation}");

            let aspect_ratio = halcon_region_aspect_ratio(region);
            assert!(aspect_ratio > 0.0, "aspect_ratio should be > 0, got {aspect_ratio}");
            assert!(!aspect_ratio.is_nan(), "aspect_ratio should not be NaN");

            halcon_region_free(region);
            halcon_image_free(img);
        }
    }

    // ── 8. null pointer safety ────────────────────────────────────────────

    #[test]
    fn test_null_pointer_area() {
        assert_eq!(halcon_region_area(std::ptr::null()), 0);
    }

    #[test]
    fn test_null_pointer_free() {
        halcon_region_free(std::ptr::null_mut()); // should not crash
    }

    #[test]
    fn test_null_pointer_bounding_box() {
        let mut r1 = 0u32;
        let mut c1 = 0u32;
        let mut r2 = 0u32;
        let mut c2 = 0u32;
        let ret = halcon_region_bounding_box(
            std::ptr::null(), &mut r1, &mut c1, &mut r2, &mut c2,
        );
        assert_eq!(ret, -1);
    }

    #[test]
    fn test_null_pointer_centroid() {
        let mut row = 0.0f64;
        let mut col = 0.0f64;
        let ret = halcon_region_centroid(std::ptr::null(), &mut row, &mut col);
        assert_eq!(ret, -1);
    }

    #[test]
    fn test_null_pointer_shape_features() {
        assert_eq!(halcon_region_perimeter(std::ptr::null()), 0.0);
        assert_eq!(halcon_region_compactness(std::ptr::null()), 0.0);
        assert_eq!(halcon_region_circularity(std::ptr::null()), 0.0);
        assert_eq!(halcon_region_rectangularity(std::ptr::null()), 0.0);
        assert_eq!(halcon_region_orientation(std::ptr::null()), 0.0);
        assert_eq!(halcon_region_aspect_ratio(std::ptr::null()), 0.0);
    }
}
