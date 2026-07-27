//! FFI bindings for contour operations.

use std::ptr;

use halcon_core::{HContour, HContours, HImage};

use crate::{ffi_try, set_error, u32_to_retrieval_mode};

/// 从二值图像中查找轮廓
///
/// mode: 0=External, 1=List, 2=CComp, 3=Tree
#[unsafe(no_mangle)]
pub extern "C" fn halcon_find_contours(image: *const HImage, mode: u32) -> *mut HContours {
    let result = ffi_try!({
        let img = unsafe { &*image };
        let rm = u32_to_retrieval_mode(mode)?;
        halcon_imgproc::find_contours(img, rm)
    });
    Box::into_raw(Box::new(result))
}

/// 释放轮廓集合
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contours_free(contours: *mut HContours) {
    if !contours.is_null() {
        unsafe {
            drop(Box::from_raw(contours));
        }
    }
}

/// 获取轮廓数量
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contours_count(contours: *const HContours) -> u32 {
    if contours.is_null() {
        return 0;
    }
    unsafe { (*contours).len() as u32 }
}

/// 获取指定索引的轮廓（借用指针，不需要释放）
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contours_get(contours: *const HContours, index: u32) -> *const HContour {
    if contours.is_null() {
        return ptr::null();
    }
    let cs = unsafe { &*contours };
    let i = index as usize;
    if i >= cs.len() {
        set_error("轮廓索引越界");
        return ptr::null();
    }
    &cs.contours()[i] as *const HContour
}

/// 获取轮廓的点数
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contour_points_count(contour: *const HContour) -> u32 {
    if contour.is_null() {
        return 0;
    }
    unsafe { (*contour).len() as u32 }
}

/// 计算轮廓面积
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contour_area(contour: *const HContour) -> f64 {
    if contour.is_null() {
        return 0.0;
    }
    unsafe { (*contour).area() }
}

/// 计算轮廓周长
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contour_perimeter(contour: *const HContour) -> f64 {
    if contour.is_null() {
        return 0.0;
    }
    unsafe { (*contour).perimeter() }
}

/// 计算轮廓圆度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contour_circularity(contour: *const HContour) -> f64 {
    if contour.is_null() {
        return 0.0;
    }
    unsafe { (*contour).circularity() }
}

/// 获取轮廓外接矩形
///
/// 成功返回 0，失败（空轮廓或空指针）返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contour_bounding_box(
    contour: *const HContour,
    x: *mut f64,
    y: *mut f64,
    w: *mut f64,
    h: *mut f64,
) -> i32 {
    if contour.is_null() || x.is_null() || y.is_null() || w.is_null() || h.is_null() {
        set_error("null pointer");
        return -1;
    }
    let c = unsafe { &*contour };
    match c.bounding_box() {
        Some((bx, by, bw, bh)) => {
            unsafe {
                *x = bx;
                *y = by;
                *w = bw;
                *h = bh;
            }
            0
        }
        None => {
            set_error("空轮廓，无外接矩形");
            -1
        }
    }
}

/// 获取轮廓质心
///
/// 成功返回 0，失败返回 -1。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_contour_centroid(
    contour: *const HContour,
    cx: *mut f64,
    cy: *mut f64,
) -> i32 {
    if contour.is_null() || cx.is_null() || cy.is_null() {
        set_error("null pointer");
        return -1;
    }
    let c = unsafe { &*contour };
    match c.centroid() {
        Some(pt) => {
            unsafe {
                *cx = pt.x;
                *cy = pt.y;
            }
            0
        }
        None => {
            set_error("空轮廓，无质心");
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi_image::*;

    /// Helper: create a 100x100 Mono8 image with a white rectangle on black bg.
    unsafe fn make_contour_test_image() -> *mut HImage {
        let width = 100u32;
        let height = 100u32;
        let stride = width;
        let mut pixels = vec![0u8; (stride * height) as usize];
        // White rectangle: rows 20..80, cols 20..80
        for r in 20..80u32 {
            for c in 20..80u32 {
                pixels[(r * stride + c) as usize] = 255;
            }
        }
        let img = halcon_image_create(pixels.as_ptr(), width, height, stride, 0);
        assert!(!img.is_null());
        img
    }

    // ── 1. find_contours + count ──────────────────────────────────────────

    #[test]
    fn test_find_contours_and_count() {
        unsafe {
            let img = make_contour_test_image();
            let contours = halcon_find_contours(img, 1); // mode=List
            assert!(!contours.is_null(), "find_contours should return non-null");

            let count = halcon_contours_count(contours);
            assert!(count > 0, "should find at least one contour, got {count}");

            halcon_contours_free(contours);
            halcon_image_free(img);
        }
    }

    // ── 2. get contour + properties ───────────────────────────────────────

    #[test]
    fn test_contour_properties() {
        unsafe {
            let img = make_contour_test_image();
            let contours = halcon_find_contours(img, 1);
            assert!(!contours.is_null());

            let count = halcon_contours_count(contours);
            assert!(count > 0);

            let contour = halcon_contours_get(contours, 0);
            assert!(!contour.is_null(), "first contour should be non-null");

            let pts = halcon_contour_points_count(contour);
            assert!(pts > 0, "contour should have points, got {pts}");

            let area = halcon_contour_area(contour);
            assert!(area > 0.0, "contour area should be > 0, got {area}");

            let perimeter = halcon_contour_perimeter(contour);
            assert!(perimeter > 0.0, "contour perimeter should be > 0, got {perimeter}");

            // Do NOT free contour — it's borrowed from contours
            halcon_contours_free(contours);
            halcon_image_free(img);
        }
    }

    // ── 3. bounding_box + centroid ────────────────────────────────────────

    #[test]
    fn test_contour_bounding_box_and_centroid() {
        unsafe {
            let img = make_contour_test_image();
            let contours = halcon_find_contours(img, 1);
            assert!(!contours.is_null());

            let count = halcon_contours_count(contours);
            assert!(count > 0);

            let contour = halcon_contours_get(contours, 0);
            assert!(!contour.is_null());

            // Bounding box
            let mut x = 0.0f64;
            let mut y = 0.0f64;
            let mut w = 0.0f64;
            let mut h = 0.0f64;
            let ret = halcon_contour_bounding_box(contour, &mut x, &mut y, &mut w, &mut h);
            assert_eq!(ret, 0, "bounding_box should succeed");
            assert!(w > 0.0, "width should be > 0, got {w}");
            assert!(h > 0.0, "height should be > 0, got {h}");

            // Centroid
            let mut cx = 0.0f64;
            let mut cy = 0.0f64;
            let ret = halcon_contour_centroid(contour, &mut cx, &mut cy);
            assert_eq!(ret, 0, "centroid should succeed");
            // The rectangle is at [20..80, 20..80], centroid should be near (50, 50)
            // but contour centroid is for boundary points — still should be in range
            assert!(cx > 10.0 && cx < 90.0, "centroid x out of range: {cx}");
            assert!(cy > 10.0 && cy < 90.0, "centroid y out of range: {cy}");

            halcon_contours_free(contours);
            halcon_image_free(img);
        }
    }

    // ── 4. circularity ────────────────────────────────────────────────────

    #[test]
    fn test_contour_circularity() {
        unsafe {
            let img = make_contour_test_image();
            let contours = halcon_find_contours(img, 1);
            assert!(!contours.is_null());
            let count = halcon_contours_count(contours);
            assert!(count > 0);

            let contour = halcon_contours_get(contours, 0);
            assert!(!contour.is_null());

            let circ = halcon_contour_circularity(contour);
            assert!(!circ.is_nan(), "circularity should not be NaN");
            // For a square, circularity < 1.0 (circle would be ~1.0)
            assert!(circ >= 0.0, "circularity should be >= 0, got {circ}");

            halcon_contours_free(contours);
            halcon_image_free(img);
        }
    }

    // ── 5. null pointer safety ────────────────────────────────────────────

    #[test]
    fn test_null_pointer_safety() {
        assert_eq!(halcon_contours_count(std::ptr::null()), 0);
        assert!(halcon_contours_get(std::ptr::null(), 0).is_null());
        assert_eq!(halcon_contour_points_count(std::ptr::null()), 0);
        assert_eq!(halcon_contour_area(std::ptr::null()), 0.0);
        assert_eq!(halcon_contour_perimeter(std::ptr::null()), 0.0);
        assert_eq!(halcon_contour_circularity(std::ptr::null()), 0.0);

        let mut x = 0.0f64;
        let mut y = 0.0f64;
        let mut w = 0.0f64;
        let mut h = 0.0f64;
        assert_eq!(
            halcon_contour_bounding_box(std::ptr::null(), &mut x, &mut y, &mut w, &mut h),
            -1
        );

        let mut cx = 0.0f64;
        let mut cy = 0.0f64;
        assert_eq!(halcon_contour_centroid(std::ptr::null(), &mut cx, &mut cy), -1);

        // free on null should not crash
        halcon_contours_free(std::ptr::null_mut());
    }

    // ── 6. out-of-bounds index ────────────────────────────────────────────

    #[test]
    fn test_contours_get_out_of_bounds() {
        unsafe {
            let img = make_contour_test_image();
            let contours = halcon_find_contours(img, 1);
            assert!(!contours.is_null());

            let count = halcon_contours_count(contours);
            // Requesting an index beyond count should return null
            let bad = halcon_contours_get(contours, count + 100);
            assert!(bad.is_null(), "out-of-bounds index should return null");

            halcon_contours_free(contours);
            halcon_image_free(img);
        }
    }
}
