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
