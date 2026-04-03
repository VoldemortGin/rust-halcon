//! halcon-ffi: C FFI 导出层
//!
//! 所有 Rust 功能通过本 crate 导出为 C ABI 函数，
//! 供 SwiftUI 等前端通过不透明句柄调用。
//!
//! 设计原则：
//! - 不透明句柄模式：外部只持有指针，不知道内部结构
//! - 错误通过返回 null 指针或错误码表示
//! - 线程局部存储保存最近一次错误信息
//! - 所有函数都 catch_unwind，绝不让 panic 穿越 FFI 边界

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic;
use std::ptr;

use halcon_core::{HContour, HContours, HImage, HRegion, PixelFormat, Point2D};

// === 线程局部错误存储 ===

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(msg: &str) {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = CString::new(msg).ok();
    });
}

fn clear_error() {
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = None;
    });
}

/// 获取最近一次错误信息。返回 null 表示无错误。
/// 返回的字符串指针在下次调用任何 halcon_ 函数前有效。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_last_error() -> *const c_char {
    LAST_ERROR.with(|e| {
        e.borrow()
            .as_ref()
            .map(|s| s.as_ptr())
            .unwrap_or(ptr::null())
    })
}

/// 安全包装：catch_unwind + Result 处理
macro_rules! ffi_try {
    ($body:expr) => {{
        clear_error();
        match panic::catch_unwind(panic::AssertUnwindSafe(|| $body)) {
            Ok(Ok(val)) => val,
            Ok(Err(e)) => {
                set_error(&e.to_string());
                return ptr::null_mut();
            }
            Err(_) => {
                set_error("Rust panic caught at FFI boundary");
                return ptr::null_mut();
            }
        }
    }};
}

macro_rules! ffi_try_val {
    ($default:expr, $body:expr) => {{
        clear_error();
        match panic::catch_unwind(panic::AssertUnwindSafe(|| $body)) {
            Ok(Ok(val)) => val,
            Ok(Err(e)) => {
                set_error(&e.to_string());
                return $default;
            }
            Err(_) => {
                set_error("Rust panic caught at FFI boundary");
                return $default;
            }
        }
    }};
}

// === HImage FFI ===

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
    if image.is_null() { return 0; }
    unsafe { (*image).width() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_height(image: *const HImage) -> u32 {
    if image.is_null() { return 0; }
    unsafe { (*image).height() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_stride(image: *const HImage) -> u32 {
    if image.is_null() { return 0; }
    unsafe { (*image).stride() }
}

#[unsafe(no_mangle)]
pub extern "C" fn halcon_image_format(image: *const HImage) -> u32 {
    if image.is_null() { return u32::MAX; }
    pixel_format_to_u32(unsafe { (*image).format() })
}

// === 图像处理 FFI ===

/// 高斯模糊
#[unsafe(no_mangle)]
pub extern "C" fn halcon_gaussian_blur(
    image: *const HImage,
    ksize: i32,
    sigma: f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::gaussian_blur(img, ksize, sigma)
    });
    Box::into_raw(Box::new(result))
}

/// 中值滤波
#[unsafe(no_mangle)]
pub extern "C" fn halcon_median_blur(image: *const HImage, ksize: i32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::median_blur(img, ksize)
    });
    Box::into_raw(Box::new(result))
}

/// 全局阈值二值化
#[unsafe(no_mangle)]
pub extern "C" fn halcon_threshold(image: *const HImage, low: u8, high: u8) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::threshold(img, low, high)
    });
    Box::into_raw(Box::new(result))
}

/// Canny 边缘检测
#[unsafe(no_mangle)]
pub extern "C" fn halcon_canny(
    image: *const HImage,
    threshold1: f64,
    threshold2: f64,
    aperture_size: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::canny(img, threshold1, threshold2, aperture_size)
    });
    Box::into_raw(Box::new(result))
}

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

/// RGB 转灰度
#[unsafe(no_mangle)]
pub extern "C" fn halcon_rgb_to_gray(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_io::rgb_to_gray(img)
    });
    Box::into_raw(Box::new(result))
}

// === 滤波器 FFI（补充） ===

/// 均值滤波
#[unsafe(no_mangle)]
pub extern "C" fn halcon_mean_blur(image: *const HImage, ksize: i32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::mean_blur(img, ksize)
    });
    Box::into_raw(Box::new(result))
}

/// 双边滤波
#[unsafe(no_mangle)]
pub extern "C" fn halcon_bilateral_filter(
    image: *const HImage,
    d: i32,
    sigma_color: f64,
    sigma_space: f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::bilateral_filter(img, d, sigma_color, sigma_space)
    });
    Box::into_raw(Box::new(result))
}

// === 边缘检测 FFI（补充） ===

/// Sobel 边缘检测
#[unsafe(no_mangle)]
pub extern "C" fn halcon_sobel(
    image: *const HImage,
    dx: i32,
    dy: i32,
    ksize: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::sobel(img, dx, dy, ksize)
    });
    Box::into_raw(Box::new(result))
}

/// Laplacian 边缘检测
#[unsafe(no_mangle)]
pub extern "C" fn halcon_laplacian(image: *const HImage, ksize: i32) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::laplacian(img, ksize)
    });
    Box::into_raw(Box::new(result))
}

// === 形态学 FFI（补充） ===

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

// === 阈值 FFI（补充） ===

/// Otsu 自动阈值二值化
///
/// 自动计算最佳阈值，返回二值图像。
/// 如果 `out_threshold` 非空，将计算得到的阈值写入该指针。
#[unsafe(no_mangle)]
pub extern "C" fn halcon_otsu_threshold(
    image: *const HImage,
    out_threshold: *mut f64,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::otsu_threshold(img)
    });
    let (binary_img, thresh_val) = result;
    if !out_threshold.is_null() {
        unsafe {
            *out_threshold = thresh_val;
        }
    }
    Box::into_raw(Box::new(binary_img))
}

/// 自适应阈值二值化
///
/// - `use_gaussian`: 非零使用高斯加权均值，0 使用简单均值
#[unsafe(no_mangle)]
pub extern "C" fn halcon_adaptive_threshold(
    image: *const HImage,
    block_size: i32,
    constant: f64,
    use_gaussian: i32,
) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::adaptive_threshold(img, block_size, constant, use_gaussian != 0)
    });
    Box::into_raw(Box::new(result))
}

// === 轮廓 FFI ===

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

// === 区域 FFI ===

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

// === 颜色转换 FFI（补充） ===

/// 灰度转 RGB
#[unsafe(no_mangle)]
pub extern "C" fn halcon_gray_to_rgb(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_io::gray_to_rgb(img)
    });
    Box::into_raw(Box::new(result))
}

/// 直方图均衡化
#[unsafe(no_mangle)]
pub extern "C" fn halcon_equalize_hist(image: *const HImage) -> *mut HImage {
    let result = ffi_try!({
        let img = unsafe { &*image };
        halcon_imgproc::equalize_hist(img)
    });
    Box::into_raw(Box::new(result))
}

// === 图像裁剪 FFI ===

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

// === 辅助函数 ===

fn u32_to_pixel_format(v: u32) -> halcon_core::HResult<PixelFormat> {
    match v {
        0 => Ok(PixelFormat::Mono8),
        1 => Ok(PixelFormat::Mono16),
        2 => Ok(PixelFormat::Float32),
        3 => Ok(PixelFormat::Rgb24),
        4 => Ok(PixelFormat::Bgr24),
        5 => Ok(PixelFormat::Rgba32),
        6 => Ok(PixelFormat::Bgra32),
        _ => Err(halcon_core::HalconError::UnsupportedFormat(format!(
            "未知格式 ID: {}",
            v
        ))),
    }
}

fn pixel_format_to_u32(f: PixelFormat) -> u32 {
    match f {
        PixelFormat::Mono8 => 0,
        PixelFormat::Mono16 => 1,
        PixelFormat::Float32 => 2,
        PixelFormat::Rgb24 => 3,
        PixelFormat::Bgr24 => 4,
        PixelFormat::Rgba32 => 5,
        PixelFormat::Bgra32 => 6,
    }
}

/// 将 u32 转换为结构元素形状
///
/// 0=Rect, 1=Cross, 2=Ellipse
fn u32_to_kernel_shape(v: u32) -> halcon_core::HResult<halcon_imgproc::KernelShape> {
    match v {
        0 => Ok(halcon_imgproc::KernelShape::Rect),
        1 => Ok(halcon_imgproc::KernelShape::Cross),
        2 => Ok(halcon_imgproc::KernelShape::Ellipse),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知结构元素形状 ID: {}",
            v
        ))),
    }
}

/// 将 u32 转换为轮廓查找模式
///
/// 0=External, 1=List, 2=CComp, 3=Tree
fn u32_to_retrieval_mode(v: u32) -> halcon_core::HResult<halcon_imgproc::RetrievalMode> {
    match v {
        0 => Ok(halcon_imgproc::RetrievalMode::External),
        1 => Ok(halcon_imgproc::RetrievalMode::List),
        2 => Ok(halcon_imgproc::RetrievalMode::CComp),
        3 => Ok(halcon_imgproc::RetrievalMode::Tree),
        _ => Err(halcon_core::HalconError::InvalidParameter(format!(
            "未知轮廓查找模式 ID: {}",
            v
        ))),
    }
}
