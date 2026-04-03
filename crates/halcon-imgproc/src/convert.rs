//! HImage 与 OpenCV Mat 的互转
//!
//! 这些函数只在算法 crate 内部使用，不暴露给外部。

use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use opencv::core::{Mat, MatTraitConst, MatTraitConstManual, CV_16UC1, CV_32FC1, CV_8UC1, CV_8UC3, CV_8UC4};

/// 从 HImage 创建 OpenCV Mat（拷贝数据）
///
/// 注意：Mat 的生命周期独立于 HImage，修改 Mat 不影响原图。
pub(crate) fn himage_to_mat(image: &HImage) -> HResult<Mat> {
    let cv_type = pixel_format_to_cv_type(image.format())?;
    let h = image.height() as i32;
    let w = image.width() as i32;

    let mat = unsafe {
        Mat::new_rows_cols_with_data_unsafe(
            h,
            w,
            cv_type,
            image.as_ptr() as *mut std::ffi::c_void,
            image.stride() as usize,
        )
        .map_err(|e| HalconError::OpenCv(e.to_string()))?
    };

    // 拷贝一份独立的 Mat（因为上面的 Mat 借用了 HImage 的数据）
    let mut owned = Mat::default();
    mat.copy_to(&mut owned)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    Ok(owned)
}

/// 从 OpenCV Mat 创建 HImage（拷贝数据）
pub(crate) fn mat_to_himage(mat: &Mat) -> HResult<HImage> {
    let format = cv_type_to_pixel_format(mat.typ())?;
    let w = mat.cols() as u32;
    let h = mat.rows() as u32;
    let stride = mat.step1(0).map_err(|e| HalconError::OpenCv(e.to_string()))? as u32;

    let data_len = stride as usize * h as usize;
    let data_ptr = mat
        .data_bytes()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    if data_ptr.len() < data_len {
        return Err(HalconError::Other("Mat 数据长度不足".into()));
    }

    HImage::new(&data_ptr[..data_len], w, h, stride, format)
}

fn pixel_format_to_cv_type(format: PixelFormat) -> HResult<i32> {
    match format {
        PixelFormat::Mono8 => Ok(CV_8UC1),
        PixelFormat::Mono16 => Ok(CV_16UC1),
        PixelFormat::Float32 => Ok(CV_32FC1),
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => Ok(CV_8UC3),
        PixelFormat::Rgba32 | PixelFormat::Bgra32 => Ok(CV_8UC4),
    }
}

fn cv_type_to_pixel_format(cv_type: i32) -> HResult<PixelFormat> {
    match cv_type {
        CV_8UC1 => Ok(PixelFormat::Mono8),
        CV_16UC1 => Ok(PixelFormat::Mono16),
        CV_32FC1 => Ok(PixelFormat::Float32),
        CV_8UC3 => Ok(PixelFormat::Bgr24), // OpenCV 默认 BGR
        CV_8UC4 => Ok(PixelFormat::Bgra32),
        _ => Err(HalconError::UnsupportedFormat(format!(
            "OpenCV type: {}",
            cv_type
        ))),
    }
}
