//! Optical flow computation using Farneback's algorithm

use crate::convert::himage_to_mat;
use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use opencv::core::{Mat, MatTraitConst, MatTraitConstManual, Vec2f, CV_8UC3};
use opencv::video;

/// Dense optical flow field
#[derive(Debug, Clone)]
pub struct FlowField {
    /// Horizontal displacement per pixel
    pub dx: Vec<f32>,
    /// Vertical displacement per pixel
    pub dy: Vec<f32>,
    /// Width of the flow field
    pub width: u32,
    /// Height of the flow field
    pub height: u32,
}

/// Compute dense optical flow using Farneback's algorithm.
///
/// Both `prev` and `next` must be Mono8 images of the same dimensions.
///
/// * `pyr_scale` — Parameter for building pyramids (typically 0.5).
/// * `levels` — Number of pyramid levels.
/// * `winsize` — Averaging window size.
/// * `iterations` — Number of iterations at each pyramid level.
/// * `poly_n` — Size of pixel neighborhood (typically 5 or 7).
/// * `poly_sigma` — Standard deviation of the Gaussian (typically 1.1 or 1.5).
pub fn optical_flow_farneback(
    prev: &HImage,
    next: &HImage,
    pyr_scale: f64,
    levels: i32,
    winsize: i32,
    iterations: i32,
    poly_n: i32,
    poly_sigma: f64,
) -> HResult<FlowField> {
    if prev.format() != PixelFormat::Mono8 || next.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "optical_flow_farneback requires Mono8 images".into(),
        ));
    }
    if prev.width() != next.width() || prev.height() != next.height() {
        return Err(HalconError::InvalidParameter(format!(
            "image sizes differ: {}x{} vs {}x{}",
            prev.width(),
            prev.height(),
            next.width(),
            next.height()
        )));
    }

    let prev_mat = himage_to_mat(prev)?;
    let next_mat = himage_to_mat(next)?;
    let mut flow = Mat::default();

    video::calc_optical_flow_farneback(
        &prev_mat,
        &next_mat,
        &mut flow,
        pyr_scale,
        levels,
        winsize,
        iterations,
        poly_n,
        poly_sigma,
        0, // flags
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let w = prev.width();
    let h = prev.height();
    let total = (w * h) as usize;
    let mut dx = Vec::with_capacity(total);
    let mut dy = Vec::with_capacity(total);

    for r in 0..h as i32 {
        for c in 0..w as i32 {
            let v: &Vec2f = flow
                .at_2d(r, c)
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;
            dx.push(v[0]);
            dy.push(v[1]);
        }
    }

    Ok(FlowField {
        dx,
        dy,
        width: w,
        height: h,
    })
}

/// Convert a flow field to an HSV visualization image.
///
/// - Hue encodes flow direction (angle)
/// - Value encodes flow magnitude
/// - Saturation is set to maximum (255)
///
/// Returns a Bgr24 image (OpenCV's default color ordering).
pub fn flow_to_image(flow: &FlowField) -> HResult<HImage> {
    let w = flow.width;
    let h = flow.height;
    let total = (w * h) as usize;

    if flow.dx.len() != total || flow.dy.len() != total {
        return Err(HalconError::InvalidParameter(
            "flow field dimensions mismatch".into(),
        ));
    }

    // Compute max magnitude for normalization
    let mut max_mag = 0.0f32;
    let mut magnitudes = Vec::with_capacity(total);
    let mut angles = Vec::with_capacity(total);

    for i in 0..total {
        let mag = (flow.dx[i] * flow.dx[i] + flow.dy[i] * flow.dy[i]).sqrt();
        let ang = flow.dy[i].atan2(flow.dx[i]); // radians [-pi, pi]
        magnitudes.push(mag);
        angles.push(ang);
        if mag > max_mag {
            max_mag = mag;
        }
    }

    // Build HSV image, then convert to BGR
    let mut hsv_data = vec![0u8; total * 3];
    let norm = if max_mag > 1e-6 { 255.0 / max_mag } else { 0.0 };

    for i in 0..total {
        // Hue: 0..180 in OpenCV HSV (angle mapped from [-pi, pi] to [0, 180])
        let hue = ((angles[i] + std::f32::consts::PI) / (2.0 * std::f32::consts::PI) * 180.0) as u8;
        let saturation = 255u8;
        let value = (magnitudes[i] * norm) as u8;
        hsv_data[i * 3] = hue;
        hsv_data[i * 3 + 1] = saturation;
        hsv_data[i * 3 + 2] = value;
    }

    // Convert HSV to BGR using OpenCV
    let hsv_mat = unsafe {
        Mat::new_rows_cols_with_data_unsafe(
            h as i32,
            w as i32,
            CV_8UC3,
            hsv_data.as_mut_ptr() as *mut std::ffi::c_void,
            (w * 3) as usize,
        )
        .map_err(|e| HalconError::OpenCv(e.to_string()))?
    };

    let mut bgr = Mat::default();
    opencv::imgproc::cvt_color(&hsv_mat, &mut bgr, opencv::imgproc::COLOR_HSV2BGR, 0, opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Build HImage from BGR mat
    let bgr_data = bgr
        .data_bytes()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let stride = w * 3;
    HImage::new(bgr_data, w, h, stride, PixelFormat::Bgr24)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identical_images_zero_flow() {
        let data = vec![128u8; 64 * 64];
        let img = HImage::new(&data, 64, 64, 64, PixelFormat::Mono8).unwrap();

        let flow = optical_flow_farneback(&img, &img, 0.5, 3, 15, 3, 5, 1.2).unwrap();
        assert_eq!(flow.width, 64);
        assert_eq!(flow.height, 64);

        // All displacements should be zero (or very close)
        let max_dx = flow.dx.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_dy = flow.dy.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_dx < 0.01, "max_dx = {}", max_dx);
        assert!(max_dy < 0.01, "max_dy = {}", max_dy);
    }

    #[test]
    fn test_flow_to_image_dimensions() {
        let flow = FlowField {
            dx: vec![0.0; 32 * 32],
            dy: vec![0.0; 32 * 32],
            width: 32,
            height: 32,
        };
        let img = flow_to_image(&flow).unwrap();
        assert_eq!(img.width(), 32);
        assert_eq!(img.height(), 32);
        assert_eq!(img.format(), PixelFormat::Bgr24);
    }
}
