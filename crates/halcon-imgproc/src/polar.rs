//! Polar coordinate transform (Cartesian ↔ Polar)
//!
//! Pure Rust with bilinear interpolation.

use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use crate::measure::sample_bilinear;

/// Transform an image from Cartesian to polar coordinates.
///
/// Maps the annular region defined by `(center_row, center_col)` with
/// radii `[radius_start, radius_end]` and angles `[angle_start, angle_end]`
/// into a rectangular image of size `width x height`.
///
/// In the output image:
/// - Horizontal axis (columns) corresponds to the angle.
/// - Vertical axis (rows) corresponds to the radius.
pub fn polar_trans_image(
    image: &HImage,
    center_row: f64,
    center_col: f64,
    angle_start: f64,
    angle_end: f64,
    radius_start: f64,
    radius_end: f64,
    width: u32,
    height: u32,
) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "polar_trans_image requires Mono8 image".into(),
        ));
    }
    if width == 0 || height == 0 {
        return Err(HalconError::InvalidDimension { width, height });
    }

    let stride = width;
    let mut out_data = vec![0u8; (stride * height) as usize];

    for out_r in 0..height {
        for out_c in 0..width {
            // Map output pixel to polar coordinates
            let radius = radius_start
                + (out_r as f64) / (height as f64 - 1.0).max(1.0) * (radius_end - radius_start);
            let angle = angle_start
                + (out_c as f64) / (width as f64 - 1.0).max(1.0) * (angle_end - angle_start);

            // Convert polar to Cartesian
            let src_row = center_row + radius * angle.sin();
            let src_col = center_col + radius * angle.cos();

            // Bilinear interpolation
            let val = sample_bilinear(image, src_row, src_col);
            out_data[(out_r * stride + out_c) as usize] = val.round().clamp(0.0, 255.0) as u8;
        }
    }

    HImage::new(&out_data, width, height, stride, PixelFormat::Mono8)
}

/// Inverse polar transform: from polar back to Cartesian coordinates.
///
/// Maps a polar image (output of `polar_trans_image`) back to Cartesian space.
/// `width` and `height` are the dimensions of the output (Cartesian) image.
pub fn polar_trans_image_inv(
    image: &HImage,
    center_row: f64,
    center_col: f64,
    angle_start: f64,
    angle_end: f64,
    radius_start: f64,
    radius_end: f64,
    width: u32,
    height: u32,
) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "polar_trans_image_inv requires Mono8 image".into(),
        ));
    }
    if width == 0 || height == 0 {
        return Err(HalconError::InvalidDimension { width, height });
    }

    let polar_w = image.width() as f64;
    let polar_h = image.height() as f64;
    let stride = width;
    let mut out_data = vec![0u8; (stride * height) as usize];

    let angle_range = angle_end - angle_start;
    let radius_range = radius_end - radius_start;

    for out_r in 0..height {
        for out_c in 0..width {
            let dy = out_r as f64 - center_row;
            let dx = out_c as f64 - center_col;
            let radius = (dx * dx + dy * dy).sqrt();
            let angle = dy.atan2(dx); // atan2(sin, cos) = atan2(dy, dx)

            // Check if within the annular range
            if radius < radius_start || radius > radius_end {
                continue;
            }

            // Normalize angle to [angle_start, angle_end]
            let mut a = angle;
            // Handle angle wrapping
            while a < angle_start {
                a += 2.0 * std::f64::consts::PI;
            }
            while a > angle_end {
                a -= 2.0 * std::f64::consts::PI;
            }
            if a < angle_start || a > angle_end {
                continue;
            }

            // Map to polar image coordinates
            let polar_col = (a - angle_start) / angle_range * (polar_w - 1.0);
            let polar_row = (radius - radius_start) / radius_range * (polar_h - 1.0);

            let val = sample_bilinear(image, polar_row, polar_col);
            out_data[(out_r * stride + out_c) as usize] = val.round().clamp(0.0, 255.0) as u8;
        }
    }

    HImage::new(&out_data, width, height, stride, PixelFormat::Mono8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_polar_transform_dimensions() {
        // Create a 100x100 test image
        let mut data = vec![0u8; 100 * 100];
        for r in 0..100 {
            for c in 0..100 {
                data[r * 100 + c] = ((r + c) % 256) as u8;
            }
        }
        let img = HImage::new(&data, 100, 100, 100, PixelFormat::Mono8).unwrap();

        let polar = polar_trans_image(&img, 50.0, 50.0, 0.0, 2.0 * PI, 5.0, 40.0, 180, 36)
            .unwrap();
        assert_eq!(polar.width(), 180);
        assert_eq!(polar.height(), 36);
    }

    #[test]
    fn test_polar_roundtrip() {
        // Create a ring pattern image
        let sz = 128u32;
        let center = 64.0;
        let mut data = vec![0u8; (sz * sz) as usize];
        for r in 0..sz {
            for c in 0..sz {
                let dx = c as f64 - center;
                let dy = r as f64 - center;
                let radius = (dx * dx + dy * dy).sqrt();
                if radius >= 20.0 && radius <= 50.0 {
                    data[(r * sz + c) as usize] = 200;
                }
            }
        }
        let img = HImage::new(&data, sz, sz, sz, PixelFormat::Mono8).unwrap();

        let polar = polar_trans_image(
            &img, center, center, 0.0, 2.0 * PI, 20.0, 50.0, 256, 64,
        )
        .unwrap();

        let back = polar_trans_image_inv(
            &polar, center, center, 0.0, 2.0 * PI, 20.0, 50.0, sz, sz,
        )
        .unwrap();

        assert_eq!(back.width(), sz);
        assert_eq!(back.height(), sz);

        // Check that the ring area is roughly preserved
        let orig_ring: usize = data.iter().filter(|&&v| v > 100).count();
        let back_ring: usize = back.data().iter().filter(|&&v| v > 100).count();
        // Allow some tolerance due to interpolation
        let ratio = back_ring as f64 / orig_ring as f64;
        assert!(
            ratio > 0.5 && ratio < 1.5,
            "roundtrip ring preservation: {} vs {}, ratio={}",
            orig_ring,
            back_ring,
            ratio
        );
    }
}
