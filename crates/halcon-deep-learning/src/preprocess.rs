use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use ndarray::Array4;

use crate::PreprocessParams;

/// Convert HImage to a preprocessed ndarray tensor ready for model input.
/// Output shape: [1, C, H, W] (NCHW format)
pub fn preprocess_image(image: &HImage, params: &PreprocessParams) -> HResult<Array4<f32>> {
    let (src_w, src_h) = (image.width(), image.height());
    let channels = 3u32;

    // Step 1: Convert to RGB f32 pixels (HWC layout, values 0-255)
    let rgb_pixels = convert_to_rgb_f32(image)?;

    // Step 2: Resize to target dimensions
    let resized = resize_bilinear(
        &rgb_pixels,
        src_w,
        src_h,
        channels,
        params.input_width,
        params.input_height,
    );

    let dst_w = params.input_width;
    let dst_h = params.input_height;

    // Step 3 & 4: Apply scale, mean subtraction, and std division; convert HWC -> CHW
    let num_pixels = (dst_h * dst_w) as usize;
    let mut chw_data = vec![0.0f32; (channels as usize) * num_pixels];

    for y in 0..dst_h as usize {
        for x in 0..dst_w as usize {
            let hwc_idx = (y * dst_w as usize + x) * channels as usize;
            for c in 0..channels as usize {
                let val = resized[hwc_idx + c];
                let normalized = (val * params.scale - params.mean[c]) / params.std[c];
                let chw_idx = c * num_pixels + y * dst_w as usize + x;
                chw_data[chw_idx] = normalized;
            }
        }
    }

    // Step 5: Create [1, C, H, W] tensor
    Array4::from_shape_vec(
        (1, channels as usize, dst_h as usize, dst_w as usize),
        chw_data,
    )
    .map_err(|e| HalconError::Other(format!("Failed to create tensor: {e}")))
}

/// Convert HImage pixels to RGB f32 (HWC layout, values 0-255)
pub fn convert_to_rgb_f32(image: &HImage) -> HResult<Vec<f32>> {
    let w = image.width() as usize;
    let h = image.height() as usize;
    let stride = image.stride() as usize;
    let data = image.data();
    let mut rgb = Vec::with_capacity(w * h * 3);

    match image.format() {
        PixelFormat::Mono8 => {
            for y in 0..h {
                let row_start = y * stride;
                for x in 0..w {
                    let v = data[row_start + x] as f32;
                    rgb.push(v);
                    rgb.push(v);
                    rgb.push(v);
                }
            }
        }
        PixelFormat::Rgb24 => {
            for y in 0..h {
                let row_start = y * stride;
                for x in 0..w {
                    let base = row_start + x * 3;
                    rgb.push(data[base] as f32);
                    rgb.push(data[base + 1] as f32);
                    rgb.push(data[base + 2] as f32);
                }
            }
        }
        PixelFormat::Bgr24 => {
            for y in 0..h {
                let row_start = y * stride;
                for x in 0..w {
                    let base = row_start + x * 3;
                    rgb.push(data[base + 2] as f32); // R
                    rgb.push(data[base + 1] as f32); // G
                    rgb.push(data[base] as f32); // B
                }
            }
        }
        PixelFormat::Rgba32 => {
            for y in 0..h {
                let row_start = y * stride;
                for x in 0..w {
                    let base = row_start + x * 4;
                    rgb.push(data[base] as f32);
                    rgb.push(data[base + 1] as f32);
                    rgb.push(data[base + 2] as f32);
                }
            }
        }
        PixelFormat::Bgra32 => {
            for y in 0..h {
                let row_start = y * stride;
                for x in 0..w {
                    let base = row_start + x * 4;
                    rgb.push(data[base + 2] as f32); // R
                    rgb.push(data[base + 1] as f32); // G
                    rgb.push(data[base] as f32); // B
                }
            }
        }
        other => {
            return Err(HalconError::UnsupportedFormat(format!(
                "Cannot convert {:?} to RGB for deep learning preprocessing",
                other
            )));
        }
    }

    Ok(rgb)
}

/// Resize image using bilinear interpolation (pure Rust).
/// Input/output in HWC layout with f32 pixel values.
pub fn resize_bilinear(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    channels: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    let c = channels as usize;
    let mut dst = vec![0.0f32; dst_w as usize * dst_h as usize * c];

    let x_ratio = if dst_w > 1 {
        (src_w as f64 - 1.0) / (dst_w as f64 - 1.0)
    } else {
        0.0
    };
    let y_ratio = if dst_h > 1 {
        (src_h as f64 - 1.0) / (dst_h as f64 - 1.0)
    } else {
        0.0
    };

    for dy in 0..dst_h as usize {
        let sy = y_ratio * dy as f64;
        let sy0 = sy.floor() as usize;
        let sy1 = (sy0 + 1).min(src_h as usize - 1);
        let fy = (sy - sy0 as f64) as f32;

        for dx in 0..dst_w as usize {
            let sx = x_ratio * dx as f64;
            let sx0 = sx.floor() as usize;
            let sx1 = (sx0 + 1).min(src_w as usize - 1);
            let fx = (sx - sx0 as f64) as f32;

            let dst_idx = (dy * dst_w as usize + dx) * c;
            for ch in 0..c {
                let p00 = src[(sy0 * src_w as usize + sx0) * c + ch];
                let p01 = src[(sy0 * src_w as usize + sx1) * c + ch];
                let p10 = src[(sy1 * src_w as usize + sx0) * c + ch];
                let p11 = src[(sy1 * src_w as usize + sx1) * c + ch];

                let val = p00 * (1.0 - fx) * (1.0 - fy)
                    + p01 * fx * (1.0 - fy)
                    + p10 * (1.0 - fx) * fy
                    + p11 * fx * fy;
                dst[dst_idx + ch] = val;
            }
        }
    }

    dst
}

/// Letterbox resize (maintain aspect ratio, pad with gray=128).
/// Returns (data, scale, pad_x, pad_y, ratio) where:
/// - data: resized and padded image in HWC f32 layout
/// - scale: the scale factor applied to the original image
/// - pad_x: horizontal padding offset
/// - pad_y: vertical padding offset
/// - ratio: scale ratio (same as scale)
pub fn letterbox_resize(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    channels: u32,
    dst_w: u32,
    dst_h: u32,
) -> (Vec<f32>, f32, f32, f32, f32) {
    let c = channels as usize;

    // Calculate scale to fit within dst while maintaining aspect ratio
    let ratio_w = dst_w as f32 / src_w as f32;
    let ratio_h = dst_h as f32 / src_h as f32;
    let ratio = ratio_w.min(ratio_h);

    let new_w = (src_w as f32 * ratio).round() as u32;
    let new_h = (src_h as f32 * ratio).round() as u32;

    let pad_x = (dst_w - new_w) as f32 / 2.0;
    let pad_y = (dst_h - new_h) as f32 / 2.0;

    // Resize to new dimensions
    let resized = resize_bilinear(src, src_w, src_h, channels, new_w, new_h);

    // Create padded output filled with gray (128.0)
    let mut dst = vec![128.0f32; dst_w as usize * dst_h as usize * c];

    let pad_x_int = pad_x.round() as usize;
    let pad_y_int = pad_y.round() as usize;

    // Copy resized image into padded canvas
    for y in 0..new_h as usize {
        for x in 0..new_w as usize {
            let src_idx = (y * new_w as usize + x) * c;
            let dst_idx = ((y + pad_y_int) * dst_w as usize + (x + pad_x_int)) * c;
            for ch in 0..c {
                dst[dst_idx + ch] = resized[src_idx + ch];
            }
        }
    }

    (dst, ratio, pad_x, pad_y, ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resize_bilinear_dimensions() {
        // 4x4 RGB image with all pixels = 100.0
        let src = vec![100.0f32; 4 * 4 * 3];
        let dst = resize_bilinear(&src, 4, 4, 3, 8, 8);
        assert_eq!(dst.len(), 8 * 8 * 3);
        // All values should still be ~100.0 since source is uniform
        for &v in &dst {
            assert!((v - 100.0).abs() < 1e-3, "unexpected value: {v}");
        }
    }

    #[test]
    fn test_resize_bilinear_downscale() {
        let src = vec![50.0f32; 10 * 10 * 3];
        let dst = resize_bilinear(&src, 10, 10, 3, 3, 3);
        assert_eq!(dst.len(), 3 * 3 * 3);
        for &v in &dst {
            assert!((v - 50.0).abs() < 1e-3);
        }
    }

    #[test]
    fn test_letterbox_resize_aspect_ratio() {
        // 100x50 image -> 640x640 letterbox
        let src = vec![200.0f32; 100 * 50 * 3];
        let (dst, ratio, pad_x, pad_y, _) = letterbox_resize(&src, 100, 50, 3, 640, 640);
        assert_eq!(dst.len(), 640 * 640 * 3);

        // Width is the constraining dimension: ratio = 640/100 = 6.4
        assert!((ratio - 6.4).abs() < 0.01, "ratio = {ratio}");

        // New height = 50 * 6.4 = 320, so vertical padding = (640-320)/2 = 160
        assert!((pad_y - 160.0).abs() < 1.0, "pad_y = {pad_y}");
        assert!(pad_x.abs() < 1.0, "pad_x = {pad_x}");
    }

    #[test]
    fn test_letterbox_resize_tall_image() {
        // 50x100 image -> 640x640 letterbox
        let src = vec![150.0f32; 50 * 100 * 3];
        let (dst, ratio, pad_x, pad_y, _) = letterbox_resize(&src, 50, 100, 3, 640, 640);
        assert_eq!(dst.len(), 640 * 640 * 3);

        // Height is constraining: ratio = 640/100 = 6.4
        assert!((ratio - 6.4).abs() < 0.01, "ratio = {ratio}");
        // New width = 50 * 6.4 = 320, horizontal padding = (640-320)/2 = 160
        assert!((pad_x - 160.0).abs() < 1.0, "pad_x = {pad_x}");
        assert!(pad_y.abs() < 1.0, "pad_y = {pad_y}");
    }

    #[test]
    fn test_preprocess_image_shape() {
        // Create a 10x10 RGB image
        let w = 10u32;
        let h = 10u32;
        let stride = w * 3;
        let data = vec![128u8; (stride * h) as usize];
        let image = HImage::new(&data, w, h, stride, PixelFormat::Rgb24).unwrap();

        let params = PreprocessParams::imagenet();
        let tensor = preprocess_image(&image, &params).unwrap();

        // Output should be [1, 3, 224, 224]
        assert_eq!(tensor.shape(), &[1, 3, 224, 224]);
    }

    #[test]
    fn test_preprocess_image_mono8() {
        let w = 8u32;
        let h = 8u32;
        let stride = w;
        let data = vec![64u8; (stride * h) as usize];
        let image = HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap();

        let params = PreprocessParams::normalize_01(16, 16);
        let tensor = preprocess_image(&image, &params).unwrap();
        assert_eq!(tensor.shape(), &[1, 3, 16, 16]);
    }
}
