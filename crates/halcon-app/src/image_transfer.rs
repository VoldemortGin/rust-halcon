use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use image::{GrayImage, RgbImage, RgbaImage};

use halcon_core::{HImage, PixelFormat};

use crate::AppResult;
use crate::error::AppError;

/// Convert an HImage to a base64-encoded PNG data URL.
pub fn himage_to_data_url(img: &HImage) -> AppResult<String> {
    let w = img.width();
    let h = img.height();
    let data = compact_data(img);

    let png_bytes = match img.format() {
        PixelFormat::Mono8 => {
            let gray = GrayImage::from_raw(w, h, data)
                .ok_or_else(|| AppError::Internal("Failed to create GrayImage".into()))?;
            encode_png_gray(&gray)?
        }
        PixelFormat::Rgb24 => {
            let rgb = RgbImage::from_raw(w, h, data)
                .ok_or_else(|| AppError::Internal("Failed to create RgbImage".into()))?;
            encode_png_rgb(&rgb)?
        }
        PixelFormat::Rgba32 => {
            let rgba = RgbaImage::from_raw(w, h, data)
                .ok_or_else(|| AppError::Internal("Failed to create RgbaImage".into()))?;
            encode_png_rgba(&rgba)?
        }
        PixelFormat::Bgr24 => {
            let mut rgb_data = data;
            for chunk in rgb_data.chunks_exact_mut(3) {
                chunk.swap(0, 2);
            }
            let rgb = RgbImage::from_raw(w, h, rgb_data)
                .ok_or_else(|| AppError::Internal("Failed to create RgbImage from BGR".into()))?;
            encode_png_rgb(&rgb)?
        }
        PixelFormat::Bgra32 => {
            let mut rgba_data = data;
            for chunk in rgba_data.chunks_exact_mut(4) {
                chunk.swap(0, 2);
            }
            let rgba = RgbaImage::from_raw(w, h, rgba_data)
                .ok_or_else(|| {
                    AppError::Internal("Failed to create RgbaImage from BGRA".into())
                })?;
            encode_png_rgba(&rgba)?
        }
        PixelFormat::Mono16 => {
            // Normalize u16 values to u8
            let u16_data: Vec<u16> = data
                .chunks_exact(2)
                .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                .collect();
            let (min_val, max_val) = u16_data.iter().fold((u16::MAX, u16::MIN), |(mn, mx), &v| {
                (mn.min(v), mx.max(v))
            });
            let range = (max_val - min_val).max(1) as f64;
            let normalized: Vec<u8> = u16_data
                .iter()
                .map(|&v| ((v - min_val) as f64 / range * 255.0).round() as u8)
                .collect();
            let gray = GrayImage::from_raw(w, h, normalized)
                .ok_or_else(|| AppError::Internal("Failed to create GrayImage from Mono16".into()))?;
            encode_png_gray(&gray)?
        }
        PixelFormat::Float32 => {
            // Normalize f32 values to u8
            let f32_data: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (min_val, max_val) = f32_data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
                (mn.min(v), mx.max(v))
            });
            let range = (max_val - min_val).max(f32::EPSILON) as f64;
            let normalized: Vec<u8> = f32_data
                .iter()
                .map(|&v| ((v - min_val) as f64 / range * 255.0).round() as u8)
                .collect();
            let gray = GrayImage::from_raw(w, h, normalized)
                .ok_or_else(|| {
                    AppError::Internal("Failed to create GrayImage from Float32".into())
                })?;
            encode_png_gray(&gray)?
        }
    };

    let b64 = BASE64.encode(&png_bytes);
    Ok(format!("data:image/png;base64,{b64}"))
}

/// Remove row padding from image data.
fn compact_data(img: &HImage) -> Vec<u8> {
    let bpp = img.format().bytes_per_pixel();
    let row_bytes = img.width() as usize * bpp;

    if img.stride() as usize == row_bytes {
        return img.data().to_vec();
    }

    let mut out = Vec::with_capacity(row_bytes * img.height() as usize);
    for y in 0..img.height() {
        let row = img.row(y).unwrap();
        out.extend_from_slice(&row[..row_bytes]);
    }
    out
}

fn encode_png_gray(img: &GrayImage) -> AppResult<Vec<u8>> {
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| AppError::Internal(format!("PNG encode failed: {e}")))?;
    Ok(buf.into_inner())
}

fn encode_png_rgb(img: &RgbImage) -> AppResult<Vec<u8>> {
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| AppError::Internal(format!("PNG encode failed: {e}")))?;
    Ok(buf.into_inner())
}

fn encode_png_rgba(img: &RgbaImage) -> AppResult<Vec<u8>> {
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(|e| AppError::Internal(format!("PNG encode failed: {e}")))?;
    Ok(buf.into_inner())
}
