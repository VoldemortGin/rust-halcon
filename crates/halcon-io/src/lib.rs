//! halcon-io: 图像读写模块
//!
//! 基于 `image` crate 提供图像文件的读取和写入功能，
//! 不依赖 OpenCV，纯 Rust 实现。

use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use std::path::Path;

/// 从文件读取图像
///
/// 支持 PNG, JPEG, BMP, TIFF, WebP 等格式。
/// 返回的图像格式取决于文件内容：
/// - 灰度图 -> Mono8
/// - RGB 图 -> Rgb24
/// - RGBA 图 -> Rgba32
pub fn read_image(path: impl AsRef<Path>) -> HResult<HImage> {
    let path = path.as_ref();
    let img = image::open(path).map_err(|e| HalconError::Other(format!("读取图像失败: {e}")))?;

    match img.color() {
        image::ColorType::L8 => {
            let gray = img.into_luma8();
            let (w, h) = gray.dimensions();
            let stride = w;
            let data = gray.into_raw();
            unsafe { Ok(HImage::from_raw_vec(data, w, h, stride, PixelFormat::Mono8)) }
        }
        image::ColorType::L16 => {
            let gray16 = img.into_luma16();
            let (w, h) = gray16.dimensions();
            let stride = w * 2;
            let raw = gray16.into_raw();
            // u16 -> u8 字节
            let data: Vec<u8> = raw.iter().flat_map(|v| v.to_ne_bytes()).collect();
            unsafe { Ok(HImage::from_raw_vec(data, w, h, stride, PixelFormat::Mono16)) }
        }
        image::ColorType::Rgb8 => {
            let rgb = img.into_rgb8();
            let (w, h) = rgb.dimensions();
            let stride = w * 3;
            let data = rgb.into_raw();
            unsafe { Ok(HImage::from_raw_vec(data, w, h, stride, PixelFormat::Rgb24)) }
        }
        image::ColorType::Rgba8 => {
            let rgba = img.into_rgba8();
            let (w, h) = rgba.dimensions();
            let stride = w * 4;
            let data = rgba.into_raw();
            unsafe { Ok(HImage::from_raw_vec(data, w, h, stride, PixelFormat::Rgba32)) }
        }
        other => Err(HalconError::UnsupportedFormat(format!("{other:?}"))),
    }
}

/// 将图像写入文件
///
/// 文件格式由扩展名决定（.png, .jpg, .bmp, .tiff）
pub fn write_image(image: &HImage, path: impl AsRef<Path>) -> HResult<()> {
    let path = path.as_ref();
    let w = image.width();
    let h = image.height();

    // 如果 stride == width * bpp，可以直接使用数据；否则需要去除 padding
    let data = compact_image_data(image);

    let result = match image.format() {
        PixelFormat::Mono8 => {
            let buf = image::GrayImage::from_raw(w, h, data)
                .ok_or_else(|| HalconError::Other("创建灰度图缓冲区失败".into()))?;
            buf.save(path)
        }
        PixelFormat::Rgb24 => {
            let buf = image::RgbImage::from_raw(w, h, data)
                .ok_or_else(|| HalconError::Other("创建 RGB 图缓冲区失败".into()))?;
            buf.save(path)
        }
        PixelFormat::Rgba32 => {
            let buf = image::RgbaImage::from_raw(w, h, data)
                .ok_or_else(|| HalconError::Other("创建 RGBA 图缓冲区失败".into()))?;
            buf.save(path)
        }
        other => {
            return Err(HalconError::UnsupportedFormat(format!(
                "写入不支持 {other:?} 格式"
            )))
        }
    };

    result.map_err(|e| HalconError::Other(format!("写入图像失败: {e}")))
}

/// 去除行 padding，返回紧凑的像素数据
fn compact_image_data(image: &HImage) -> Vec<u8> {
    let bpp = image.format().bytes_per_pixel();
    let row_bytes = image.width() as usize * bpp;

    if image.stride() as usize == row_bytes {
        // 没有 padding，直接返回
        return image.data().to_vec();
    }

    // 有 padding，逐行拷贝
    let mut data = Vec::with_capacity(row_bytes * image.height() as usize);
    for y in 0..image.height() {
        let row = image.row(y).unwrap();
        data.extend_from_slice(row);
    }
    data
}

/// 色彩空间转换：RGB -> 灰度
pub fn rgb_to_gray(image: &HImage) -> HResult<HImage> {
    if image.format() != PixelFormat::Rgb24 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Rgb24,
            actual: image.format(),
        });
    }

    let w = image.width();
    let h = image.height();
    let mut out = HImage::zeros(w, h, PixelFormat::Mono8)?;

    for y in 0..h {
        let src = image.row(y)?;
        let dst = out.row_mut(y)?;
        for x in 0..w as usize {
            let r = src[x * 3] as f32;
            let g = src[x * 3 + 1] as f32;
            let b = src[x * 3 + 2] as f32;
            // ITU-R BT.601 标准灰度转换
            dst[x] = (0.299 * r + 0.587 * g + 0.114 * b).round() as u8;
        }
    }
    Ok(out)
}

/// 色彩空间转换：灰度 -> RGB
pub fn gray_to_rgb(image: &HImage) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }

    let w = image.width();
    let h = image.height();
    let mut out = HImage::zeros(w, h, PixelFormat::Rgb24)?;

    for y in 0..h {
        let src = image.row(y)?;
        let dst = out.row_mut(y)?;
        for x in 0..w as usize {
            let v = src[x];
            dst[x * 3] = v;
            dst[x * 3 + 1] = v;
            dst[x * 3 + 2] = v;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_and_convert_gray() {
        let img = HImage::zeros(100, 100, PixelFormat::Rgb24).unwrap();
        let gray = rgb_to_gray(&img).unwrap();
        assert_eq!(gray.format(), PixelFormat::Mono8);
        assert_eq!(gray.width(), 100);
        assert_eq!(gray.height(), 100);
    }

    #[test]
    fn test_gray_to_rgb_roundtrip() {
        let gray = HImage::zeros(50, 50, PixelFormat::Mono8).unwrap();
        let rgb = gray_to_rgb(&gray).unwrap();
        assert_eq!(rgb.format(), PixelFormat::Rgb24);
        let gray2 = rgb_to_gray(&rgb).unwrap();
        assert_eq!(gray2.data(), gray.data());
    }
}
