//! 图像算术运算
//!
//! 纯 Rust 实现的像素级算术操作，不依赖 OpenCV。

use halcon_core::{HImage, HResult, HalconError, PixelFormat};

// ---------------------------------------------------------------------------
// 内部辅助
// ---------------------------------------------------------------------------

/// 校验两幅图像的尺寸和格式是否一致
fn validate_binary_op(a: &HImage, b: &HImage) -> HResult<()> {
    if a.width() != b.width() || a.height() != b.height() {
        return Err(HalconError::InvalidParameter(format!(
            "图像尺寸不匹配: {}x{} vs {}x{}",
            a.width(),
            a.height(),
            b.width(),
            b.height()
        )));
    }
    if a.format() != b.format() {
        return Err(HalconError::PixelFormatMismatch {
            expected: a.format(),
            actual: b.format(),
        });
    }
    Ok(())
}

/// 校验图像为 Mono8 格式
fn validate_mono8(img: &HImage, name: &str) -> HResult<()> {
    if img.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(format!(
            "{} 仅支持 Mono8, 实际: {:?}",
            name,
            img.format()
        )));
    }
    Ok(())
}

/// 对两幅图像的每个字节执行逐像素操作 (适用于 Mono8 和多通道 8-bit 格式)
fn binary_op_u8(
    a: &HImage,
    b: &HImage,
    op: impl Fn(u8, u8) -> u8,
) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    let mut dst = HImage::zeros(a.width(), a.height(), a.format())?;
    for y in 0..a.height() {
        let ra = a.row(y)?;
        let rb = b.row(y)?;
        let rd = dst.row_mut(y)?;
        for i in 0..ra.len() {
            rd[i] = op(ra[i], rb[i]);
        }
    }
    Ok(dst)
}

/// 对两幅 Mono16 图像执行逐像素操作
fn binary_op_u16(
    a: &HImage,
    b: &HImage,
    op: impl Fn(u16, u16) -> u16,
) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    let mut dst = HImage::zeros(a.width(), a.height(), a.format())?;
    for y in 0..a.height() {
        let ra = a.row(y)?;
        let rb = b.row(y)?;
        let rd = dst.row_mut(y)?;
        for i in (0..ra.len()).step_by(2) {
            let va = u16::from_ne_bytes([ra[i], ra[i + 1]]);
            let vb = u16::from_ne_bytes([rb[i], rb[i + 1]]);
            let vr = op(va, vb);
            let bytes = vr.to_ne_bytes();
            rd[i] = bytes[0];
            rd[i + 1] = bytes[1];
        }
    }
    Ok(dst)
}

/// 对两幅 Float32 图像执行逐像素操作
fn binary_op_f32(
    a: &HImage,
    b: &HImage,
    op: impl Fn(f32, f32) -> f32,
) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    let mut dst = HImage::zeros(a.width(), a.height(), a.format())?;
    for y in 0..a.height() {
        let ra = a.row(y)?;
        let rb = b.row(y)?;
        let rd = dst.row_mut(y)?;
        for i in (0..ra.len()).step_by(4) {
            let va = f32::from_ne_bytes([ra[i], ra[i + 1], ra[i + 2], ra[i + 3]]);
            let vb = f32::from_ne_bytes([rb[i], rb[i + 1], rb[i + 2], rb[i + 3]]);
            let vr = op(va, vb);
            let bytes = vr.to_ne_bytes();
            rd[i] = bytes[0];
            rd[i + 1] = bytes[1];
            rd[i + 2] = bytes[2];
            rd[i + 3] = bytes[3];
        }
    }
    Ok(dst)
}

/// 对两幅图像按格式分发二元操作
fn binary_op_dispatch(
    a: &HImage,
    b: &HImage,
    op_u8: impl Fn(u8, u8) -> u8,
    op_u16: impl Fn(u16, u16) -> u16,
    op_f32: impl Fn(f32, f32) -> f32,
) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    match a.format() {
        PixelFormat::Mono8 | PixelFormat::Rgb24 | PixelFormat::Bgr24
        | PixelFormat::Rgba32 | PixelFormat::Bgra32 => binary_op_u8(a, b, op_u8),
        PixelFormat::Mono16 => binary_op_u16(a, b, op_u16),
        PixelFormat::Float32 => binary_op_f32(a, b, op_f32),
    }
}

// ---------------------------------------------------------------------------
// 二元算术运算
// ---------------------------------------------------------------------------

/// 逐像素饱和加法: result = saturating_add(a, b)
pub fn add_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    binary_op_dispatch(
        a,
        b,
        |a, b| a.saturating_add(b),
        |a, b| a.saturating_add(b),
        |a, b| a + b,
    )
}

/// 逐像素饱和减法: result = saturating_sub(a, b)
pub fn sub_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    binary_op_dispatch(
        a,
        b,
        |a, b| a.saturating_sub(b),
        |a, b| a.saturating_sub(b),
        |a, b| a - b,
    )
}

/// 逐像素乘法: result = clamp((a * b) * scale)
pub fn mult_image(a: &HImage, b: &HImage, scale: f64) -> HResult<HImage> {
    binary_op_dispatch(
        a,
        b,
        |a, b| {
            let v = (a as f64) * (b as f64) * scale;
            v.round().clamp(0.0, 255.0) as u8
        },
        |a, b| {
            let v = (a as f64) * (b as f64) * scale;
            v.round().clamp(0.0, 65535.0) as u16
        },
        |a, b| (a as f64 * b as f64 * scale) as f32,
    )
}

/// 逐像素绝对差: result = |a - b|
pub fn abs_diff_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    binary_op_dispatch(
        a,
        b,
        |a, b| a.abs_diff(b),
        |a, b| a.abs_diff(b),
        |a, b| (a - b).abs(),
    )
}

/// 逐像素取最大值: result = max(a, b)
pub fn max_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    binary_op_dispatch(
        a,
        b,
        |a, b| a.max(b),
        |a, b| a.max(b),
        |a, b| a.max(b),
    )
}

/// 逐像素取最小值: result = min(a, b)
pub fn min_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    binary_op_dispatch(
        a,
        b,
        |a, b| a.min(b),
        |a, b| a.min(b),
        |a, b| a.min(b),
    )
}

// ---------------------------------------------------------------------------
// 一元运算
// ---------------------------------------------------------------------------

/// 线性缩放: result = clamp(pixel * factor + offset)
pub fn scale_image(image: &HImage, factor: f64, offset: f64) -> HResult<HImage> {
    let mut dst = HImage::zeros(image.width(), image.height(), image.format())?;
    match image.format() {
        PixelFormat::Mono8 | PixelFormat::Rgb24 | PixelFormat::Bgr24
        | PixelFormat::Rgba32 | PixelFormat::Bgra32 => {
            for y in 0..image.height() {
                let src = image.row(y)?;
                let d = dst.row_mut(y)?;
                for i in 0..src.len() {
                    let v = (src[i] as f64) * factor + offset;
                    d[i] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        PixelFormat::Mono16 => {
            for y in 0..image.height() {
                let src = image.row(y)?;
                let d = dst.row_mut(y)?;
                for i in (0..src.len()).step_by(2) {
                    let v = u16::from_ne_bytes([src[i], src[i + 1]]) as f64;
                    let v = (v * factor + offset).round().clamp(0.0, 65535.0) as u16;
                    let bytes = v.to_ne_bytes();
                    d[i] = bytes[0];
                    d[i + 1] = bytes[1];
                }
            }
        }
        PixelFormat::Float32 => {
            for y in 0..image.height() {
                let src = image.row(y)?;
                let d = dst.row_mut(y)?;
                for i in (0..src.len()).step_by(4) {
                    let v = f32::from_ne_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
                    let v = (v as f64 * factor + offset) as f32;
                    let bytes = v.to_ne_bytes();
                    d[i] = bytes[0];
                    d[i + 1] = bytes[1];
                    d[i + 2] = bytes[2];
                    d[i + 3] = bytes[3];
                }
            }
        }
    }
    Ok(dst)
}

/// 像素反转: result = max_value - pixel
pub fn invert_image(image: &HImage) -> HResult<HImage> {
    let mut dst = HImage::zeros(image.width(), image.height(), image.format())?;
    match image.format() {
        PixelFormat::Mono8 | PixelFormat::Rgb24 | PixelFormat::Bgr24
        | PixelFormat::Rgba32 | PixelFormat::Bgra32 => {
            for y in 0..image.height() {
                let src = image.row(y)?;
                let d = dst.row_mut(y)?;
                for i in 0..src.len() {
                    d[i] = 255 - src[i];
                }
            }
        }
        PixelFormat::Mono16 => {
            for y in 0..image.height() {
                let src = image.row(y)?;
                let d = dst.row_mut(y)?;
                for i in (0..src.len()).step_by(2) {
                    let v = u16::from_ne_bytes([src[i], src[i + 1]]);
                    let v = 65535 - v;
                    let bytes = v.to_ne_bytes();
                    d[i] = bytes[0];
                    d[i + 1] = bytes[1];
                }
            }
        }
        PixelFormat::Float32 => {
            for y in 0..image.height() {
                let src = image.row(y)?;
                let d = dst.row_mut(y)?;
                for i in (0..src.len()).step_by(4) {
                    let v = f32::from_ne_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
                    let v = 1.0 - v;
                    let bytes = v.to_ne_bytes();
                    d[i] = bytes[0];
                    d[i + 1] = bytes[1];
                    d[i + 2] = bytes[2];
                    d[i + 3] = bytes[3];
                }
            }
        }
    }
    Ok(dst)
}

// ---------------------------------------------------------------------------
// 位运算 (仅 Mono8)
// ---------------------------------------------------------------------------

/// 逐像素按位与 (仅 Mono8)
pub fn and_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    validate_mono8(a, "and_image")?;
    binary_op_u8(a, b, |a, b| a & b)
}

/// 逐像素按位或 (仅 Mono8)
pub fn or_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    validate_mono8(a, "or_image")?;
    binary_op_u8(a, b, |a, b| a | b)
}

/// 逐像素按位异或 (仅 Mono8)
pub fn xor_image(a: &HImage, b: &HImage) -> HResult<HImage> {
    validate_binary_op(a, b)?;
    validate_mono8(a, "xor_image")?;
    binary_op_u8(a, b, |a, b| a ^ b)
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    /// 创建一个 Mono8 测试图像，所有像素填充为同一值
    fn mono8_filled(w: u32, h: u32, val: u8) -> HImage {
        let stride = w;
        let data = vec![val; (stride * h) as usize];
        HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap()
    }

    /// 创建 Mono8 图像，从切片填充 (1 行)
    fn mono8_from_row(pixels: &[u8]) -> HImage {
        let w = pixels.len() as u32;
        HImage::new(pixels, w, 1, w, PixelFormat::Mono8).unwrap()
    }

    // --- add_image ---

    #[test]
    fn test_add_image_basic() {
        let a = mono8_from_row(&[10, 20, 30]);
        let b = mono8_from_row(&[5, 15, 25]);
        let r = add_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[15, 35, 55]);
    }

    #[test]
    fn test_add_image_saturating() {
        let a = mono8_filled(2, 1, 200);
        let b = mono8_filled(2, 1, 100);
        let r = add_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[255, 255]);
    }

    // --- sub_image ---

    #[test]
    fn test_sub_image_basic() {
        let a = mono8_from_row(&[50, 100, 200]);
        let b = mono8_from_row(&[10, 30, 50]);
        let r = sub_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[40, 70, 150]);
    }

    #[test]
    fn test_sub_image_saturating() {
        let a = mono8_filled(2, 1, 10);
        let b = mono8_filled(2, 1, 50);
        let r = sub_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[0, 0]);
    }

    // --- mult_image ---

    #[test]
    fn test_mult_image_basic() {
        let a = mono8_from_row(&[10, 20]);
        let b = mono8_from_row(&[2, 3]);
        // (10 * 2) * 0.5 = 10, (20 * 3) * 0.5 = 30
        let r = mult_image(&a, &b, 0.5).unwrap();
        assert_eq!(r.row(0).unwrap(), &[10, 30]);
    }

    #[test]
    fn test_mult_image_clamp() {
        let a = mono8_from_row(&[200]);
        let b = mono8_from_row(&[200]);
        let r = mult_image(&a, &b, 1.0).unwrap();
        assert_eq!(r.row(0).unwrap(), &[255]); // clamped
    }

    // --- abs_diff_image ---

    #[test]
    fn test_abs_diff_image() {
        let a = mono8_from_row(&[10, 100, 200]);
        let b = mono8_from_row(&[20, 50, 250]);
        let r = abs_diff_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[10, 50, 50]);
    }

    // --- max_image / min_image ---

    #[test]
    fn test_max_image() {
        let a = mono8_from_row(&[10, 100, 200]);
        let b = mono8_from_row(&[20, 50, 250]);
        let r = max_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[20, 100, 250]);
    }

    #[test]
    fn test_min_image() {
        let a = mono8_from_row(&[10, 100, 200]);
        let b = mono8_from_row(&[20, 50, 250]);
        let r = min_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[10, 50, 200]);
    }

    // --- scale_image ---

    #[test]
    fn test_scale_image() {
        let img = mono8_from_row(&[50, 100, 200]);
        let r = scale_image(&img, 2.0, 10.0).unwrap();
        // 50*2+10=110, 100*2+10=210, 200*2+10=410 -> clamped 255
        assert_eq!(r.row(0).unwrap(), &[110, 210, 255]);
    }

    #[test]
    fn test_scale_image_clamp_low() {
        let img = mono8_from_row(&[10]);
        let r = scale_image(&img, 1.0, -20.0).unwrap();
        assert_eq!(r.row(0).unwrap(), &[0]); // clamped to 0
    }

    // --- invert_image ---

    #[test]
    fn test_invert_image() {
        let img = mono8_from_row(&[0, 128, 255]);
        let r = invert_image(&img).unwrap();
        assert_eq!(r.row(0).unwrap(), &[255, 127, 0]);
    }

    // --- bitwise operations ---

    #[test]
    fn test_and_image() {
        let a = mono8_from_row(&[0xFF, 0x0F, 0xAA]);
        let b = mono8_from_row(&[0x0F, 0x0F, 0x55]);
        let r = and_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[0x0F, 0x0F, 0x00]);
    }

    #[test]
    fn test_or_image() {
        let a = mono8_from_row(&[0xF0, 0x0F, 0xAA]);
        let b = mono8_from_row(&[0x0F, 0x0F, 0x55]);
        let r = or_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[0xFF, 0x0F, 0xFF]);
    }

    #[test]
    fn test_xor_image() {
        let a = mono8_from_row(&[0xFF, 0x0F, 0xAA]);
        let b = mono8_from_row(&[0xFF, 0x0F, 0x55]);
        let r = xor_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[0x00, 0x00, 0xFF]);
    }

    // --- error cases ---

    #[test]
    fn test_dimension_mismatch() {
        let a = mono8_filled(4, 4, 0);
        let b = mono8_filled(3, 4, 0);
        assert!(add_image(&a, &b).is_err());
    }

    #[test]
    fn test_format_mismatch() {
        let a = mono8_filled(4, 4, 0);
        let data = vec![0u8; 4 * 4 * 3];
        let b = HImage::new(&data, 4, 4, 4 * 3, PixelFormat::Rgb24).unwrap();
        assert!(add_image(&a, &b).is_err());
    }

    #[test]
    fn test_bitwise_rejects_non_mono8() {
        let data = vec![0u8; 4 * 4 * 3];
        let a = HImage::new(&data, 4, 4, 4 * 3, PixelFormat::Rgb24).unwrap();
        let b = HImage::new(&data, 4, 4, 4 * 3, PixelFormat::Rgb24).unwrap();
        assert!(and_image(&a, &b).is_err());
        assert!(or_image(&a, &b).is_err());
        assert!(xor_image(&a, &b).is_err());
    }

    // --- Rgb24 multi-channel test ---

    #[test]
    fn test_add_image_rgb24() {
        let data_a = vec![10, 20, 30, 40, 50, 60]; // 2 pixels
        let data_b = vec![5, 10, 15, 20, 25, 30];
        let a = HImage::new(&data_a, 2, 1, 6, PixelFormat::Rgb24).unwrap();
        let b = HImage::new(&data_b, 2, 1, 6, PixelFormat::Rgb24).unwrap();
        let r = add_image(&a, &b).unwrap();
        assert_eq!(r.row(0).unwrap(), &[15, 30, 45, 60, 75, 90]);
    }

    // --- Mono16 test ---

    #[test]
    fn test_add_image_mono16() {
        let va: u16 = 1000;
        let vb: u16 = 2000;
        let mut data_a = vec![0u8; 4]; // 2 pixels
        let mut data_b = vec![0u8; 4];
        data_a[0..2].copy_from_slice(&va.to_ne_bytes());
        data_a[2..4].copy_from_slice(&va.to_ne_bytes());
        data_b[0..2].copy_from_slice(&vb.to_ne_bytes());
        data_b[2..4].copy_from_slice(&vb.to_ne_bytes());
        let a = HImage::new(&data_a, 2, 1, 4, PixelFormat::Mono16).unwrap();
        let b = HImage::new(&data_b, 2, 1, 4, PixelFormat::Mono16).unwrap();
        let r = add_image(&a, &b).unwrap();
        let row = r.row(0).unwrap();
        let p0 = u16::from_ne_bytes([row[0], row[1]]);
        let p1 = u16::from_ne_bytes([row[2], row[3]]);
        assert_eq!(p0, 3000);
        assert_eq!(p1, 3000);
    }

    #[test]
    fn test_invert_mono16() {
        let v: u16 = 1000;
        let mut data = vec![0u8; 2];
        data[0..2].copy_from_slice(&v.to_ne_bytes());
        let img = HImage::new(&data, 1, 1, 2, PixelFormat::Mono16).unwrap();
        let r = invert_image(&img).unwrap();
        let row = r.row(0).unwrap();
        let p = u16::from_ne_bytes([row[0], row[1]]);
        assert_eq!(p, 65535 - 1000);
    }
}
