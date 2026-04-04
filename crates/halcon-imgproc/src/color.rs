//! 色彩空间转换模块
//!
//! 纯 Rust 实现，不依赖 OpenCV。支持 RGB 与 HSV、HSL、Lab、YUV、YCrCb 等色彩空间的互转，
//! 以及通道分解/合成操作。

use halcon_core::{HImage, HResult, HalconError, PixelFormat};

// ---------------------------------------------------------------------------
// Helper: ensure input is 3-channel 8-bit, return pixel data as contiguous RGB triplets
// ---------------------------------------------------------------------------

/// Accept Rgb24 or Bgr24; if Bgr24 swap channels so the caller always works with RGB order.
/// Returns (width, height, rgb_data_vec).
fn ensure_rgb_input(image: &HImage) -> HResult<(u32, u32, Vec<u8>)> {
    match image.format() {
        PixelFormat::Rgb24 => {
            let w = image.width();
            let h = image.height();
            let data = compact_data(image);
            Ok((w, h, data))
        }
        PixelFormat::Bgr24 => {
            let w = image.width();
            let h = image.height();
            let mut data = compact_data(image);
            // swap B and R in-place
            for i in (0..data.len()).step_by(3) {
                data.swap(i, i + 2);
            }
            Ok((w, h, data))
        }
        other => Err(HalconError::UnsupportedFormat(format!(
            "需要 Rgb24 或 Bgr24 格式，实际为 {other:?}"
        ))),
    }
}

/// Ensure the image is a 3-channel 8-bit image (any 3-ch format).
fn ensure_3ch(image: &HImage) -> HResult<(u32, u32, Vec<u8>)> {
    match image.format() {
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
            let w = image.width();
            let h = image.height();
            let data = compact_data(image);
            Ok((w, h, data))
        }
        other => Err(HalconError::UnsupportedFormat(format!(
            "需要 3 通道 8-bit 格式，实际为 {other:?}"
        ))),
    }
}

/// Strip row padding, return contiguous pixel bytes.
fn compact_data(image: &HImage) -> Vec<u8> {
    let bpp = image.format().bytes_per_pixel();
    let row_bytes = image.width() as usize * bpp;
    if image.stride() as usize == row_bytes {
        return image.data().to_vec();
    }
    let mut out = Vec::with_capacity(row_bytes * image.height() as usize);
    for y in 0..image.height() {
        let row = image.row(y).unwrap();
        out.extend_from_slice(row);
    }
    out
}

/// Build an HImage from contiguous 3-channel data.
fn build_rgb_image(data: Vec<u8>, w: u32, h: u32) -> HResult<HImage> {
    let stride = w * 3;
    unsafe { Ok(HImage::from_raw_vec(data, w, h, stride, PixelFormat::Rgb24)) }
}

// ============================================================================
// RGB <-> Gray (BT.601)
// ============================================================================

/// RGB -> 灰度 (BT.601: Y = 0.299R + 0.587G + 0.114B)
pub fn rgb_to_gray(image: &HImage) -> HResult<HImage> {
    let (w, h, rgb) = ensure_rgb_input(image)?;
    let mut out = HImage::zeros(w, h, PixelFormat::Mono8)?;
    let dst = out.data_mut();
    for i in 0..(w as usize * h as usize) {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;
        dst[i] = (0.299 * r + 0.587 * g + 0.114 * b).round() as u8;
    }
    Ok(out)
}

/// 灰度 -> RGB (每通道复制灰度值)
pub fn gray_to_rgb(image: &HImage) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }
    let w = image.width();
    let h = image.height();
    let src = compact_data(image);
    let mut data = vec![0u8; w as usize * h as usize * 3];
    for i in 0..src.len() {
        let v = src[i];
        data[i * 3] = v;
        data[i * 3 + 1] = v;
        data[i * 3 + 2] = v;
    }
    build_rgb_image(data, w, h)
}

// ============================================================================
// BGR <-> RGB (channel swap)
// ============================================================================

/// BGR -> RGB (交换 R 和 B 通道)
pub fn bgr_to_rgb(image: &HImage) -> HResult<HImage> {
    let (w, h, data) = ensure_3ch(image)?;
    let mut out = data;
    for i in (0..out.len()).step_by(3) {
        out.swap(i, i + 2);
    }
    let stride = w * 3;
    unsafe { Ok(HImage::from_raw_vec(out, w, h, stride, PixelFormat::Rgb24)) }
}

/// RGB -> BGR (交换 R 和 B 通道)
pub fn rgb_to_bgr(image: &HImage) -> HResult<HImage> {
    let (w, h, data) = ensure_3ch(image)?;
    let mut out = data;
    for i in (0..out.len()).step_by(3) {
        out.swap(i, i + 2);
    }
    let stride = w * 3;
    unsafe { Ok(HImage::from_raw_vec(out, w, h, stride, PixelFormat::Bgr24)) }
}

// ============================================================================
// RGB <-> HSV (OpenCV convention: H 0-180, S 0-255, V 0-255)
// ============================================================================

/// RGB -> HSV (H: 0-180, S: 0-255, V: 0-255)
pub fn rgb_to_hsv(image: &HImage) -> HResult<HImage> {
    let (w, h, rgb) = ensure_rgb_input(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;

        let v_max = r.max(g).max(b);
        let v_min = r.min(g).min(b);
        let diff = v_max - v_min;

        // Value
        let v = v_max;

        // Saturation
        let s = if v_max == 0.0 { 0.0 } else { diff * 255.0 / v_max };

        // Hue
        let h_val = if diff == 0.0 {
            0.0
        } else if v_max == r {
            let mut hh = 30.0 * (g - b) / diff;
            if hh < 0.0 {
                hh += 180.0;
            }
            hh
        } else if v_max == g {
            60.0 + 30.0 * (b - r) / diff
        } else {
            120.0 + 30.0 * (r - g) / diff
        };

        out[i * 3] = clamp_u8(h_val.round());
        out[i * 3 + 1] = clamp_u8(s.round());
        out[i * 3 + 2] = clamp_u8(v.round());
    }

    build_rgb_image(out, w, h)
}

/// HSV -> RGB (H: 0-180, S: 0-255, V: 0-255)
pub fn hsv_to_rgb(image: &HImage) -> HResult<HImage> {
    let (w, h, hsv) = ensure_3ch(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let h_val = hsv[i * 3] as f32 * 2.0; // scale 0-180 -> 0-360
        let s = hsv[i * 3 + 1] as f32 / 255.0;
        let v = hsv[i * 3 + 2] as f32 / 255.0;

        if s == 0.0 {
            let val = (v * 255.0).round() as u8;
            out[i * 3] = val;
            out[i * 3 + 1] = val;
            out[i * 3 + 2] = val;
            continue;
        }

        let hh = h_val / 60.0;
        let sector = hh.floor() as i32;
        let f = hh - sector as f32;
        let p = v * (1.0 - s);
        let q = v * (1.0 - s * f);
        let t = v * (1.0 - s * (1.0 - f));

        let (r, g, b) = match sector % 6 {
            0 => (v, t, p),
            1 => (q, v, p),
            2 => (p, v, t),
            3 => (p, q, v),
            4 => (t, p, v),
            _ => (v, p, q),
        };

        out[i * 3] = (r * 255.0).round() as u8;
        out[i * 3 + 1] = (g * 255.0).round() as u8;
        out[i * 3 + 2] = (b * 255.0).round() as u8;
    }

    build_rgb_image(out, w, h)
}

// ============================================================================
// RGB <-> HSL (H: 0-180, S: 0-255, L: 0-255)
// ============================================================================

/// RGB -> HSL (H: 0-180, S: 0-255, L: 0-255)
pub fn rgb_to_hsl(image: &HImage) -> HResult<HImage> {
    let (w, h, rgb) = ensure_rgb_input(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let r = rgb[i * 3] as f32 / 255.0;
        let g = rgb[i * 3 + 1] as f32 / 255.0;
        let b = rgb[i * 3 + 2] as f32 / 255.0;

        let c_max = r.max(g).max(b);
        let c_min = r.min(g).min(b);
        let diff = c_max - c_min;
        let l = (c_max + c_min) / 2.0;

        let s = if diff == 0.0 {
            0.0
        } else {
            diff / (1.0 - (2.0 * l - 1.0).abs())
        };

        let h_val = if diff == 0.0 {
            0.0
        } else if c_max == r {
            let mut hh = 30.0 * ((g - b) / diff);
            if hh < 0.0 {
                hh += 180.0;
            }
            hh
        } else if c_max == g {
            60.0 + 30.0 * (b - r) / diff
        } else {
            120.0 + 30.0 * (r - g) / diff
        };

        out[i * 3] = clamp_u8(h_val.round());
        out[i * 3 + 1] = clamp_u8((s * 255.0).round());
        out[i * 3 + 2] = clamp_u8((l * 255.0).round());
    }

    build_rgb_image(out, w, h)
}

/// HSL -> RGB (H: 0-180, S: 0-255, L: 0-255)
pub fn hsl_to_rgb(image: &HImage) -> HResult<HImage> {
    let (w, h, hsl) = ensure_3ch(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let h_val = hsl[i * 3] as f32 * 2.0 / 360.0; // 0-180 -> 0-1
        let s = hsl[i * 3 + 1] as f32 / 255.0;
        let l = hsl[i * 3 + 2] as f32 / 255.0;

        if s == 0.0 {
            let val = (l * 255.0).round() as u8;
            out[i * 3] = val;
            out[i * 3 + 1] = val;
            out[i * 3 + 2] = val;
            continue;
        }

        let q = if l < 0.5 {
            l * (1.0 + s)
        } else {
            l + s - l * s
        };
        let p = 2.0 * l - q;

        let r = hue_to_rgb(p, q, h_val + 1.0 / 3.0);
        let g = hue_to_rgb(p, q, h_val);
        let b = hue_to_rgb(p, q, h_val - 1.0 / 3.0);

        out[i * 3] = (r * 255.0).round() as u8;
        out[i * 3 + 1] = (g * 255.0).round() as u8;
        out[i * 3 + 2] = (b * 255.0).round() as u8;
    }

    build_rgb_image(out, w, h)
}

fn hue_to_rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 1.0 / 2.0 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    p
}

// ============================================================================
// RGB <-> CIE L*a*b* (D65 illuminant, sRGB)
// ============================================================================

// D65 reference white point
const D65_X: f32 = 0.950456;
const D65_Y: f32 = 1.0;
const D65_Z: f32 = 1.088754;

/// sRGB gamma decode: sRGB -> linear
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB gamma encode: linear -> sRGB
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Lab f(t) function
fn lab_f(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA * DELTA * DELTA {
        t.cbrt()
    } else {
        t / (3.0 * DELTA * DELTA) + 4.0 / 29.0
    }
}

/// Lab f_inv(t) function
fn lab_f_inv(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

/// RGB -> CIE L*a*b* (L: 0-255, a: 0-255, b: 0-255, offset by 128)
pub fn rgb_to_lab(image: &HImage) -> HResult<HImage> {
    let (w, h, rgb) = ensure_rgb_input(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let r_lin = srgb_to_linear(rgb[i * 3] as f32 / 255.0);
        let g_lin = srgb_to_linear(rgb[i * 3 + 1] as f32 / 255.0);
        let b_lin = srgb_to_linear(rgb[i * 3 + 2] as f32 / 255.0);

        // sRGB -> XYZ (D65)
        let x = 0.4124564 * r_lin + 0.3575761 * g_lin + 0.1804375 * b_lin;
        let y = 0.2126729 * r_lin + 0.7151522 * g_lin + 0.0721750 * b_lin;
        let z = 0.0193339 * r_lin + 0.1191920 * g_lin + 0.9503041 * b_lin;

        // XYZ -> Lab
        let fx = lab_f(x / D65_X);
        let fy = lab_f(y / D65_Y);
        let fz = lab_f(z / D65_Z);

        let l_star = 116.0 * fy - 16.0; // 0 - 100
        let a_star = 500.0 * (fx - fy); // roughly -128 to 127
        let b_star = 200.0 * (fy - fz); // roughly -128 to 127

        // Scale to u8: L -> 0-255, a/b -> offset by 128
        out[i * 3] = clamp_u8((l_star * 255.0 / 100.0).round());
        out[i * 3 + 1] = clamp_u8((a_star + 128.0).round());
        out[i * 3 + 2] = clamp_u8((b_star + 128.0).round());
    }

    build_rgb_image(out, w, h)
}

/// CIE L*a*b* -> RGB
pub fn lab_to_rgb(image: &HImage) -> HResult<HImage> {
    let (w, h, lab) = ensure_3ch(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let l_star = lab[i * 3] as f32 * 100.0 / 255.0;
        let a_star = lab[i * 3 + 1] as f32 - 128.0;
        let b_star = lab[i * 3 + 2] as f32 - 128.0;

        // Lab -> XYZ
        let fy = (l_star + 16.0) / 116.0;
        let fx = a_star / 500.0 + fy;
        let fz = fy - b_star / 200.0;

        let x = D65_X * lab_f_inv(fx);
        let y = D65_Y * lab_f_inv(fy);
        let z = D65_Z * lab_f_inv(fz);

        // XYZ -> linear RGB
        let r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
        let g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
        let b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

        // linear -> sRGB
        let r = linear_to_srgb(r_lin.clamp(0.0, 1.0));
        let g = linear_to_srgb(g_lin.clamp(0.0, 1.0));
        let b = linear_to_srgb(b_lin.clamp(0.0, 1.0));

        out[i * 3] = clamp_u8((r * 255.0).round());
        out[i * 3 + 1] = clamp_u8((g * 255.0).round());
        out[i * 3 + 2] = clamp_u8((b * 255.0).round());
    }

    build_rgb_image(out, w, h)
}

// ============================================================================
// RGB <-> YUV (BT.601, offset to unsigned)
// ============================================================================

/// RGB -> YUV (BT.601)
pub fn rgb_to_yuv(image: &HImage) -> HResult<HImage> {
    let (w, h, rgb) = ensure_rgb_input(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;

        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let u = -0.169 * r - 0.331 * g + 0.500 * b + 128.0;
        let v = 0.500 * r - 0.419 * g - 0.081 * b + 128.0;

        out[i * 3] = clamp_u8(y.round());
        out[i * 3 + 1] = clamp_u8(u.round());
        out[i * 3 + 2] = clamp_u8(v.round());
    }

    build_rgb_image(out, w, h)
}

/// YUV -> RGB (BT.601)
pub fn yuv_to_rgb(image: &HImage) -> HResult<HImage> {
    let (w, h, yuv) = ensure_3ch(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let y = yuv[i * 3] as f32;
        let u = yuv[i * 3 + 1] as f32 - 128.0;
        let v = yuv[i * 3 + 2] as f32 - 128.0;

        let r = y + 1.402 * v;
        let g = y - 0.344 * u - 0.714 * v;
        let b = y + 1.772 * u;

        out[i * 3] = clamp_u8(r.round());
        out[i * 3 + 1] = clamp_u8(g.round());
        out[i * 3 + 2] = clamp_u8(b.round());
    }

    build_rgb_image(out, w, h)
}

// ============================================================================
// RGB <-> YCrCb
// ============================================================================

/// RGB -> YCrCb
pub fn rgb_to_ycrcb(image: &HImage) -> HResult<HImage> {
    let (w, h, rgb) = ensure_rgb_input(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let r = rgb[i * 3] as f32;
        let g = rgb[i * 3 + 1] as f32;
        let b = rgb[i * 3 + 2] as f32;

        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cr = (r - y) * 0.713 + 128.0;
        let cb = (b - y) * 0.564 + 128.0;

        out[i * 3] = clamp_u8(y.round());
        out[i * 3 + 1] = clamp_u8(cr.round());
        out[i * 3 + 2] = clamp_u8(cb.round());
    }

    build_rgb_image(out, w, h)
}

/// YCrCb -> RGB
pub fn ycrcb_to_rgb(image: &HImage) -> HResult<HImage> {
    let (w, h, ycrcb) = ensure_3ch(image)?;
    let n = w as usize * h as usize;
    let mut out = vec![0u8; n * 3];

    for i in 0..n {
        let y = ycrcb[i * 3] as f32;
        let cr = ycrcb[i * 3 + 1] as f32 - 128.0;
        let cb = ycrcb[i * 3 + 2] as f32 - 128.0;

        let r = y + 1.403 * cr;
        let g = y - 0.714 * cr - 0.344 * cb;
        let b = y + 1.773 * cb;

        out[i * 3] = clamp_u8(r.round());
        out[i * 3 + 1] = clamp_u8(g.round());
        out[i * 3 + 2] = clamp_u8(b.round());
    }

    build_rgb_image(out, w, h)
}

// ============================================================================
// Channel decompose / compose
// ============================================================================

/// 将 3 通道图像分解为 3 个 Mono8 图像
pub fn decompose3(image: &HImage) -> HResult<(HImage, HImage, HImage)> {
    let (w, h, data) = ensure_3ch(image)?;
    let n = w as usize * h as usize;

    let mut ch1 = vec![0u8; n];
    let mut ch2 = vec![0u8; n];
    let mut ch3 = vec![0u8; n];

    for i in 0..n {
        ch1[i] = data[i * 3];
        ch2[i] = data[i * 3 + 1];
        ch3[i] = data[i * 3 + 2];
    }

    let stride = w;
    unsafe {
        Ok((
            HImage::from_raw_vec(ch1, w, h, stride, PixelFormat::Mono8),
            HImage::from_raw_vec(ch2, w, h, stride, PixelFormat::Mono8),
            HImage::from_raw_vec(ch3, w, h, stride, PixelFormat::Mono8),
        ))
    }
}

/// 将 3 个 Mono8 图像合成为一个指定格式的 3 通道图像
pub fn compose3(
    ch1: &HImage,
    ch2: &HImage,
    ch3: &HImage,
    format: PixelFormat,
) -> HResult<HImage> {
    // Validate all inputs are Mono8
    for (idx, ch) in [ch1, ch2, ch3].iter().enumerate() {
        if ch.format() != PixelFormat::Mono8 {
            return Err(HalconError::PixelFormatMismatch {
                expected: PixelFormat::Mono8,
                actual: ch.format(),
            });
        }
        if idx > 0 && (ch.width() != ch1.width() || ch.height() != ch1.height()) {
            return Err(HalconError::InvalidParameter(format!(
                "通道 {} 尺寸 ({}x{}) 与通道 0 尺寸 ({}x{}) 不匹配",
                idx,
                ch.width(),
                ch.height(),
                ch1.width(),
                ch1.height()
            )));
        }
    }

    // Validate output format is 3-channel
    if format.channels() != 3 {
        return Err(HalconError::InvalidParameter(format!(
            "输出格式 {format:?} 不是 3 通道格式"
        )));
    }

    let w = ch1.width();
    let h = ch1.height();
    let n = w as usize * h as usize;

    let d1 = compact_data(ch1);
    let d2 = compact_data(ch2);
    let d3 = compact_data(ch3);

    let mut data = vec![0u8; n * 3];
    for i in 0..n {
        data[i * 3] = d1[i];
        data[i * 3 + 1] = d2[i];
        data[i * 3 + 2] = d3[i];
    }

    let stride = w * 3;
    unsafe { Ok(HImage::from_raw_vec(data, w, h, stride, format)) }
}

/// 返回图像的通道数
pub fn count_channels(image: &HImage) -> u32 {
    image.format().channels()
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

fn clamp_u8(v: f32) -> u8 {
    v.clamp(0.0, 255.0) as u8
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: create an Rgb24 image from a flat pixel array (each pixel = 3 bytes).
    fn make_rgb(w: u32, h: u32, pixels: &[u8]) -> HImage {
        assert_eq!(pixels.len(), (w * h * 3) as usize);
        let stride = w * 3;
        unsafe { HImage::from_raw_vec(pixels.to_vec(), w, h, stride, PixelFormat::Rgb24) }
    }

    fn make_mono(w: u32, h: u32, pixels: &[u8]) -> HImage {
        assert_eq!(pixels.len(), (w * h) as usize);
        unsafe { HImage::from_raw_vec(pixels.to_vec(), w, h, w, PixelFormat::Mono8) }
    }

    /// Check that two images have the same dimensions and pixel values within tolerance.
    fn assert_images_close(a: &HImage, b: &HImage, tolerance: u8) {
        assert_eq!(a.width(), b.width());
        assert_eq!(a.height(), b.height());
        assert_eq!(a.format(), b.format());
        let ad = a.data();
        let bd = b.data();
        for (i, (&av, &bv)) in ad.iter().zip(bd.iter()).enumerate() {
            let diff = (av as i16 - bv as i16).unsigned_abs() as u8;
            assert!(
                diff <= tolerance,
                "pixel byte {} differs: {} vs {} (diff={}, tol={})",
                i,
                av,
                bv,
                diff,
                tolerance
            );
        }
    }

    // --- RGB <-> Gray roundtrip ---

    #[test]
    fn test_rgb_gray_roundtrip() {
        let img = make_rgb(2, 2, &[100, 150, 200, 50, 100, 150, 200, 100, 50, 0, 0, 0]);
        let gray = rgb_to_gray(&img).unwrap();
        assert_eq!(gray.format(), PixelFormat::Mono8);
        let back = gray_to_rgb(&gray).unwrap();
        // Gray -> RGB gives identical channels, so roundtrip is lossy but gray values preserved
        let gray2 = rgb_to_gray(&back).unwrap();
        assert_images_close(&gray, &gray2, 1);
    }

    // --- BGR <-> RGB ---

    #[test]
    fn test_bgr_rgb_roundtrip() {
        let img = make_rgb(2, 1, &[10, 20, 30, 40, 50, 60]);
        let bgr = rgb_to_bgr(&img).unwrap();
        assert_eq!(bgr.format(), PixelFormat::Bgr24);
        // Verify channel swap
        assert_eq!(bgr.data()[0], 30); // B
        assert_eq!(bgr.data()[1], 20); // G
        assert_eq!(bgr.data()[2], 10); // R

        let back = bgr_to_rgb(&bgr).unwrap();
        assert_eq!(back.format(), PixelFormat::Rgb24);
        assert_images_close(&img, &back, 0);
    }

    // --- RGB <-> HSV ---

    #[test]
    fn test_hsv_roundtrip() {
        let img = make_rgb(
            3,
            2,
            &[
                255, 0, 0, // pure red
                0, 255, 0, // pure green
                0, 0, 255, // pure blue
                128, 128, 128, // gray
                255, 255, 255, // white
                0, 0, 0, // black
            ],
        );
        let hsv = rgb_to_hsv(&img).unwrap();
        let back = hsv_to_rgb(&hsv).unwrap();
        assert_images_close(&img, &back, 2);
    }

    #[test]
    fn test_hsv_known_values() {
        // Pure red: H=0, S=255, V=255
        let img = make_rgb(1, 1, &[255, 0, 0]);
        let hsv = rgb_to_hsv(&img).unwrap();
        let d = hsv.data();
        assert_eq!(d[0], 0); // H
        assert_eq!(d[1], 255); // S
        assert_eq!(d[2], 255); // V

        // Pure black: H=0, S=0, V=0
        let img = make_rgb(1, 1, &[0, 0, 0]);
        let hsv = rgb_to_hsv(&img).unwrap();
        let d = hsv.data();
        assert_eq!(d[0], 0);
        assert_eq!(d[1], 0);
        assert_eq!(d[2], 0);

        // Pure white: H=0, S=0, V=255
        let img = make_rgb(1, 1, &[255, 255, 255]);
        let hsv = rgb_to_hsv(&img).unwrap();
        let d = hsv.data();
        assert_eq!(d[0], 0);
        assert_eq!(d[1], 0);
        assert_eq!(d[2], 255);
    }

    // --- RGB <-> HSL ---

    #[test]
    fn test_hsl_roundtrip() {
        let img = make_rgb(
            3,
            1,
            &[
                200, 100, 50, // warm color
                50, 200, 100, // green-ish
                100, 50, 200, // purple-ish
            ],
        );
        let hsl = rgb_to_hsl(&img).unwrap();
        let back = hsl_to_rgb(&hsl).unwrap();
        assert_images_close(&img, &back, 3);
    }

    // --- RGB <-> Lab ---

    #[test]
    fn test_lab_roundtrip() {
        let img = make_rgb(
            2,
            2,
            &[
                255, 0, 0, // red
                0, 255, 0, // green
                0, 0, 255, // blue
                128, 128, 128, // gray
            ],
        );
        let lab = rgb_to_lab(&img).unwrap();
        let back = lab_to_rgb(&lab).unwrap();
        // Lab roundtrip has higher error due to gamma correction and u8 quantization at each step
        assert_images_close(&img, &back, 8);
    }

    #[test]
    fn test_lab_black_white() {
        // Black: L=0
        let img = make_rgb(1, 1, &[0, 0, 0]);
        let lab = rgb_to_lab(&img).unwrap();
        let d = lab.data();
        assert_eq!(d[0], 0); // L ~ 0
        assert!((d[1] as i16 - 128).unsigned_abs() <= 1); // a ~ 128
        assert!((d[2] as i16 - 128).unsigned_abs() <= 1); // b ~ 128

        // White: L=255
        let img = make_rgb(1, 1, &[255, 255, 255]);
        let lab = rgb_to_lab(&img).unwrap();
        let d = lab.data();
        assert!(d[0] >= 252); // L ~ 255
    }

    // --- RGB <-> YUV ---

    #[test]
    fn test_yuv_roundtrip() {
        let img = make_rgb(
            2,
            2,
            &[
                100, 150, 200, 50, 100, 150, 200, 100, 50, 128, 128, 128,
            ],
        );
        let yuv = rgb_to_yuv(&img).unwrap();
        let back = yuv_to_rgb(&yuv).unwrap();
        assert_images_close(&img, &back, 2);
    }

    // --- RGB <-> YCrCb ---

    #[test]
    fn test_ycrcb_roundtrip() {
        let img = make_rgb(
            2,
            2,
            &[
                100, 150, 200, 50, 100, 150, 200, 100, 50, 128, 128, 128,
            ],
        );
        let ycrcb = rgb_to_ycrcb(&img).unwrap();
        let back = ycrcb_to_rgb(&ycrcb).unwrap();
        assert_images_close(&img, &back, 2);
    }

    // --- Decompose / Compose ---

    #[test]
    fn test_decompose_compose_roundtrip() {
        let img = make_rgb(2, 2, &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
        let (ch1, ch2, ch3) = decompose3(&img).unwrap();

        assert_eq!(ch1.format(), PixelFormat::Mono8);
        assert_eq!(ch1.data()[0], 10);
        assert_eq!(ch2.data()[0], 20);
        assert_eq!(ch3.data()[0], 30);

        let back = compose3(&ch1, &ch2, &ch3, PixelFormat::Rgb24).unwrap();
        assert_images_close(&img, &back, 0);
    }

    #[test]
    fn test_decompose_requires_3ch() {
        let mono = make_mono(2, 2, &[10, 20, 30, 40]);
        assert!(decompose3(&mono).is_err());
    }

    #[test]
    fn test_compose_requires_mono8() {
        let rgb = make_rgb(1, 1, &[10, 20, 30]);
        let mono = make_mono(1, 1, &[10]);
        assert!(compose3(&rgb, &mono, &mono, PixelFormat::Rgb24).is_err());
    }

    #[test]
    fn test_compose_requires_same_size() {
        let ch1 = make_mono(2, 2, &[0; 4]);
        let ch2 = make_mono(2, 2, &[0; 4]);
        let ch3 = make_mono(3, 2, &[0; 6]);
        assert!(compose3(&ch1, &ch2, &ch3, PixelFormat::Rgb24).is_err());
    }

    // --- count_channels ---

    #[test]
    fn test_count_channels() {
        let rgb = make_rgb(1, 1, &[0, 0, 0]);
        assert_eq!(count_channels(&rgb), 3);
        let mono = make_mono(1, 1, &[0]);
        assert_eq!(count_channels(&mono), 1);
    }

    // --- Input validation: accept Bgr24 for rgb_to_* ---

    #[test]
    fn test_bgr_input_accepted() {
        let bgr_data = vec![30u8, 20, 10]; // BGR order
        let bgr = unsafe {
            HImage::from_raw_vec(bgr_data, 1, 1, 3, PixelFormat::Bgr24)
        };
        // rgb_to_hsv should accept Bgr24 and auto-convert
        let hsv = rgb_to_hsv(&bgr).unwrap();
        // Verify it treated as RGB(10,20,30)
        let rgb_ref = make_rgb(1, 1, &[10, 20, 30]);
        let hsv_ref = rgb_to_hsv(&rgb_ref).unwrap();
        assert_images_close(&hsv, &hsv_ref, 0);
    }
}
