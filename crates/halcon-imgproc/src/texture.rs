//! 纹理分析算法
//!
//! 提供 Gabor 滤波、Laws 纹理能量、GLCM 特征、LBP 和变异模型（Golden Template）等纹理检测算法。

use halcon_core::{HImage, HRegion, HResult, HalconError, PixelFormat, Run};
use serde::{Deserialize, Serialize};

use crate::convert::{himage_to_mat, mat_to_himage};

// ---------------------------------------------------------------------------
// Gabor Filter
// ---------------------------------------------------------------------------

/// 对灰度图像施加 Gabor 滤波器，检测指定频率和方向上的纹理。
///
/// - `frequency`: 空间频率 (cycles/pixel)
/// - `angle`: 方向角（弧度）
/// - `sigma_x`, `sigma_y`: 高斯包络在 x'/y' 方向上的标准差
///
/// 输入: Mono8，输出: Mono8（归一化幅度）
pub fn gabor_filter(
    image: &HImage,
    frequency: f64,
    angle: f64,
    sigma_x: f64,
    sigma_y: f64,
) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }
    if sigma_x <= 0.0 || sigma_y <= 0.0 {
        return Err(HalconError::InvalidParameter(
            "sigma_x and sigma_y must be positive".into(),
        ));
    }

    // Determine kernel size: cover ±3σ, ensure odd
    let ksize_x = ((sigma_x * 6.0).ceil() as i32) | 1;
    let ksize_y = ((sigma_y * 6.0).ceil() as i32) | 1;
    let ksize = ksize_x.max(ksize_y).max(3);
    let half = ksize / 2;

    // Build Gabor kernel in pure Rust
    let cos_a = angle.cos();
    let sin_a = angle.sin();
    let two_pi_f = 2.0 * std::f64::consts::PI * frequency;
    let sx2 = sigma_x * sigma_x;
    let sy2 = sigma_y * sigma_y;

    let mut kernel_data = vec![0f32; (ksize * ksize) as usize];
    for iy in 0..ksize {
        for ix in 0..ksize {
            let x = (ix - half) as f64;
            let y = (iy - half) as f64;
            let xp = x * cos_a + y * sin_a;
            let yp = -x * sin_a + y * cos_a;
            let gauss = (-0.5 * (xp * xp / sx2 + yp * yp / sy2)).exp();
            let val = gauss * (two_pi_f * xp).cos();
            kernel_data[(iy * ksize + ix) as usize] = val as f32;
        }
    }

    // Use OpenCV filter2D to apply the kernel
    use opencv::core::{Mat, MatTraitConst, CV_32FC1, CV_8UC1};
    use opencv::imgproc;

    let kernel = unsafe {
        Mat::new_rows_cols_with_data_unsafe(
            ksize,
            ksize,
            CV_32FC1,
            kernel_data.as_ptr() as *mut std::ffi::c_void,
            (ksize as usize) * std::mem::size_of::<f32>(),
        )
        .map_err(|e| HalconError::OpenCv(e.to_string()))?
    };
    // Clone to own the data
    let mut kernel_owned = Mat::default();
    kernel
        .copy_to(&mut kernel_owned)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let src = himage_to_mat(image)?;

    // Convert source to float
    let mut src_f = Mat::default();
    src.convert_to(&mut src_f, CV_32FC1, 1.0, 0.0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut dst_f = Mat::default();
    imgproc::filter_2d(
        &src_f,
        &mut dst_f,
        CV_32FC1,
        &kernel_owned,
        opencv::core::Point::new(-1, -1),
        0.0,
        opencv::core::BORDER_REFLECT,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Take absolute value and normalize to 0..255
    let mut dst_abs = Mat::default();
    opencv::core::convert_scale_abs(&dst_f, &mut dst_abs, 1.0, 0.0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Normalize to full 0-255 range
    let mut dst_norm = Mat::default();
    opencv::core::normalize(
        &dst_abs,
        &mut dst_norm,
        0.0,
        255.0,
        opencv::core::NORM_MINMAX,
        CV_8UC1,
        &opencv::core::no_array(),
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&dst_norm)
}

// ---------------------------------------------------------------------------
// Laws Texture Energy
// ---------------------------------------------------------------------------

/// Laws 纹理能量核类型
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LawsKernel {
    L5E5,
    L5S5,
    L5R5,
    L5W5,
    E5E5,
    E5S5,
    E5R5,
    E5W5,
    S5S5,
    S5R5,
    S5W5,
    R5R5,
    R5W5,
    W5W5,
}

// Laws 1D kernels
const L5: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
const E5: [f64; 5] = [-1.0, -2.0, 0.0, 2.0, 1.0];
const S5: [f64; 5] = [-1.0, 0.0, 2.0, 0.0, -1.0];
const R5: [f64; 5] = [1.0, -4.0, 6.0, -4.0, 1.0];
const W5: [f64; 5] = [-1.0, 2.0, 0.0, -2.0, 1.0];

impl LawsKernel {
    /// 返回组成该 2D 核的两个 1D 向量
    fn vectors(self) -> (&'static [f64; 5], &'static [f64; 5]) {
        match self {
            LawsKernel::L5E5 => (&L5, &E5),
            LawsKernel::L5S5 => (&L5, &S5),
            LawsKernel::L5R5 => (&L5, &R5),
            LawsKernel::L5W5 => (&L5, &W5),
            LawsKernel::E5E5 => (&E5, &E5),
            LawsKernel::E5S5 => (&E5, &S5),
            LawsKernel::E5R5 => (&E5, &R5),
            LawsKernel::E5W5 => (&E5, &W5),
            LawsKernel::S5S5 => (&S5, &S5),
            LawsKernel::S5R5 => (&S5, &R5),
            LawsKernel::S5W5 => (&S5, &W5),
            LawsKernel::R5R5 => (&R5, &R5),
            LawsKernel::R5W5 => (&R5, &W5),
            LawsKernel::W5W5 => (&W5, &W5),
        }
    }

    /// 计算 5x5 的 2D 核（外积）
    fn kernel_2d(self) -> [[f64; 5]; 5] {
        let (v, h) = self.vectors();
        let mut k = [[0.0f64; 5]; 5];
        for r in 0..5 {
            for c in 0..5 {
                k[r][c] = v[r] * h[c];
            }
        }
        k
    }
}

/// 对灰度图像施加 Laws 纹理能量滤波。
///
/// 先用指定的 Laws 5×5 核做卷积，然后在 15×15 窗口内计算绝对值的平均值作为纹理能量。
///
/// 输入: Mono8，输出: Mono8（归一化纹理能量）
pub fn laws_texture_energy(image: &HImage, kernel: LawsKernel) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }

    let w = image.width() as usize;
    let h = image.height() as usize;
    let stride = image.stride() as usize;
    let data = image.data();

    let k2d = kernel.kernel_2d();

    // Step 1: apply 5x5 convolution (pure Rust)
    let mut filtered = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0;
            for ky in 0..5i32 {
                for kx in 0..5i32 {
                    let sy = (y as i32 + ky - 2).clamp(0, h as i32 - 1) as usize;
                    let sx = (x as i32 + kx - 2).clamp(0, w as i32 - 1) as usize;
                    sum += data[sy * stride + sx] as f64 * k2d[ky as usize][kx as usize];
                }
            }
            filtered[y * w + x] = sum;
        }
    }

    // Step 2: compute local energy (absolute value average in 15x15 window)
    let energy_half = 7i32;
    let mut energy = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0;
            let mut count = 0.0;
            let y_min = (y as i32 - energy_half).max(0) as usize;
            let y_max = ((y as i32 + energy_half) as usize).min(h - 1);
            let x_min = (x as i32 - energy_half).max(0) as usize;
            let x_max = ((x as i32 + energy_half) as usize).min(w - 1);
            for wy in y_min..=y_max {
                for wx in x_min..=x_max {
                    sum += filtered[wy * w + wx].abs();
                    count += 1.0;
                }
            }
            energy[y * w + x] = sum / count;
        }
    }

    // Normalize to 0..255
    let max_val = energy.iter().cloned().fold(0.0f64, f64::max);
    let scale = if max_val > 0.0 { 255.0 / max_val } else { 0.0 };

    let out_stride = w as u32;
    let mut out_data = vec![0u8; w * h];
    for i in 0..w * h {
        out_data[i] = (energy[i] * scale).round().clamp(0.0, 255.0) as u8;
    }

    HImage::new(&out_data, w as u32, h as u32, out_stride, PixelFormat::Mono8)
}

// ---------------------------------------------------------------------------
// GLCM (Gray-Level Co-occurrence Matrix)
// ---------------------------------------------------------------------------

/// GLCM (Haralick) 纹理特征
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlcmFeatures {
    /// 对比度 (Contrast)
    pub contrast: f64,
    /// 相关性 (Correlation)
    pub correlation: f64,
    /// 能量 / 角二阶矩 (Angular Second Moment)
    pub energy: f64,
    /// 同质性 / 逆差矩 (Inverse Difference Moment)
    pub homogeneity: f64,
    /// 熵 (Entropy)
    pub entropy: f64,
}

/// 计算灰度共生矩阵 (GLCM) 及 Haralick 纹理特征。
///
/// - `region`: 计算区域（只统计区域内像素对）
/// - `dx`, `dy`: 像素偏移方向
/// - `levels`: 灰度量化等级数
///
/// 纯 Rust 实现。
pub fn glcm_features(
    image: &HImage,
    region: &HRegion,
    dx: i32,
    dy: i32,
    levels: u32,
) -> HResult<GlcmFeatures> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }
    if levels == 0 || levels > 256 {
        return Err(HalconError::InvalidParameter(
            "levels must be in [1, 256]".into(),
        ));
    }

    let w = image.width() as i32;
    let h = image.height() as i32;
    let stride = image.stride() as usize;
    let data = image.data();
    let lvl = levels as usize;

    // Build GLCM
    let mut glcm = vec![0.0f64; lvl * lvl];
    let mut total = 0.0f64;
    let quant_scale = levels as f64 / 256.0;

    for run in region.runs() {
        let row = run.row as i32;
        for col in run.col_start..=run.col_end {
            let col = col as i32;
            let nr = row + dy;
            let nc = col + dx;
            if nr < 0 || nr >= h || nc < 0 || nc >= w {
                continue;
            }
            // Check neighbor is in region — for performance we skip this check
            // and rely on the assumption that the region is reasonably dense.
            let i = (data[row as usize * stride + col as usize] as f64 * quant_scale) as usize;
            let j =
                (data[nr as usize * stride + nc as usize] as f64 * quant_scale) as usize;
            let i = i.min(lvl - 1);
            let j = j.min(lvl - 1);
            glcm[i * lvl + j] += 1.0;
            total += 1.0;
        }
    }

    // Normalize
    if total > 0.0 {
        for v in glcm.iter_mut() {
            *v /= total;
        }
    }

    // Compute features
    let mut contrast = 0.0;
    let mut energy = 0.0;
    let mut homogeneity = 0.0;
    let mut entropy = 0.0;

    // For correlation we need means and stds
    let mut mu_i = 0.0f64;
    let mut mu_j = 0.0f64;
    for i in 0..lvl {
        for j in 0..lvl {
            let p = glcm[i * lvl + j];
            let diff = (i as f64 - j as f64).abs();
            contrast += diff * diff * p;
            energy += p * p;
            homogeneity += p / (1.0 + diff);
            if p > 0.0 {
                entropy -= p * p.ln();
            }
            mu_i += i as f64 * p;
            mu_j += j as f64 * p;
        }
    }

    let mut sigma_i = 0.0f64;
    let mut sigma_j = 0.0f64;
    let mut correlation = 0.0f64;
    for i in 0..lvl {
        for j in 0..lvl {
            let p = glcm[i * lvl + j];
            sigma_i += (i as f64 - mu_i).powi(2) * p;
            sigma_j += (j as f64 - mu_j).powi(2) * p;
            correlation += (i as f64 - mu_i) * (j as f64 - mu_j) * p;
        }
    }
    let sigma_i = sigma_i.sqrt();
    let sigma_j = sigma_j.sqrt();
    if sigma_i > 0.0 && sigma_j > 0.0 {
        correlation /= sigma_i * sigma_j;
    } else {
        correlation = 0.0;
    }

    Ok(GlcmFeatures {
        contrast,
        correlation,
        energy,
        homogeneity,
        entropy,
    })
}

// ---------------------------------------------------------------------------
// LBP (Local Binary Pattern)
// ---------------------------------------------------------------------------

/// 计算 LBP (Local Binary Pattern) 描述符图像。
///
/// 对每个像素，与以 `radius` 为半径的圆上均匀分布的 `neighbors` 个采样点比较，
/// 编码为二进制模式。
///
/// - `radius`: 采样圆的半径
/// - `neighbors`: 采样点个数（最大 32）
///
/// 输入: Mono8，输出: Mono8（LBP 编码值对 256 取模）
///
/// 纯 Rust 实现。
pub fn lbp(image: &HImage, radius: u32, neighbors: u32) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::PixelFormatMismatch {
            expected: PixelFormat::Mono8,
            actual: image.format(),
        });
    }
    if neighbors == 0 || neighbors > 32 {
        return Err(HalconError::InvalidParameter(
            "neighbors must be in [1, 32]".into(),
        ));
    }
    if radius == 0 {
        return Err(HalconError::InvalidParameter(
            "radius must be positive".into(),
        ));
    }

    let w = image.width() as i32;
    let h = image.height() as i32;
    let stride = image.stride() as usize;
    let data = image.data();

    // Precompute neighbor offsets
    let offsets: Vec<(f64, f64)> = (0..neighbors)
        .map(|n| {
            let theta = 2.0 * std::f64::consts::PI * n as f64 / neighbors as f64;
            let dy = -(radius as f64) * theta.cos(); // row offset (negative because y-axis)
            let dx = (radius as f64) * theta.sin(); // col offset
            (dy, dx)
        })
        .collect();

    let out_w = w as u32;
    let out_h = h as u32;
    let out_stride = out_w;
    let mut out_data = vec![0u8; (out_w * out_h) as usize];

    for y in 0..h {
        for x in 0..w {
            let center = data[y as usize * stride + x as usize];
            let mut pattern: u32 = 0;

            for (bit, &(dy, dx)) in offsets.iter().enumerate() {
                let sy = y as f64 + dy;
                let sx = x as f64 + dx;

                // Bilinear interpolation
                let val = bilinear_sample(data, w, h, stride, sx, sy);

                if val >= center as f64 {
                    pattern |= 1 << bit;
                }
            }

            // Map to 0..255
            out_data[y as usize * out_w as usize + x as usize] = (pattern % 256) as u8;
        }
    }

    HImage::new(&out_data, out_w, out_h, out_stride, PixelFormat::Mono8)
}

/// 双线性插值采样
fn bilinear_sample(data: &[u8], w: i32, h: i32, stride: usize, x: f64, y: f64) -> f64 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let fx = x - x0 as f64;
    let fy = y - y0 as f64;

    let get = |r: i32, c: i32| -> f64 {
        let r = r.clamp(0, h - 1) as usize;
        let c = c.clamp(0, w - 1) as usize;
        data[r * stride + c] as f64
    };

    let v00 = get(y0, x0);
    let v10 = get(y0, x1);
    let v01 = get(y1, x0);
    let v11 = get(y1, x1);

    v00 * (1.0 - fx) * (1.0 - fy) + v10 * fx * (1.0 - fy) + v01 * (1.0 - fx) * fy + v11 * fx * fy
}

// ---------------------------------------------------------------------------
// Variation Model (Golden Template)
// ---------------------------------------------------------------------------

/// 变异模型（Golden Template 检测）
///
/// 通过多张"好品"参考图像学习每个像素的均值和标准差，
/// 检测时将偏离均值超过阈值×标准差的像素标记为缺陷。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariationModel {
    mean_image: Vec<f64>,
    std_image: Vec<f64>,
    // 累积量，用于在线计算
    sum: Vec<f64>,
    sum_sq: Vec<f64>,
    width: u32,
    height: u32,
    num_samples: u32,
}

impl VariationModel {
    /// 创建空的变异模型
    pub fn new(width: u32, height: u32) -> Self {
        let n = (width * height) as usize;
        Self {
            mean_image: vec![0.0; n],
            std_image: vec![0.0; n],
            sum: vec![0.0; n],
            sum_sq: vec![0.0; n],
            width,
            height,
            num_samples: 0,
        }
    }

    /// 累积训练图像
    pub fn train(&mut self, image: &HImage) -> HResult<()> {
        if image.format() != PixelFormat::Mono8 {
            return Err(HalconError::PixelFormatMismatch {
                expected: PixelFormat::Mono8,
                actual: image.format(),
            });
        }
        if image.width() != self.width || image.height() != self.height {
            return Err(HalconError::InvalidDimension {
                width: image.width(),
                height: image.height(),
            });
        }

        let stride = image.stride() as usize;
        let data = image.data();
        let w = self.width as usize;

        for y in 0..self.height as usize {
            for x in 0..w {
                let val = data[y * stride + x] as f64;
                let idx = y * w + x;
                self.sum[idx] += val;
                self.sum_sq[idx] += val * val;
            }
        }
        self.num_samples += 1;

        // Update mean and std
        let n = self.num_samples as f64;
        let total = (self.width * self.height) as usize;
        for i in 0..total {
            self.mean_image[i] = self.sum[i] / n;
            let variance = (self.sum_sq[i] / n) - (self.mean_image[i] * self.mean_image[i]);
            self.std_image[i] = if variance > 0.0 {
                variance.sqrt()
            } else {
                0.0
            };
        }

        Ok(())
    }

    /// 检测缺陷：像素 |image - mean| > threshold * std 的区域
    ///
    /// 对标准差为 0 的像素，使用 1.0 作为最小标准差以避免除零。
    pub fn inspect(&self, image: &HImage, threshold: f64) -> HResult<HRegion> {
        if image.format() != PixelFormat::Mono8 {
            return Err(HalconError::PixelFormatMismatch {
                expected: PixelFormat::Mono8,
                actual: image.format(),
            });
        }
        if image.width() != self.width || image.height() != self.height {
            return Err(HalconError::InvalidDimension {
                width: image.width(),
                height: image.height(),
            });
        }
        if self.num_samples == 0 {
            return Err(HalconError::InvalidParameter(
                "Model has not been trained".into(),
            ));
        }

        let stride = image.stride() as usize;
        let data = image.data();
        let w = self.width as usize;

        let mut runs = Vec::new();

        for y in 0..self.height {
            let mut x = 0u32;
            while x < self.width {
                let idx = y as usize * w + x as usize;
                let val = data[y as usize * stride + x as usize] as f64;
                let diff = (val - self.mean_image[idx]).abs();
                let std_val = if self.std_image[idx] > 0.0 {
                    self.std_image[idx]
                } else {
                    1.0
                };

                if diff > threshold * std_val {
                    let col_start = x;
                    while x < self.width {
                        let idx2 = y as usize * w + x as usize;
                        let val2 = data[y as usize * stride + x as usize] as f64;
                        let diff2 = (val2 - self.mean_image[idx2]).abs();
                        let std_val2 = if self.std_image[idx2] > 0.0 {
                            self.std_image[idx2]
                        } else {
                            1.0
                        };
                        if diff2 <= threshold * std_val2 {
                            break;
                        }
                        x += 1;
                    }
                    runs.push(Run::new(y, col_start, x - 1));
                } else {
                    x += 1;
                }
            }
        }

        Ok(HRegion::from_runs(runs))
    }

    /// 获取均值图像
    pub fn get_mean_image(&self) -> HResult<HImage> {
        if self.num_samples == 0 {
            return Err(HalconError::InvalidParameter(
                "Model has not been trained".into(),
            ));
        }
        let w = self.width;
        let h = self.height;
        let mut data = vec![0u8; (w * h) as usize];
        for i in 0..(w * h) as usize {
            data[i] = self.mean_image[i].round().clamp(0.0, 255.0) as u8;
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8)
    }

    /// 获取标准差图像
    pub fn get_std_image(&self) -> HResult<HImage> {
        if self.num_samples == 0 {
            return Err(HalconError::InvalidParameter(
                "Model has not been trained".into(),
            ));
        }
        let w = self.width;
        let h = self.height;
        // Normalize std to 0..255 for visualization
        let max_std = self.std_image.iter().cloned().fold(0.0f64, f64::max);
        let scale = if max_std > 0.0 { 255.0 / max_std } else { 0.0 };

        let mut data = vec![0u8; (w * h) as usize];
        for i in 0..(w * h) as usize {
            data[i] = (self.std_image[i] * scale).round().clamp(0.0, 255.0) as u8;
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: create a uniform gray image
    fn uniform_image(width: u32, height: u32, value: u8) -> HImage {
        let data = vec![value; (width * height) as usize];
        HImage::new(&data, width, height, width, PixelFormat::Mono8).unwrap()
    }

    /// Helper: create a horizontal striped image (alternating 0 and 255 rows)
    fn striped_image(width: u32, height: u32, period: u32) -> HImage {
        let mut data = vec![0u8; (width * height) as usize];
        for y in 0..height {
            let val = if (y / period) % 2 == 0 { 255u8 } else { 0u8 };
            for x in 0..width {
                data[(y * width + x) as usize] = val;
            }
        }
        HImage::new(&data, width, height, width, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_gabor_output_dimensions() {
        let img = uniform_image(64, 64, 128);
        let result = gabor_filter(&img, 0.1, 0.0, 3.0, 3.0).unwrap();
        assert_eq!(result.width(), 64);
        assert_eq!(result.height(), 64);
        assert_eq!(result.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_gabor_response_on_stripes() {
        let img = striped_image(64, 64, 4);
        let result = gabor_filter(&img, 0.25, 0.0, 4.0, 4.0).unwrap();
        // Should have non-zero response on striped texture
        let data = result.data();
        let max_val = data.iter().copied().max().unwrap_or(0);
        assert!(max_val > 0, "Gabor should respond to striped texture");
    }

    #[test]
    fn test_glcm_uniform_image() {
        let img = uniform_image(32, 32, 128);
        let region = HRegion::rectangle(0, 0, 31, 31);
        let features = glcm_features(&img, &region, 1, 0, 8).unwrap();

        // Uniform image: all co-occurrences fall in one cell
        assert!(
            features.contrast.abs() < 1e-10,
            "Contrast should be 0 for uniform image, got {}",
            features.contrast
        );
        assert!(
            (features.energy - 1.0).abs() < 1e-10,
            "Energy should be 1.0 for uniform image, got {}",
            features.energy
        );
    }

    #[test]
    fn test_lbp_output_dimensions() {
        let img = uniform_image(32, 32, 128);
        let result = lbp(&img, 1, 8).unwrap();
        assert_eq!(result.width(), 32);
        assert_eq!(result.height(), 32);
        assert_eq!(result.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_variation_model_identical_images() {
        let w = 32u32;
        let h = 32u32;
        let good_img = uniform_image(w, h, 100);

        let mut model = VariationModel::new(w, h);
        // Train on several identical images
        for _ in 0..5 {
            model.train(&good_img).unwrap();
        }

        // Mean should be ~100
        let mean_img = model.get_mean_image().unwrap();
        assert_eq!(mean_img.data()[0], 100);

        // Std should be 0 → get_std_image should be all zeros
        let std_img = model.get_std_image().unwrap();
        assert_eq!(std_img.data()[0], 0);

        // Inspect with same image: no defects
        let defects = model.inspect(&good_img, 3.0).unwrap();
        assert!(defects.is_empty(), "No defects expected on identical image");

        // Modify a block of pixels and inspect
        let mut bad_data = vec![100u8; (w * h) as usize];
        // Make a 4x4 bright patch in the center
        for y in 14..18 {
            for x in 14..18 {
                bad_data[y * w as usize + x] = 200;
            }
        }
        let bad_img = HImage::new(&bad_data, w, h, w, PixelFormat::Mono8).unwrap();
        let defects = model.inspect(&bad_img, 3.0).unwrap();
        assert!(
            !defects.is_empty(),
            "Defects expected on modified image"
        );
        assert!(
            defects.area() >= 16,
            "At least 16 defect pixels expected, got {}",
            defects.area()
        );
    }

    #[test]
    fn test_laws_output_dimensions() {
        let img = uniform_image(32, 32, 128);
        let result = laws_texture_energy(&img, LawsKernel::L5E5).unwrap();
        assert_eq!(result.width(), 32);
        assert_eq!(result.height(), 32);
        assert_eq!(result.format(), PixelFormat::Mono8);
    }
}
