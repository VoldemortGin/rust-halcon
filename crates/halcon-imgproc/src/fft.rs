//! FFT (Fast Fourier Transform) 频域滤波
//!
//! 基于 OpenCV DFT 实现 2D FFT/IFFT，提供频域滤波器（低通、高通、带通、
//! 高斯、巴特沃斯）以及频谱可视化（幅度谱、相位谱）。

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use opencv::core::{self, Mat, MatTraitConst, MatTraitConstManual, CV_64F, CV_64FC2, CV_8UC1};

/// FFT 结果 —— 存储复数频域数据
#[derive(Debug, Clone)]
pub struct FrequencyImage {
    real: Vec<f64>,
    imag: Vec<f64>,
    width: u32,
    height: u32,
}

impl FrequencyImage {
    /// 宽度
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 高度
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 实部数据
    pub fn real(&self) -> &[f64] {
        &self.real
    }

    /// 虚部数据
    pub fn imag(&self) -> &[f64] {
        &self.imag
    }
}

/// 频域滤波器类型
#[derive(Debug, Clone)]
pub enum FrequencyFilter {
    /// 理想低通（锐截止）
    LowPass { cutoff: f64 },
    /// 理想高通
    HighPass { cutoff: f64 },
    /// 带通
    BandPass { low: f64, high: f64 },
    /// 高斯低通（平滑衰减）
    GaussianLowPass { sigma: f64 },
    /// 高斯高通
    GaussianHighPass { sigma: f64 },
    /// 巴特沃斯低通
    ButterworthLowPass { cutoff: f64, order: u32 },
    /// 巴特沃斯高通
    ButterworthHighPass { cutoff: f64, order: u32 },
}

/// 对 Mono8 图像执行 2D FFT，返回复数频域数据
pub fn fft_image(image: &HImage) -> HResult<FrequencyImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "fft_image 仅支持 Mono8 格式".into(),
        ));
    }

    let src = himage_to_mat(image)?;
    let w = image.width();
    let h = image.height();

    // 转换为 f64
    let mut src_f64 = Mat::default();
    src.convert_to(&mut src_f64, CV_64F, 1.0, 0.0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // 执行 DFT（输出为双通道复数 Mat）
    let mut complex_mat = Mat::default();
    core::dft(&src_f64, &mut complex_mat, core::DFT_COMPLEX_OUTPUT, 0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // 拆分实部和虚部
    let mut planes = core::Vector::<Mat>::new();
    core::split(&complex_mat, &mut planes)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let real_mat = planes.get(0).map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let imag_mat = planes.get(1).map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let real = mat_f64_to_vec(&real_mat, w, h)?;
    let imag = mat_f64_to_vec(&imag_mat, w, h)?;

    Ok(FrequencyImage {
        real,
        imag,
        width: w,
        height: h,
    })
}

/// 逆 FFT，将频域数据还原为 Mono8 空间域图像
pub fn ifft_image(freq: &FrequencyImage) -> HResult<HImage> {
    // 构建双通道复数 Mat
    let real_mat = vec_to_mat_f64(&freq.real, freq.width, freq.height)?;
    let imag_mat = vec_to_mat_f64(&freq.imag, freq.width, freq.height)?;

    let mut complex_mat = Mat::default();
    let planes = core::Vector::<Mat>::from(vec![real_mat, imag_mat]);
    core::merge(&planes, &mut complex_mat)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // 执行 IDFT
    let mut result_complex = Mat::default();
    core::dft(
        &complex_mat,
        &mut result_complex,
        core::DFT_INVERSE | core::DFT_SCALE | core::DFT_REAL_OUTPUT,
        0,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // 裁剪到 0-255 并转为 u8
    let mut dst = Mat::default();
    result_complex
        .convert_to(&mut dst, CV_8UC1, 1.0, 0.0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // clamp: convertTo 的 saturate_cast 已自动处理

    mat_to_himage(&dst)
}

/// 计算幅度谱（对数缩放，DC 居中），用于可视化
pub fn fft_magnitude(freq: &FrequencyImage) -> HResult<HImage> {
    let w = freq.width;
    let h = freq.height;
    let n = (w * h) as usize;

    // 计算 log(1 + sqrt(re^2 + im^2))
    let mut mag = vec![0.0f64; n];
    for i in 0..n {
        let m = (freq.real[i] * freq.real[i] + freq.imag[i] * freq.imag[i]).sqrt();
        mag[i] = (1.0 + m).ln();
    }

    // DC 居中（交换象限）
    fft_shift_inplace(&mut mag, w, h);

    // 归一化到 0-255
    let (min_v, max_v) = min_max(&mag);
    let range = max_v - min_v;
    let mut out = vec![0u8; n];
    if range > 1e-12 {
        for i in 0..n {
            out[i] = ((mag[i] - min_v) / range * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    let stride = w;
    HImage::new(&out, w, h, stride, PixelFormat::Mono8)
}

/// 计算相位谱，归一化到 0-255，用于可视化
pub fn fft_phase(freq: &FrequencyImage) -> HResult<HImage> {
    let w = freq.width;
    let h = freq.height;
    let n = (w * h) as usize;

    let mut phase = vec![0.0f64; n];
    for i in 0..n {
        phase[i] = freq.imag[i].atan2(freq.real[i]); // -PI..PI
    }

    // 归一化到 0-255
    let (min_v, max_v) = min_max(&phase);
    let range = max_v - min_v;
    let mut out = vec![0u8; n];
    if range > 1e-12 {
        for i in 0..n {
            out[i] = ((phase[i] - min_v) / range * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }

    let stride = w;
    HImage::new(&out, w, h, stride, PixelFormat::Mono8)
}

/// 在频域上应用滤波器（复数乘以实数掩码）
pub fn frequency_filter(freq: &FrequencyImage, filter: &FrequencyFilter) -> FrequencyImage {
    let w = freq.width;
    let h = freq.height;
    let mask = generate_filter_mask(w, h, filter);
    let n = (w * h) as usize;

    let mut real = vec![0.0f64; n];
    let mut imag = vec![0.0f64; n];
    for i in 0..n {
        real[i] = freq.real[i] * mask[i];
        imag[i] = freq.imag[i] * mask[i];
    }

    FrequencyImage {
        real,
        imag,
        width: w,
        height: h,
    }
}

/// FFT 低通滤波：在频域中平滑图像
///
/// - `cutoff`: 截止频率，范围 0.0 ~ 1.0（1.0 = Nyquist）
pub fn fft_low_pass(image: &HImage, cutoff: f64) -> HResult<HImage> {
    let freq = fft_image(image)?;
    let filtered = frequency_filter(&freq, &FrequencyFilter::LowPass { cutoff });
    ifft_image(&filtered)
}

/// FFT 高通滤波：在频域中增强边缘
///
/// - `cutoff`: 截止频率，范围 0.0 ~ 1.0
pub fn fft_high_pass(image: &HImage, cutoff: f64) -> HResult<HImage> {
    let freq = fft_image(image)?;
    let filtered = frequency_filter(&freq, &FrequencyFilter::HighPass { cutoff });
    ifft_image(&filtered)
}

/// FFT 带通滤波
///
/// - `low`: 低截止频率
/// - `high`: 高截止频率
pub fn fft_band_pass(image: &HImage, low: f64, high: f64) -> HResult<HImage> {
    let freq = fft_image(image)?;
    let filtered = frequency_filter(&freq, &FrequencyFilter::BandPass { low, high });
    ifft_image(&filtered)
}

// ========== 内部工具函数 ==========

/// 生成频域滤波器掩码（未移位的 DFT 布局，即 DC 在左上角）
///
/// 掩码值在 0.0 ~ 1.0 之间。cutoff/sigma 以 max_radius 的比例表示。
fn generate_filter_mask(w: u32, h: u32, filter: &FrequencyFilter) -> Vec<f64> {
    let n = (w * h) as usize;
    let hw = w as f64 / 2.0;
    let hh = h as f64 / 2.0;
    let max_radius = (hw * hw + hh * hh).sqrt();

    let mut mask = vec![0.0f64; n];

    for row in 0..h {
        for col in 0..w {
            // 计算到 DC（中心）的归一化距离
            // DFT 的 DC 在 (0,0)，频率分布环绕，因此需要映射
            let fy = if row <= h / 2 { row as f64 } else { row as f64 - h as f64 };
            let fx = if col <= w / 2 { col as f64 } else { col as f64 - w as f64 };
            let dist = (fx * fx + fy * fy).sqrt();
            let norm_dist = dist / max_radius; // 0.0 ~ 1.0

            let idx = (row * w + col) as usize;
            mask[idx] = compute_filter_value(norm_dist, filter);
        }
    }

    mask
}

/// 根据滤波器类型和归一化距离计算单个掩码值
fn compute_filter_value(norm_dist: f64, filter: &FrequencyFilter) -> f64 {
    match filter {
        FrequencyFilter::LowPass { cutoff } => {
            if norm_dist <= *cutoff { 1.0 } else { 0.0 }
        }
        FrequencyFilter::HighPass { cutoff } => {
            if norm_dist >= *cutoff { 1.0 } else { 0.0 }
        }
        FrequencyFilter::BandPass { low, high } => {
            if norm_dist >= *low && norm_dist <= *high { 1.0 } else { 0.0 }
        }
        FrequencyFilter::GaussianLowPass { sigma } => {
            (-norm_dist * norm_dist / (2.0 * sigma * sigma)).exp()
        }
        FrequencyFilter::GaussianHighPass { sigma } => {
            1.0 - (-norm_dist * norm_dist / (2.0 * sigma * sigma)).exp()
        }
        FrequencyFilter::ButterworthLowPass { cutoff, order } => {
            if *cutoff <= 0.0 {
                return 0.0;
            }
            let n = *order as f64;
            1.0 / (1.0 + (norm_dist / cutoff).powf(2.0 * n))
        }
        FrequencyFilter::ButterworthHighPass { cutoff, order } => {
            if *cutoff <= 0.0 {
                return 1.0;
            }
            let n = *order as f64;
            1.0 / (1.0 + (cutoff / norm_dist.max(1e-12)).powf(2.0 * n))
        }
    }
}

/// 象限交换（DC 居中 / 去居中）—— 就地操作
fn fft_shift_inplace(data: &mut [f64], w: u32, h: u32) {
    let w = w as usize;
    let h = h as usize;
    let hw = w / 2;
    let hh = h / 2;

    // 交换 Q1<->Q3, Q2<->Q4
    for row in 0..hh {
        for col in 0..hw {
            // Q1 (top-left) <-> Q3 (bottom-right)
            let i1 = row * w + col;
            let i3 = (row + hh) * w + (col + hw);
            data.swap(i1, i3);

            // Q2 (top-right) <-> Q4 (bottom-left)
            let i2 = row * w + (col + hw);
            let i4 = (row + hh) * w + col;
            data.swap(i2, i4);
        }
    }
}

/// 从 CV_64F Mat 提取为 Vec<f64>
fn mat_f64_to_vec(mat: &Mat, w: u32, h: u32) -> HResult<Vec<f64>> {
    let n = (w * h) as usize;
    let mut out = Vec::with_capacity(n);
    let data = mat
        .data_bytes()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let f64_slice = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const f64, n)
    };
    out.extend_from_slice(f64_slice);
    Ok(out)
}

/// 从 Vec<f64> 构建 CV_64F Mat
fn vec_to_mat_f64(data: &[f64], w: u32, h: u32) -> HResult<Mat> {
    let mat = unsafe {
        Mat::new_rows_cols_with_data_unsafe(
            h as i32,
            w as i32,
            CV_64F,
            data.as_ptr() as *mut std::ffi::c_void,
            (w as usize * std::mem::size_of::<f64>()) as usize,
        )
        .map_err(|e| HalconError::OpenCv(e.to_string()))?
    };
    // 拷贝一份独立的 Mat
    let mut owned = Mat::default();
    mat.copy_to(&mut owned)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    Ok(owned)
}

/// 求 f64 切片的最小值和最大值
fn min_max(data: &[f64]) -> (f64, f64) {
    let mut min_v = f64::MAX;
    let mut max_v = f64::MIN;
    for &v in data {
        if v < min_v { min_v = v; }
        if v > max_v { max_v = v; }
    }
    (min_v, max_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 创建一个简单的测试灰度图像
    fn make_test_image(w: u32, h: u32) -> HImage {
        let mut data = vec![0u8; (w * h) as usize];
        // 画一些水平条纹（含高频和低频成分）
        for row in 0..h {
            for col in 0..w {
                let idx = (row * w + col) as usize;
                // 低频分量 + 高频分量
                let low = 128.0 + 50.0 * (2.0 * std::f64::consts::PI * row as f64 / h as f64).sin();
                let high = 30.0 * (2.0 * std::f64::consts::PI * row as f64 * 16.0 / h as f64).sin();
                data[idx] = (low + high).round().clamp(0.0, 255.0) as u8;
            }
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_fft_ifft_roundtrip() {
        let image = make_test_image(64, 64);
        let freq = fft_image(&image).unwrap();
        let reconstructed = ifft_image(&freq).unwrap();

        assert_eq!(reconstructed.width(), image.width());
        assert_eq!(reconstructed.height(), image.height());
        assert_eq!(reconstructed.format(), PixelFormat::Mono8);

        // 检查像素值近似一致（u8 量化存在 ±1 的误差）
        let orig = image.data();
        let recon = reconstructed.data();
        let mut max_diff = 0i32;
        for i in 0..orig.len() {
            let diff = (orig[i] as i32 - recon[i] as i32).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(
            max_diff <= 1,
            "FFT-IFFT 往返最大像素差: {}, 应 <= 1",
            max_diff
        );
    }

    #[test]
    fn test_magnitude_dimensions() {
        let image = make_test_image(64, 64);
        let freq = fft_image(&image).unwrap();
        let mag = fft_magnitude(&freq).unwrap();

        assert_eq!(mag.width(), 64);
        assert_eq!(mag.height(), 64);
        assert_eq!(mag.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_phase_dimensions() {
        let image = make_test_image(32, 32);
        let freq = fft_image(&image).unwrap();
        let phase = fft_phase(&freq).unwrap();

        assert_eq!(phase.width(), 32);
        assert_eq!(phase.height(), 32);
        assert_eq!(phase.format(), PixelFormat::Mono8);
    }

    #[test]
    fn test_filter_mask_dimensions() {
        let mask = generate_filter_mask(64, 64, &FrequencyFilter::LowPass { cutoff: 0.3 });
        assert_eq!(mask.len(), 64 * 64);
    }

    #[test]
    fn test_low_pass_removes_high_freq() {
        let image = make_test_image(64, 64);
        let filtered = fft_low_pass(&image, 0.1).unwrap();

        assert_eq!(filtered.width(), image.width());
        assert_eq!(filtered.height(), image.height());

        // 低通滤波后图像应更"平滑" —— 相邻行差异减小
        let orig = image.data();
        let filt = filtered.data();

        let mut orig_row_diff: f64 = 0.0;
        let mut filt_row_diff: f64 = 0.0;
        let w = image.width() as usize;
        let h = image.height() as usize;

        for row in 1..h {
            for col in 0..w {
                let i = row * w + col;
                let i_prev = (row - 1) * w + col;
                orig_row_diff += (orig[i] as f64 - orig[i_prev] as f64).abs();
                filt_row_diff += (filt[i] as f64 - filt[i_prev] as f64).abs();
            }
        }

        assert!(
            filt_row_diff < orig_row_diff,
            "低通滤波后行间差异应减小: filtered={:.1} >= original={:.1}",
            filt_row_diff,
            orig_row_diff
        );
    }

    #[test]
    fn test_gaussian_filter_mask() {
        let mask = generate_filter_mask(64, 64, &FrequencyFilter::GaussianLowPass { sigma: 0.3 });
        // DC 分量（0,0）处应为 1.0
        assert!((mask[0] - 1.0).abs() < 1e-10);
        // 远离中心处应接近 0
        assert!(mask[32 * 64 + 32] < mask[0]);
    }

    #[test]
    fn test_butterworth_filter_mask() {
        let mask = generate_filter_mask(
            64,
            64,
            &FrequencyFilter::ButterworthLowPass {
                cutoff: 0.3,
                order: 2,
            },
        );
        // DC 分量处应为 1.0
        assert!((mask[0] - 1.0).abs() < 1e-6);
        assert_eq!(mask.len(), 64 * 64);
    }

    #[test]
    fn test_unsupported_format() {
        let image = HImage::zeros(32, 32, PixelFormat::Rgb24).unwrap();
        let result = fft_image(&image);
        assert!(result.is_err());
    }
}
