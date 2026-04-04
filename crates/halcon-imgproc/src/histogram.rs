//! 灰度直方图与灰度值分析
//!
//! 提供基于 RLE 区域的灰度统计函数，包括直方图、最值、均值、标准差等。
//! 当前仅支持 Mono8 格式。

use halcon_core::error::{HResult, HalconError};
use halcon_core::image::HImage;
use halcon_core::region::HRegion;
use halcon_core::PixelFormat;

/// 确认图像为 Mono8 格式，否则返回错误。
fn ensure_mono8(image: &HImage) -> HResult<()> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(format!(
            "仅支持 Mono8 格式，当前为 {:?}",
            image.format()
        )));
    }
    Ok(())
}

/// 将 run 的列范围裁剪到图像宽度内，返回 `None` 表示整个 run 超出范围。
#[inline]
fn clamp_run(col_start: u32, col_end: u32, img_width: u32) -> Option<(usize, usize)> {
    if col_start >= img_width {
        return None;
    }
    let clamped_end = col_end.min(img_width - 1);
    Some((col_start as usize, clamped_end as usize))
}

/// 计算区域内的灰度直方图（256 bins，仅支持 Mono8）。
///
/// 对区域中的每个 Run，遍历 `image.row(run.row)[run.col_start..=run.col_end]`，
/// 累加对应 bin 的计数。
pub fn gray_histo(image: &HImage, region: &HRegion) -> HResult<Vec<u32>> {
    ensure_mono8(image)?;

    let mut hist = vec![0u32; 256];
    let img_w = image.width();
    let img_h = image.height();

    for run in region.runs() {
        if run.row >= img_h {
            continue;
        }
        if let Some((cs, ce)) = clamp_run(run.col_start, run.col_end, img_w) {
            let row_data = image.row(run.row)?;
            for &pixel in &row_data[cs..=ce] {
                hist[pixel as usize] += 1;
            }
        }
    }

    Ok(hist)
}

/// 计算整幅图像的灰度直方图（256 bins，仅支持 Mono8）。
pub fn gray_histo_full(image: &HImage) -> HResult<Vec<u32>> {
    ensure_mono8(image)?;

    let mut hist = vec![0u32; 256];
    for y in 0..image.height() {
        let row_data = image.row(y)?;
        for &pixel in row_data {
            hist[pixel as usize] += 1;
        }
    }

    Ok(hist)
}

/// 返回区域内灰度值的 (min, max)。
///
/// 如果区域为空或区域内没有有效像素，返回错误。
pub fn min_max_gray(image: &HImage, region: &HRegion) -> HResult<(f64, f64)> {
    ensure_mono8(image)?;

    if region.is_empty() {
        return Err(HalconError::InvalidParameter(
            "区域为空，无法计算 min/max".to_string(),
        ));
    }

    let img_w = image.width();
    let img_h = image.height();
    let mut min_val = u8::MAX;
    let mut max_val = u8::MIN;
    let mut found = false;

    for run in region.runs() {
        if run.row >= img_h {
            continue;
        }
        if let Some((cs, ce)) = clamp_run(run.col_start, run.col_end, img_w) {
            let row_data = image.row(run.row)?;
            for &pixel in &row_data[cs..=ce] {
                if pixel < min_val {
                    min_val = pixel;
                }
                if pixel > max_val {
                    max_val = pixel;
                }
                found = true;
            }
        }
    }

    if !found {
        return Err(HalconError::InvalidParameter(
            "区域内没有有效像素（所有 run 超出图像范围）".to_string(),
        ));
    }

    Ok((min_val as f64, max_val as f64))
}

/// 返回区域内灰度值的均值。
pub fn mean_gray(image: &HImage, region: &HRegion) -> HResult<f64> {
    ensure_mono8(image)?;

    if region.is_empty() {
        return Err(HalconError::InvalidParameter(
            "区域为空，无法计算均值".to_string(),
        ));
    }

    let img_w = image.width();
    let img_h = image.height();
    let mut sum: u64 = 0;
    let mut count: u64 = 0;

    for run in region.runs() {
        if run.row >= img_h {
            continue;
        }
        if let Some((cs, ce)) = clamp_run(run.col_start, run.col_end, img_w) {
            let row_data = image.row(run.row)?;
            for &pixel in &row_data[cs..=ce] {
                sum += pixel as u64;
                count += 1;
            }
        }
    }

    if count == 0 {
        return Err(HalconError::InvalidParameter(
            "区域内没有有效像素".to_string(),
        ));
    }

    Ok(sum as f64 / count as f64)
}

/// 返回区域内灰度值的 (mean, deviation)，即均值和标准差。
///
/// 使用 Welford 在线算法，单遍完成。
pub fn intensity(image: &HImage, region: &HRegion) -> HResult<(f64, f64)> {
    ensure_mono8(image)?;

    if region.is_empty() {
        return Err(HalconError::InvalidParameter(
            "区域为空，无法计算 intensity".to_string(),
        ));
    }

    let img_w = image.width();
    let img_h = image.height();
    let mut count: u64 = 0;
    let mut mean: f64 = 0.0;
    let mut m2: f64 = 0.0;

    for run in region.runs() {
        if run.row >= img_h {
            continue;
        }
        if let Some((cs, ce)) = clamp_run(run.col_start, run.col_end, img_w) {
            let row_data = image.row(run.row)?;
            for &pixel in &row_data[cs..=ce] {
                count += 1;
                let x = pixel as f64;
                let delta = x - mean;
                mean += delta / count as f64;
                let delta2 = x - mean;
                m2 += delta * delta2;
            }
        }
    }

    if count == 0 {
        return Err(HalconError::InvalidParameter(
            "区域内没有有效像素".to_string(),
        ));
    }

    let variance = if count > 1 { m2 / count as f64 } else { 0.0 };
    Ok((mean, variance.sqrt()))
}

/// 统计区域内灰度值在 `[min_gray, max_gray]` 范围内的像素数。
pub fn gray_histo_range(
    image: &HImage,
    region: &HRegion,
    min_gray: u8,
    max_gray: u8,
) -> HResult<u32> {
    ensure_mono8(image)?;

    let img_w = image.width();
    let img_h = image.height();
    let mut count: u32 = 0;

    for run in region.runs() {
        if run.row >= img_h {
            continue;
        }
        if let Some((cs, ce)) = clamp_run(run.col_start, run.col_end, img_w) {
            let row_data = image.row(run.row)?;
            for &pixel in &row_data[cs..=ce] {
                if pixel >= min_gray && pixel <= max_gray {
                    count += 1;
                }
            }
        }
    }

    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::image::HImage;
    use halcon_core::region::{HRegion, Run};
    use halcon_core::PixelFormat;

    /// 创建一个 4x4 Mono8 测试图像，像素值为行号 * 4 + 列号（0..15）。
    fn make_test_image_4x4() -> HImage {
        let mut data = vec![0u8; 16];
        for r in 0u32..4 {
            for c in 0u32..4 {
                data[(r * 4 + c) as usize] = (r * 4 + c) as u8;
            }
        }
        HImage::new(&data, 4, 4, 4, PixelFormat::Mono8).unwrap()
    }

    /// 创建一个 8x8 全 100 灰度的图像。
    fn make_uniform_image(width: u32, height: u32, value: u8) -> HImage {
        let stride = width;
        let data = vec![value; (stride * height) as usize];
        HImage::new(&data, width, height, stride, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_gray_histo_full_image() {
        let img = make_test_image_4x4();
        let hist = gray_histo_full(&img).unwrap();
        // 每个灰度值 0..15 出现恰好 1 次
        for i in 0..16 {
            assert_eq!(hist[i], 1, "bin {} should be 1", i);
        }
        for i in 16..256 {
            assert_eq!(hist[i], 0, "bin {} should be 0", i);
        }
    }

    #[test]
    fn test_gray_histo_with_region() {
        let img = make_test_image_4x4();
        // 区域：第 0 行的列 0..3，以及第 1 行的列 0..1
        let region = HRegion::from_runs(vec![
            Run::new(0, 0, 3), // 像素 0,1,2,3
            Run::new(1, 0, 1), // 像素 4,5
        ]);
        let hist = gray_histo(&img, &region).unwrap();
        for i in 0..6 {
            assert_eq!(hist[i], 1, "bin {} should be 1", i);
        }
        let total: u32 = hist.iter().sum();
        assert_eq!(total, 6);
    }

    #[test]
    fn test_min_max_gray() {
        let img = make_test_image_4x4();
        // 区域包含像素 5,6,7 (第 1 行列 1..3)
        let region = HRegion::from_runs(vec![Run::new(1, 1, 3)]);
        let (min, max) = min_max_gray(&img, &region).unwrap();
        assert_eq!(min, 5.0);
        assert_eq!(max, 7.0);
    }

    #[test]
    fn test_min_max_gray_empty_region() {
        let img = make_test_image_4x4();
        let region = HRegion::empty();
        assert!(min_max_gray(&img, &region).is_err());
    }

    #[test]
    fn test_mean_gray() {
        let img = make_test_image_4x4();
        // 区域包含像素 0,1,2,3 (第 0 行)
        let region = HRegion::from_runs(vec![Run::new(0, 0, 3)]);
        let mean = mean_gray(&img, &region).unwrap();
        // (0+1+2+3)/4 = 1.5
        assert!((mean - 1.5).abs() < 1e-9);
    }

    #[test]
    fn test_mean_gray_uniform() {
        let img = make_uniform_image(10, 10, 100);
        let region = HRegion::rectangle(0, 0, 9, 9);
        let mean = mean_gray(&img, &region).unwrap();
        assert!((mean - 100.0).abs() < 1e-9);
    }

    #[test]
    fn test_intensity_uniform() {
        let img = make_uniform_image(10, 10, 50);
        let region = HRegion::rectangle(0, 0, 9, 9);
        let (mean, dev) = intensity(&img, &region).unwrap();
        assert!((mean - 50.0).abs() < 1e-9);
        assert!(dev.abs() < 1e-9, "deviation should be 0 for uniform image, got {}", dev);
    }

    #[test]
    fn test_intensity_known_values() {
        // 创建一个只有两种灰度值的图像：第 0 行全 0，第 1 行全 10
        let mut data = vec![0u8; 20]; // 10x2
        for c in 10..20 {
            data[c] = 10;
        }
        let img = HImage::new(&data, 10, 2, 10, PixelFormat::Mono8).unwrap();
        let region = HRegion::rectangle(0, 0, 1, 9);
        let (mean, dev) = intensity(&img, &region).unwrap();
        // mean = (0*10 + 10*10) / 20 = 5.0
        assert!((mean - 5.0).abs() < 1e-9);
        // variance = ((0-5)^2 * 10 + (10-5)^2 * 10) / 20 = 500/20 = 25, stddev = 5
        assert!((dev - 5.0).abs() < 1e-9, "deviation = {}", dev);
    }

    #[test]
    fn test_gray_histo_range() {
        let img = make_test_image_4x4();
        let region = HRegion::rectangle(0, 0, 3, 3); // 全图 0..15
        let count = gray_histo_range(&img, &region, 5, 10).unwrap();
        // 灰度 5,6,7,8,9,10 -> 6 个像素
        assert_eq!(count, 6);
    }

    #[test]
    fn test_gray_histo_range_none() {
        let img = make_uniform_image(4, 4, 50);
        let region = HRegion::rectangle(0, 0, 3, 3);
        let count = gray_histo_range(&img, &region, 100, 200).unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_region_exceeding_image_bounds() {
        let img = make_test_image_4x4(); // 4x4
        // 区域远超图像范围
        let region = HRegion::from_runs(vec![
            Run::new(0, 0, 10),  // col_end 超出
            Run::new(5, 0, 3),   // row 超出
        ]);
        let hist = gray_histo(&img, &region).unwrap();
        // 只有第 0 行列 0..3 有效
        let total: u32 = hist.iter().sum();
        assert_eq!(total, 4);
    }

    #[test]
    fn test_unsupported_format() {
        let img = HImage::zeros(4, 4, PixelFormat::Rgb24).unwrap();
        let region = HRegion::rectangle(0, 0, 3, 3);
        assert!(gray_histo(&img, &region).is_err());
        assert!(gray_histo_full(&img).is_err());
        assert!(min_max_gray(&img, &region).is_err());
        assert!(mean_gray(&img, &region).is_err());
        assert!(intensity(&img, &region).is_err());
        assert!(gray_histo_range(&img, &region, 0, 255).is_err());
    }
}
