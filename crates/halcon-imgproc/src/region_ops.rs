//! 区域与图像的联合操作

use halcon_core::{HImage, HRegion, HResult};

/// 将图像限制在区域内
///
/// 返回图像的副本，区域外的像素设为 0。
/// 支持任意像素格式（按字节操作）。
pub fn reduce_domain(image: &HImage, region: &HRegion) -> HResult<HImage> {
    let w = image.width();
    let h = image.height();
    let bpp = image.format().bytes_per_pixel();

    // 从全黑图像开始，仅复制区域内的像素
    let mut out = image.clone_layout();

    for run in region.runs() {
        // 跳过超出图像范围的 run
        if run.row >= h {
            continue;
        }
        let col_start = run.col_start.min(w.saturating_sub(1));
        let col_end = run.col_end.min(w - 1);
        if col_start > col_end {
            continue;
        }

        let src_row = image.row(run.row)?;
        let dst_row = out.row_mut(run.row)?;

        let byte_start = col_start as usize * bpp;
        let byte_end = (col_end as usize + 1) * bpp;

        dst_row[byte_start..byte_end].copy_from_slice(&src_row[byte_start..byte_end]);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    #[test]
    fn test_reduce_domain_basic() {
        // 创建一个 5x5 全白图像
        let data = vec![255u8; 25];
        let image = HImage::new(&data, 5, 5, 5, PixelFormat::Mono8).unwrap();

        // 区域仅覆盖中间 3x3
        let region = HRegion::rectangle(1, 1, 3, 3);
        let result = reduce_domain(&image, &region).unwrap();

        // 区域外应为 0
        assert_eq!(result.row(0).unwrap()[0], 0);
        assert_eq!(result.row(0).unwrap()[2], 0);
        // 区域内应为 255
        assert_eq!(result.row(1).unwrap()[1], 255);
        assert_eq!(result.row(2).unwrap()[2], 255);
        assert_eq!(result.row(3).unwrap()[3], 255);
        // 区域外应为 0
        assert_eq!(result.row(1).unwrap()[0], 0);
        assert_eq!(result.row(4).unwrap()[4], 0);
    }

    #[test]
    fn test_reduce_domain_empty_region() {
        let data = vec![128u8; 9];
        let image = HImage::new(&data, 3, 3, 3, PixelFormat::Mono8).unwrap();
        let region = HRegion::empty();
        let result = reduce_domain(&image, &region).unwrap();

        // All pixels should be 0
        for y in 0..3 {
            for &b in result.row(y).unwrap() {
                assert_eq!(b, 0);
            }
        }
    }

    #[test]
    fn test_reduce_domain_full_region() {
        let data: Vec<u8> = (0..16).collect();
        let image = HImage::new(&data, 4, 4, 4, PixelFormat::Mono8).unwrap();
        let region = HRegion::rectangle(0, 0, 3, 3);
        let result = reduce_domain(&image, &region).unwrap();

        // All pixels should be preserved
        for y in 0..4u32 {
            assert_eq!(result.row(y).unwrap(), image.row(y).unwrap());
        }
    }
}
