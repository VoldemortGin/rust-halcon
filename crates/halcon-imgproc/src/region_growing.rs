//! Region growing (flood fill) segmentation
//!
//! Pure Rust BFS-based region growing on Mono8 images.

use halcon_core::{HImage, HRegion, HResult, HalconError, PixelFormat, Run};
use std::collections::VecDeque;

/// Grow a region from a single seed pixel.
///
/// Starting from `(seed_row, seed_col)`, flood-fills to all 4-connected
/// neighboring pixels whose gray value differs from the seed pixel by at
/// most `tolerance`.
///
/// * `image` — Input Mono8 image.
/// * `seed_row` / `seed_col` — Seed pixel coordinates.
/// * `tolerance` — Maximum absolute gray-value difference from seed.
pub fn region_growing(
    image: &HImage,
    seed_row: u32,
    seed_col: u32,
    tolerance: f64,
) -> HResult<HRegion> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "region_growing requires Mono8 image".into(),
        ));
    }
    let w = image.width();
    let h = image.height();
    if seed_row >= h || seed_col >= w {
        return Err(HalconError::IndexOutOfBounds(format!(
            "seed ({}, {}) out of image bounds {}x{}",
            seed_row, seed_col, w, h
        )));
    }

    let data = image.data();
    let stride = image.stride() as usize;
    let seed_val = data[seed_row as usize * stride + seed_col as usize] as f64;
    let tol = tolerance.abs();

    let mut visited = vec![false; (w * h) as usize];
    let mut queue = VecDeque::new();

    let seed_idx = seed_row as usize * w as usize + seed_col as usize;
    visited[seed_idx] = true;
    queue.push_back((seed_row, seed_col));

    // Collect pixels per row for run-length encoding
    let mut row_pixels: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();

    while let Some((r, c)) = queue.pop_front() {
        row_pixels.entry(r).or_default().push(c);

        // 4-connected neighbors
        let neighbors = [
            (r.wrapping_sub(1), c),
            (r + 1, c),
            (r, c.wrapping_sub(1)),
            (r, c + 1),
        ];

        for (nr, nc) in neighbors {
            if nr >= h || nc >= w {
                continue;
            }
            let idx = nr as usize * w as usize + nc as usize;
            if visited[idx] {
                continue;
            }
            let val = data[nr as usize * stride + nc as usize] as f64;
            if (val - seed_val).abs() <= tol {
                visited[idx] = true;
                queue.push_back((nr, nc));
            }
        }
    }

    // Convert to runs
    let mut runs = Vec::new();
    for (row, mut cols) in row_pixels {
        cols.sort_unstable();
        let mut i = 0;
        while i < cols.len() {
            let start = cols[i];
            let mut end = start;
            while i + 1 < cols.len() && cols[i + 1] == end + 1 {
                end += 1;
                i += 1;
            }
            runs.push(Run::new(row, start, end));
            i += 1;
        }
    }

    Ok(HRegion::from_runs(runs))
}

/// Grow regions from multiple seed points.
///
/// Each seed produces an independent region. Seeds are processed in order;
/// regions may overlap.
pub fn region_growing_multi(
    image: &HImage,
    seeds: &[(u32, u32)],
    tolerance: f64,
) -> HResult<Vec<HRegion>> {
    seeds
        .iter()
        .map(|&(row, col)| region_growing(image, row, col, tolerance))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uniform_image_full_region() {
        // Uniform image: region should cover everything
        let data = vec![100u8; 32 * 32];
        let img = HImage::new(&data, 32, 32, 32, PixelFormat::Mono8).unwrap();
        let region = region_growing(&img, 16, 16, 0.0).unwrap();
        assert_eq!(region.area(), 32 * 32);
    }

    #[test]
    fn test_two_regions() {
        // Left half = 50, right half = 200
        let mut data = vec![0u8; 64 * 64];
        for r in 0..64 {
            for c in 0..32 {
                data[r * 64 + c] = 50;
            }
            for c in 32..64 {
                data[r * 64 + c] = 200;
            }
        }
        let img = HImage::new(&data, 64, 64, 64, PixelFormat::Mono8).unwrap();

        // Seed in left half
        let left = region_growing(&img, 32, 16, 5.0).unwrap();
        assert_eq!(left.area(), 64 * 32);

        // Seed in right half
        let right = region_growing(&img, 32, 48, 5.0).unwrap();
        assert_eq!(right.area(), 64 * 32);
    }

    #[test]
    fn test_multi_seeds() {
        let data = vec![128u8; 16 * 16];
        let img = HImage::new(&data, 16, 16, 16, PixelFormat::Mono8).unwrap();
        let regions = region_growing_multi(&img, &[(0, 0), (8, 8)], 0.0).unwrap();
        assert_eq!(regions.len(), 2);
        // Both should cover the full image since it's uniform
        for r in &regions {
            assert_eq!(r.area(), 16 * 16);
        }
    }

    #[test]
    fn test_seed_out_of_bounds() {
        let img = HImage::zeros(10, 10, PixelFormat::Mono8).unwrap();
        assert!(region_growing(&img, 100, 0, 1.0).is_err());
    }
}
