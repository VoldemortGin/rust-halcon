//! Maximally Stable Extremal Regions (MSER) detection

use crate::convert::himage_to_mat;
use halcon_core::{HImage, HRegion, HResult, HalconError, PixelFormat, Run};
use opencv::core::{Point as CvPoint, Vector};
use opencv::features2d::{MSER, MSERTrait};

/// A detected MSER region with metadata.
#[derive(Debug, Clone)]
pub struct MserRegion {
    /// The detected region in run-length encoding.
    pub region: HRegion,
    /// Gray level at which the region was detected.
    pub level: u8,
    /// Area (pixel count) of the region.
    pub area: u64,
}

/// Detect MSER regions in a Mono8 image.
///
/// * `image` — Input Mono8 image.
/// * `delta` — Compares (size_i - size_{i-delta}) / size_{i-delta}; typical = 5.
/// * `min_area` — Prune regions smaller than this.
/// * `max_area` — Prune regions larger than this.
pub fn detect_mser(
    image: &HImage,
    delta: u32,
    min_area: u32,
    max_area: u32,
) -> HResult<Vec<MserRegion>> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "detect_mser requires Mono8 image".into(),
        ));
    }

    let mat = himage_to_mat(image)?;
    let w = image.width();
    let h = image.height();

    let mut mser = MSER::create(
        delta as i32,
        min_area as i32,
        max_area as i32,
        0.25,  // max_variation
        0.2,   // min_diversity
        200,   // max_evolution
        1.01,  // area_threshold
        0.003, // min_margin
        5,     // edge_blur_size
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut msers: Vector<Vector<CvPoint>> = Vector::new();
    let mut bboxes = opencv::core::Vector::<opencv::core::Rect>::new();

    mser.detect_regions(&mat, &mut msers, &mut bboxes)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut results = Vec::with_capacity(msers.len());

    for i in 0..msers.len() {
        let pts = msers.get(i).map_err(|e| HalconError::OpenCv(e.to_string()))?;
        if pts.is_empty() {
            continue;
        }

        // Collect pixel coordinates and build runs
        let mut row_cols: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        let mut min_gray = 255u8;

        for j in 0..pts.len() {
            let pt = pts.get(j).map_err(|e| HalconError::OpenCv(e.to_string()))?;
            let col = pt.x as u32;
            let row = pt.y as u32;
            if row < h && col < w {
                row_cols.entry(row).or_default().push(col);
                // Sample gray value at this pixel for `level`
                let gray = image.data()[(row as usize) * (image.stride() as usize) + col as usize];
                if gray < min_gray {
                    min_gray = gray;
                }
            }
        }

        let area = row_cols.values().map(|v| v.len() as u64).sum::<u64>();

        // Convert to runs
        let mut runs = Vec::new();
        for (row, mut cols) in row_cols {
            cols.sort_unstable();
            cols.dedup();
            let mut k = 0;
            while k < cols.len() {
                let start = cols[k];
                let mut end = start;
                while k + 1 < cols.len() && cols[k + 1] == end + 1 {
                    end += 1;
                    k += 1;
                }
                runs.push(Run::new(row, start, end));
                k += 1;
            }
        }

        let region = HRegion::from_runs(runs);
        results.push(MserRegion {
            region,
            level: min_gray,
            area,
        });
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_mser_with_blobs() {
        // Create 200x200 image with white blobs on black background
        let mut data = vec![0u8; 200 * 200];
        // Draw a filled circle at (100, 100) with radius 30
        for r in 0..200 {
            for c in 0..200 {
                let dr = r as f64 - 100.0;
                let dc = c as f64 - 100.0;
                if dr * dr + dc * dc < 30.0 * 30.0 {
                    data[r * 200 + c] = 255;
                }
            }
        }
        let img = HImage::new(&data, 200, 200, 200, PixelFormat::Mono8).unwrap();
        let regions = detect_mser(&img, 5, 100, 10000).unwrap();
        // Should detect at least one region
        assert!(
            !regions.is_empty(),
            "MSER should detect at least one region"
        );
    }

    #[test]
    fn test_detect_mser_empty_image() {
        let img = HImage::zeros(64, 64, PixelFormat::Mono8).unwrap();
        // Verify no crash on uniform input; also check result consistency
        let regions = detect_mser(&img, 5, 10, 5000).unwrap();
        for region in &regions {
            assert!(region.area > 0, "Detected region should have non-zero area");
            assert!(!region.region.is_empty(), "Detected region should not be empty");
        }
    }
}
