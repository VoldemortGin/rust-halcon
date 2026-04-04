//! Bead (adhesive / sealant) inspection
//!
//! Measures the width of a bead along a reference contour and flags defects.

use halcon_core::{HContour, HImage, HRegion, HResult, HalconError, PixelFormat, Point2D, Run};
use crate::measure::{extract_profile, smooth_profile, MeasureHandle};

/// Result of a bead inspection.
#[derive(Debug, Clone)]
pub struct BeadResult {
    /// Mean bead width along the contour.
    pub width_mean: f64,
    /// Minimum bead width.
    pub width_min: f64,
    /// Maximum bead width.
    pub width_max: f64,
    /// Standard deviation of bead width.
    pub width_std: f64,
    /// Total length of the contour.
    pub length: f64,
    /// Regions where the width deviates beyond tolerance.
    pub defect_regions: Vec<HRegion>,
}

/// Inspect a bead (adhesive/sealant) along a reference contour.
///
/// At each point along the contour, a perpendicular 1D profile is extracted
/// and edges are detected to measure the bead width.
///
/// * `image` — Input Mono8 image.
/// * `contour` — Reference contour along the center of the bead.
/// * `expected_width` — Expected bead width in pixels.
/// * `tolerance` — Allowed deviation from expected width.
/// * `sigma` — Gaussian smoothing sigma for the 1D profiles.
pub fn inspect_bead(
    image: &HImage,
    contour: &HContour,
    expected_width: f64,
    tolerance: f64,
    sigma: f64,
) -> HResult<BeadResult> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "inspect_bead requires Mono8 image".into(),
        ));
    }

    let pts = contour.points();
    if pts.len() < 2 {
        return Err(HalconError::InvalidParameter(
            "contour must have at least 2 points".into(),
        ));
    }

    let search_length = expected_width * 1.5;
    let mut widths = Vec::with_capacity(pts.len());
    let mut total_length = 0.0;
    let mut defect_points: Vec<(usize, Point2D)> = Vec::new();

    for i in 0..pts.len() {
        // Compute tangent direction
        let (dx, dy) = if i == 0 {
            (pts[1].x - pts[0].x, pts[1].y - pts[0].y)
        } else if i == pts.len() - 1 {
            (
                pts[i].x - pts[i - 1].x,
                pts[i].y - pts[i - 1].y,
            )
        } else {
            (
                pts[i + 1].x - pts[i - 1].x,
                pts[i + 1].y - pts[i - 1].y,
            )
        };

        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-9 {
            continue;
        }

        // Perpendicular direction
        let perp_angle = (dy / len).atan2(dx / len) + std::f64::consts::FRAC_PI_2;

        // Create measurement handle perpendicular to contour
        let handle = MeasureHandle::new(
            pts[i].y,        // center_row
            pts[i].x,        // center_col
            search_length,   // length1 (half-length along measurement)
            1.0,             // length2 (averaging width)
            perp_angle,      // angle
        );

        // Extract profile and find edges
        let profile = extract_profile(image, &handle)?;
        let smoothed = smooth_profile(&profile, sigma);

        // Find edges using derivative
        let width = measure_width_from_profile(&smoothed);

        if let Some(w) = width {
            widths.push(w);
            // Check for defects
            if (w - expected_width).abs() > tolerance {
                defect_points.push((i, pts[i].clone()));
            }
        }

        // Accumulate contour length
        if i > 0 {
            total_length += pts[i].distance_to(&pts[i - 1]);
        }
    }

    if widths.is_empty() {
        return Err(HalconError::Other(
            "No valid width measurements along contour".into(),
        ));
    }

    let n = widths.len() as f64;
    let width_mean = widths.iter().sum::<f64>() / n;
    let width_min = widths.iter().cloned().fold(f64::INFINITY, f64::min);
    let width_max = widths.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let variance = widths.iter().map(|w| (w - width_mean).powi(2)).sum::<f64>() / n;
    let width_std = variance.sqrt();

    // Build defect regions from consecutive defect points
    let defect_regions = build_defect_regions(&defect_points, expected_width);

    Ok(BeadResult {
        width_mean,
        width_min,
        width_max,
        width_std,
        length: total_length,
        defect_regions,
    })
}

/// Measure the bead width from a 1D profile by finding the two strongest edges.
fn measure_width_from_profile(profile: &[f64]) -> Option<f64> {
    if profile.len() < 3 {
        return None;
    }

    // Compute derivative
    let mut deriv = Vec::with_capacity(profile.len() - 1);
    for i in 1..profile.len() {
        deriv.push(profile[i] - profile[i - 1]);
    }

    // Find the two strongest edges (positive and negative)
    let mut pos_max_idx = 0;
    let mut pos_max_val = 0.0f64;
    let mut neg_min_idx = 0;
    let mut neg_min_val = 0.0f64;

    for (i, &d) in deriv.iter().enumerate() {
        if d > pos_max_val {
            pos_max_val = d;
            pos_max_idx = i;
        }
        if d < neg_min_val {
            neg_min_val = d;
            neg_min_idx = i;
        }
    }

    // Width is the distance between the two edges
    if pos_max_val > 1.0 && neg_min_val < -1.0 {
        let width = (pos_max_idx as f64 - neg_min_idx as f64).abs();
        Some(width)
    } else {
        None
    }
}

/// Build defect regions from a list of defect points.
fn build_defect_regions(defect_points: &[(usize, Point2D)], width: f64) -> Vec<HRegion> {
    if defect_points.is_empty() {
        return Vec::new();
    }

    let half_w = (width / 2.0).ceil() as u32;
    let mut regions = Vec::new();

    // Group consecutive defect points
    let mut group_start = 0;
    for i in 1..=defect_points.len() {
        let is_consecutive = i < defect_points.len()
            && defect_points[i].0 == defect_points[i - 1].0 + 1;

        if !is_consecutive {
            // Create a region for this group of defect points
            let mut runs = Vec::new();
            for &(_, ref pt) in &defect_points[group_start..i] {
                let row = pt.y.round() as u32;
                let col = pt.x.round() as u32;
                let c_start = col.saturating_sub(half_w);
                let c_end = col + half_w;
                runs.push(Run::new(row, c_start, c_end));
            }
            if !runs.is_empty() {
                regions.push(HRegion::from_runs(runs));
            }
            group_start = i;
        }
    }

    regions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inspect_synthetic_bead() {
        // Create a 200x100 image with a horizontal bead (bright band)
        let w = 200u32;
        let h = 100u32;
        let bead_center_row = 50;
        let bead_width = 20;
        let mut data = vec![0u8; (w * h) as usize];

        for r in 0..h {
            for c in 0..w {
                let dr = (r as i32 - bead_center_row as i32).unsigned_abs();
                if dr <= bead_width / 2 {
                    data[(r * w + c) as usize] = 200;
                }
            }
        }

        let img = HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap();

        // Contour along the center of the bead
        let pts: Vec<Point2D> = (20..180)
            .map(|c| Point2D::new(c as f64, bead_center_row as f64))
            .collect();
        let contour = HContour::from_points(pts, false);

        let result = inspect_bead(&img, &contour, bead_width as f64, 5.0, 1.0).unwrap();
        assert!(result.width_mean > 0.0, "width_mean should be positive");
        assert!(result.length > 0.0, "length should be positive");
    }

    #[test]
    fn test_bead_insufficient_contour() {
        let img = HImage::zeros(64, 64, PixelFormat::Mono8).unwrap();
        let contour = HContour::from_points(vec![Point2D::new(10.0, 10.0)], false);
        assert!(inspect_bead(&img, &contour, 10.0, 2.0, 1.0).is_err());
    }
}
