//! 1D Measurement / Caliper Tools
//!
//! Provides sub-pixel edge detection along a 1D profile, analogous to
//! HALCON's measure_pos / measure_pairs operators.

use halcon_core::{HImage, HResult, HalconError, PixelFormat, Point2D};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A measurement rectangle that defines where and how to scan for edges.
pub struct MeasureHandle {
    center: Point2D,
    /// Half-length along the measurement direction.
    length1: f64,
    /// Half-width perpendicular to the measurement direction.
    length2: f64,
    /// Angle of the measurement direction in radians.
    angle: f64,
}

impl MeasureHandle {
    /// Create a new measurement handle.
    ///
    /// * `center_row` / `center_col` — center of the rectangle (row = y, col = x).
    /// * `length1` — half-length along the measurement direction.
    /// * `length2` — half-width perpendicular to the measurement direction.
    /// * `angle` — angle of the measurement direction in radians.
    pub fn new(center_row: f64, center_col: f64, length1: f64, length2: f64, angle: f64) -> Self {
        Self {
            center: Point2D::new(center_col, center_row),
            length1,
            length2,
            angle,
        }
    }

    /// Center row (y) of the measurement rectangle.
    pub fn center_row(&self) -> f64 {
        self.center.y
    }

    /// Center column (x) of the measurement rectangle.
    pub fn center_col(&self) -> f64 {
        self.center.x
    }

    /// Half-length along the measurement direction.
    pub fn length1(&self) -> f64 {
        self.length1
    }

    /// Half-width perpendicular to the measurement direction.
    pub fn length2(&self) -> f64 {
        self.length2
    }

    /// Angle of the measurement direction (radians).
    pub fn angle(&self) -> f64 {
        self.angle
    }
}

/// Which edge transitions to look for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeTransition {
    /// Dark-to-bright only (positive derivative).
    Positive,
    /// Bright-to-dark only (negative derivative).
    Negative,
    /// Both directions.
    All,
}

/// A single detected edge.
#[derive(Debug, Clone)]
pub struct EdgeResult {
    /// Sub-pixel row position of the edge.
    pub row: f64,
    /// Sub-pixel column position of the edge.
    pub col: f64,
    /// Edge amplitude (signed: positive = dark→bright).
    pub amplitude: f64,
    /// Distance from the start of the profile.
    pub distance: f64,
}

/// A pair of edges (e.g. both sides of a feature).
#[derive(Debug, Clone)]
pub struct EdgePairResult {
    /// First edge in the pair.
    pub first: EdgeResult,
    /// Second edge in the pair.
    pub second: EdgeResult,
    /// Distance between the two edges.
    pub width: f64,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Bilinear interpolation on a Mono8 image.
///
/// Returns the interpolated gray value at sub-pixel position (`row`, `col`).
/// Out-of-bounds coordinates are clamped to image borders.
pub fn sample_bilinear(image: &HImage, row: f64, col: f64) -> f64 {
    let w = image.width() as f64;
    let h = image.height() as f64;

    // Clamp to valid range
    let r = row.clamp(0.0, h - 1.0);
    let c = col.clamp(0.0, w - 1.0);

    let r0 = r.floor() as u32;
    let c0 = c.floor() as u32;
    let r1 = (r0 + 1).min(image.height() - 1);
    let c1 = (c0 + 1).min(image.width() - 1);

    let dr = r - r0 as f64;
    let dc = c - c0 as f64;

    let stride = image.stride() as usize;
    let data = image.data();

    let v00 = data[r0 as usize * stride + c0 as usize] as f64;
    let v01 = data[r0 as usize * stride + c1 as usize] as f64;
    let v10 = data[r1 as usize * stride + c0 as usize] as f64;
    let v11 = data[r1 as usize * stride + c1 as usize] as f64;

    v00 * (1.0 - dr) * (1.0 - dc)
        + v01 * (1.0 - dr) * dc
        + v10 * dr * (1.0 - dc)
        + v11 * dr * dc
}

/// 1D Gaussian smoothing.
///
/// Convolves `profile` with a Gaussian kernel of the given `sigma`.
/// The kernel is truncated at ±3σ.
pub fn smooth_profile(profile: &[f64], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || profile.is_empty() {
        return profile.to_vec();
    }

    let radius = (3.0 * sigma).ceil() as usize;
    let kernel_size = 2 * radius + 1;

    // Build normalised Gaussian kernel
    let mut kernel = Vec::with_capacity(kernel_size);
    let mut sum = 0.0f64;
    let two_sigma_sq = 2.0 * sigma * sigma;
    for i in 0..kernel_size {
        let x = i as f64 - radius as f64;
        let v = (-x * x / two_sigma_sq).exp();
        kernel.push(v);
        sum += v;
    }
    for k in kernel.iter_mut() {
        *k /= sum;
    }

    // Convolve (mirror-extend at boundaries)
    let n = profile.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for (ki, kv) in kernel.iter().enumerate() {
            let j = i as isize + ki as isize - radius as isize;
            let idx = if j < 0 {
                (-j) as usize
            } else if j >= n as isize {
                2 * n - 2 - j as usize
            } else {
                j as usize
            };
            let idx = idx.min(n - 1);
            acc += profile[idx] * kv;
        }
        out[i] = acc;
    }
    out
}

// ---------------------------------------------------------------------------
// Core functions
// ---------------------------------------------------------------------------

fn ensure_mono8(image: &HImage) -> HResult<()> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(format!(
            "measure requires Mono8, got {:?}",
            image.format()
        )));
    }
    Ok(())
}

/// Extract a 1D gray-value profile along the measurement direction.
///
/// Samples pixels along the central line(s) of the measurement rectangle
/// using bilinear interpolation. When `length2 > 0` multiple parallel lines
/// are averaged.
pub fn extract_profile(image: &HImage, handle: &MeasureHandle) -> HResult<Vec<f64>> {
    ensure_mono8(image)?;

    let num_samples = (2.0 * handle.length1).round() as usize;
    if num_samples == 0 {
        return Err(HalconError::InvalidParameter(
            "length1 too small, no samples".into(),
        ));
    }

    let cos_a = handle.angle.cos();
    let sin_a = handle.angle.sin();

    // Direction along the measurement axis (unit vector in image coords).
    // angle = 0 → scanning to the right (increasing col).
    let dx = cos_a; // col step per sample
    let dy = sin_a; // row step per sample

    // Perpendicular direction (rotated 90° CCW).
    let px = -sin_a;
    let py = cos_a;

    // How many parallel lines to average
    let num_lines = if handle.length2 > 0.0 {
        let n = (2.0 * handle.length2).round() as usize;
        n.max(1)
    } else {
        1
    };

    let mut profile = vec![0.0f64; num_samples];

    for line_idx in 0..num_lines {
        // Perpendicular offset from center (-length2 .. +length2)
        let t = if num_lines == 1 {
            0.0
        } else {
            -handle.length2 + (line_idx as f64) * (2.0 * handle.length2) / (num_lines - 1) as f64
        };

        let base_row = handle.center.y + t * py;
        let base_col = handle.center.x + t * px;

        for s in 0..num_samples {
            let frac = s as f64 - (num_samples as f64 - 1.0) / 2.0;
            let sample_row = base_row + frac * dy;
            let sample_col = base_col + frac * dx;
            profile[s] += sample_bilinear(image, sample_row, sample_col);
        }
    }

    // Average over lines
    let inv = 1.0 / num_lines as f64;
    for v in profile.iter_mut() {
        *v *= inv;
    }

    Ok(profile)
}

/// Find edge positions along the measurement profile with sub-pixel precision.
///
/// Algorithm:
/// 1. Extract 1D profile.
/// 2. Smooth with a 1D Gaussian (`sigma`).
/// 3. Compute the first derivative (central differences).
/// 4. Find derivative peaks exceeding `threshold`.
/// 5. Refine each peak with parabolic interpolation.
/// 6. Filter by `transition`.
/// 7. Map profile positions back to image coordinates.
pub fn measure_pos(
    image: &HImage,
    handle: &MeasureHandle,
    sigma: f64,
    threshold: f64,
    transition: EdgeTransition,
) -> HResult<Vec<EdgeResult>> {
    ensure_mono8(image)?;

    let profile = extract_profile(image, handle)?;
    let smoothed = smooth_profile(&profile, sigma);

    let n = smoothed.len();
    if n < 3 {
        return Ok(Vec::new());
    }

    // First derivative via central differences
    let mut deriv = vec![0.0f64; n];
    deriv[0] = smoothed[1] - smoothed[0];
    for i in 1..n - 1 {
        deriv[i] = (smoothed[i + 1] - smoothed[i - 1]) / 2.0;
    }
    deriv[n - 1] = smoothed[n - 1] - smoothed[n - 2];

    // Find peaks in the derivative (local maxima of |deriv|).
    let mut edges = Vec::new();

    for i in 1..n - 1 {
        let abs_d = deriv[i].abs();
        if abs_d < threshold {
            continue;
        }
        // Must be a local extremum of the derivative
        if deriv[i].abs() <= deriv[i - 1].abs() || deriv[i].abs() <= deriv[i + 1].abs() {
            continue;
        }
        // Also check that the sign is consistent around the peak (true extremum)
        if deriv[i] > 0.0 && (deriv[i - 1] > deriv[i] || deriv[i + 1] > deriv[i]) {
            continue;
        }
        if deriv[i] < 0.0 && (deriv[i - 1] < deriv[i] || deriv[i + 1] < deriv[i]) {
            continue;
        }

        // Parabolic sub-pixel refinement on the derivative values
        let d_prev = deriv[i - 1];
        let d_curr = deriv[i];
        let d_next = deriv[i + 1];
        let denom = d_prev - 2.0 * d_curr + d_next;
        let sub_offset = if denom.abs() > 1e-12 {
            0.5 * (d_prev - d_next) / denom
        } else {
            0.0
        };
        let refined_pos = i as f64 + sub_offset;

        // Interpolated amplitude
        let amplitude = d_curr + 0.25 * (d_prev - d_next) * sub_offset;

        // Filter by transition type
        let keep = match transition {
            EdgeTransition::Positive => amplitude > 0.0,
            EdgeTransition::Negative => amplitude < 0.0,
            EdgeTransition::All => true,
        };
        if !keep {
            continue;
        }

        // Map profile position back to image coordinates
        let num_samples = profile.len();
        let frac = refined_pos - (num_samples as f64 - 1.0) / 2.0;

        let cos_a = handle.angle.cos();
        let sin_a = handle.angle.sin();
        let edge_row = handle.center.y + frac * sin_a;
        let edge_col = handle.center.x + frac * cos_a;

        edges.push(EdgeResult {
            row: edge_row,
            col: edge_col,
            amplitude,
            distance: refined_pos,
        });
    }

    Ok(edges)
}

/// Find edge *pairs* along the measurement profile.
///
/// After locating individual edges with [`measure_pos`], consecutive edges
/// are paired:
/// - `Positive`: positive→negative pairs.
/// - `Negative`: negative→positive pairs.
/// - `All`: alternating edges are paired sequentially.
pub fn measure_pairs(
    image: &HImage,
    handle: &MeasureHandle,
    sigma: f64,
    threshold: f64,
    transition: EdgeTransition,
) -> HResult<Vec<EdgePairResult>> {
    // Get ALL edges first so we can pair them properly
    let all_edges = measure_pos(image, handle, sigma, threshold, EdgeTransition::All)?;

    let mut pairs = Vec::new();

    match transition {
        EdgeTransition::Positive => {
            // Pair: positive edge followed by next negative edge
            let mut i = 0;
            while i < all_edges.len() {
                if all_edges[i].amplitude > 0.0 {
                    // Look for the next negative edge
                    if let Some(j) = (i + 1..all_edges.len())
                        .find(|&j| all_edges[j].amplitude < 0.0)
                    {
                        let width = (all_edges[j].distance - all_edges[i].distance).abs();
                        pairs.push(EdgePairResult {
                            first: all_edges[i].clone(),
                            second: all_edges[j].clone(),
                            width,
                        });
                        i = j + 1;
                        continue;
                    }
                }
                i += 1;
            }
        }
        EdgeTransition::Negative => {
            // Pair: negative edge followed by next positive edge
            let mut i = 0;
            while i < all_edges.len() {
                if all_edges[i].amplitude < 0.0 {
                    if let Some(j) = (i + 1..all_edges.len())
                        .find(|&j| all_edges[j].amplitude > 0.0)
                    {
                        let width = (all_edges[j].distance - all_edges[i].distance).abs();
                        pairs.push(EdgePairResult {
                            first: all_edges[i].clone(),
                            second: all_edges[j].clone(),
                            width,
                        });
                        i = j + 1;
                        continue;
                    }
                }
                i += 1;
            }
        }
        EdgeTransition::All => {
            // Pair consecutive edges
            let mut i = 0;
            while i + 1 < all_edges.len() {
                let width = (all_edges[i + 1].distance - all_edges[i].distance).abs();
                pairs.push(EdgePairResult {
                    first: all_edges[i].clone(),
                    second: all_edges[i + 1].clone(),
                    width,
                });
                i += 2;
            }
        }
    }

    Ok(pairs)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::{HImage, PixelFormat};

    /// Helper: create a Mono8 image from a closure.
    fn make_image(width: u32, height: u32, f: impl Fn(u32, u32) -> u8) -> HImage {
        let stride = width;
        let mut data = vec![0u8; (stride * height) as usize];
        for r in 0..height {
            for c in 0..width {
                data[(r * stride + c) as usize] = f(r, c);
            }
        }
        HImage::new(&data, width, height, stride, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_extract_profile_flat() {
        // Uniform gray image — profile should be constant.
        let img = make_image(100, 100, |_, _| 128);
        let handle = MeasureHandle::new(50.0, 50.0, 20.0, 0.0, 0.0);
        let profile = extract_profile(&img, &handle).unwrap();
        assert_eq!(profile.len(), 40);
        for v in &profile {
            assert!((*v - 128.0).abs() < 1e-6, "expected 128, got {}", v);
        }
    }

    #[test]
    fn test_extract_profile_edge() {
        // Left half black, right half white. Edge at col=50.
        let img = make_image(100, 100, |_, c| if c < 50 { 0 } else { 255 });
        let handle = MeasureHandle::new(50.0, 50.0, 30.0, 0.0, 0.0);
        let profile = extract_profile(&img, &handle).unwrap();
        // Profile should transition from 0 to 255 around the middle
        assert!(profile[0] < 10.0, "start should be dark: {}", profile[0]);
        assert!(
            profile[profile.len() - 1] > 245.0,
            "end should be bright: {}",
            profile[profile.len() - 1]
        );
    }

    #[test]
    fn test_measure_pos_single_edge() {
        // Left half black (0), right half white (255). Edge at col=50.
        let img = make_image(100, 100, |_, c| if c < 50 { 0 } else { 255 });
        // Horizontal scan through the center
        let handle = MeasureHandle::new(50.0, 50.0, 30.0, 5.0, 0.0);
        let edges = measure_pos(&img, &handle, 1.0, 10.0, EdgeTransition::Positive).unwrap();

        assert!(!edges.is_empty(), "should find at least one edge");
        // The edge should be near col=50, row=50
        let e = &edges[0];
        assert!(
            (e.col - 50.0).abs() < 2.0,
            "edge col should be ~50, got {}",
            e.col
        );
        assert!(
            (e.row - 50.0).abs() < 2.0,
            "edge row should be ~50, got {}",
            e.row
        );
        assert!(e.amplitude > 0.0, "should be positive transition");
    }

    #[test]
    fn test_measure_pos_negative_edge() {
        // Left white, right black. Edge at col=50 is bright-to-dark.
        let img = make_image(100, 100, |_, c| if c < 50 { 255 } else { 0 });
        let handle = MeasureHandle::new(50.0, 50.0, 30.0, 0.0, 0.0);
        let edges = measure_pos(&img, &handle, 1.0, 10.0, EdgeTransition::Negative).unwrap();
        assert!(!edges.is_empty(), "should find negative edge");
        assert!(edges[0].amplitude < 0.0);
    }

    #[test]
    fn test_measure_pairs_stripe() {
        // Black-white-black stripe pattern:
        //   cols 0..30  -> 0 (black)
        //   cols 30..70 -> 255 (white)
        //   cols 70..100 -> 0 (black)
        // Edges at col≈30 (positive) and col≈70 (negative).
        let img = make_image(100, 100, |_, c| {
            if c >= 30 && c < 70 {
                255
            } else {
                0
            }
        });
        let handle = MeasureHandle::new(50.0, 50.0, 48.0, 5.0, 0.0);
        let pairs =
            measure_pairs(&img, &handle, 1.0, 10.0, EdgeTransition::Positive).unwrap();

        assert!(
            !pairs.is_empty(),
            "should find at least one edge pair"
        );
        let p = &pairs[0];
        // Width of the white stripe should be ~40
        assert!(
            (p.width - 40.0).abs() < 4.0,
            "stripe width should be ~40, got {}",
            p.width
        );
        // First edge (positive) near col 30
        assert!(
            (p.first.col - 30.0).abs() < 3.0,
            "first edge col ~30, got {}",
            p.first.col
        );
        // Second edge (negative) near col 70
        assert!(
            (p.second.col - 70.0).abs() < 3.0,
            "second edge col ~70, got {}",
            p.second.col
        );
    }

    #[test]
    fn test_measure_pos_all_transitions() {
        // Same stripe: should find both edges with All
        let img = make_image(100, 100, |_, c| {
            if c >= 30 && c < 70 {
                255
            } else {
                0
            }
        });
        let handle = MeasureHandle::new(50.0, 50.0, 48.0, 0.0, 0.0);
        let edges = measure_pos(&img, &handle, 1.0, 10.0, EdgeTransition::All).unwrap();
        assert!(
            edges.len() >= 2,
            "should find >= 2 edges, got {}",
            edges.len()
        );
    }

    #[test]
    fn test_smooth_profile_identity() {
        // Sigma = 0 → no smoothing
        let profile = vec![0.0, 0.0, 255.0, 255.0];
        let result = smooth_profile(&profile, 0.0);
        assert_eq!(result, profile);
    }

    #[test]
    fn test_smooth_profile_gaussian() {
        // A step function should be smoothed
        let mut profile = vec![0.0; 50];
        profile.extend(vec![255.0; 50]);
        let smoothed = smooth_profile(&profile, 3.0);
        // The centre of the smoothed profile should be between 0 and 255
        let mid = smoothed[50];
        assert!(mid > 50.0 && mid < 200.0, "midpoint should be blurred: {}", mid);
    }

    #[test]
    fn test_sample_bilinear_integer() {
        let img = make_image(10, 10, |r, c| (r * 10 + c) as u8);
        // Integer coordinates should return exact pixel values
        let v = sample_bilinear(&img, 3.0, 5.0);
        assert!((v - 35.0).abs() < 1e-6);
    }

    #[test]
    fn test_sample_bilinear_subpixel() {
        let img = make_image(10, 10, |_, _| 100);
        // Uniform image: any sub-pixel position should return 100
        let v = sample_bilinear(&img, 3.5, 5.5);
        assert!((v - 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_unsupported_format() {
        // RGB image should produce an error
        let data = vec![0u8; 300 * 100];
        let img = HImage::new(&data, 100, 100, 300, PixelFormat::Rgb24).unwrap();
        let handle = MeasureHandle::new(50.0, 50.0, 20.0, 0.0, 0.0);
        assert!(extract_profile(&img, &handle).is_err());
        assert!(measure_pos(&img, &handle, 1.0, 10.0, EdgeTransition::All).is_err());
        assert!(measure_pairs(&img, &handle, 1.0, 10.0, EdgeTransition::All).is_err());
    }
}
