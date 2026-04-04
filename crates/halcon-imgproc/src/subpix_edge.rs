//! Sub-pixel edge extraction — returns XLD contours with sub-pixel precision.
//!
//! This module implements the equivalent of HALCON's `edges_sub_pix` operator:
//! instead of producing a binary edge image, it computes exact sub-pixel edge
//! positions and links them into ordered contours (HContour / HContours).

use halcon_core::{HContour, HContours, HImage, HResult, HalconError, PixelFormat, Point2D};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Extract sub-pixel precise edges from a Mono8 image.
///
/// * `alpha`  — Gaussian sigma for gradient smoothing
/// * `low`   — low hysteresis threshold
/// * `high`  — high hysteresis threshold
///
/// Algorithm:
/// 1. Gaussian-smoothed gradient (magnitude + direction)
/// 2. Non-maximum suppression along gradient direction
/// 3. Hysteresis thresholding
/// 4. Parabolic sub-pixel refinement
/// 5. Contour linking (8-connectivity)
pub fn edges_sub_pix(
    image: &HImage,
    alpha: f64,
    low: f64,
    high: f64,
) -> HResult<HContours> {
    validate_mono8(image)?;
    validate_params(alpha, low, high)?;

    let w = image.width();
    let h = image.height();

    let (magnitude, direction, _, _) = compute_gradient(image, alpha)?;
    let nms = non_max_suppression_gradient(&magnitude, &direction, w, h);
    let edge_map = hysteresis_threshold(&nms, w, h, low, high);

    // Build sub-pixel positions for every edge pixel.
    let mut sub_pixel_positions: Vec<(f64, f64)> = vec![(0.0, 0.0); (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if edge_map[idx] {
                let pt = refine_sub_pixel(&magnitude, &direction, x, y, w, h);
                sub_pixel_positions[idx] = (pt.x, pt.y);
            }
        }
    }

    let contours = link_edges(&edge_map, &sub_pixel_positions, w, h);
    let mut result = HContours::new();
    for c in contours {
        if c.len() >= 2 {
            result.push(c);
        }
    }
    Ok(result)
}

/// Sub-pixel edge extraction using OpenCV Canny as initial edge detector,
/// then refining each edge pixel to sub-pixel precision.
///
/// Parameters are the same as [`edges_sub_pix`].
pub fn edges_sub_pix_canny(
    image: &HImage,
    alpha: f64,
    low: f64,
    high: f64,
) -> HResult<HContours> {
    validate_mono8(image)?;
    validate_params(alpha, low, high)?;

    let w = image.width();
    let h = image.height();

    // Step 1 — Canny binary edge map via OpenCV
    let canny_img = crate::edge::canny(image, low, high, 3)?;
    let canny_data = canny_img.data();

    let mut edge_map = vec![false; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            // Canny output: 255 = edge, 0 = non-edge
            let byte_idx = y as usize * canny_img.stride() as usize + x as usize;
            if canny_data[byte_idx] > 0 {
                edge_map[idx] = true;
            }
        }
    }

    // Step 2 — gradient for sub-pixel refinement
    let (magnitude, direction, _, _) = compute_gradient(image, alpha)?;

    // Step 3 — refine
    let mut sub_pixel_positions: Vec<(f64, f64)> = vec![(0.0, 0.0); (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if edge_map[idx] {
                let pt = refine_sub_pixel(&magnitude, &direction, x, y, w, h);
                sub_pixel_positions[idx] = (pt.x, pt.y);
            }
        }
    }

    // Step 4 — link
    let contours = link_edges(&edge_map, &sub_pixel_positions, w, h);
    let mut result = HContours::new();
    for c in contours {
        if c.len() >= 2 {
            result.push(c);
        }
    }
    Ok(result)
}

/// Extract sub-pixel contours at a given gray-value threshold (iso-lines)
/// using the marching-squares algorithm.
///
/// Each 2×2 cell of the image is classified according to whether its corners
/// are above or below `threshold`. Linear interpolation gives exact crossing
/// positions. Segments are then linked into ordered contours.
pub fn threshold_sub_pix(image: &HImage, threshold: f64) -> HResult<HContours> {
    validate_mono8(image)?;

    let w = image.width();
    let h = image.height();
    let data = image.data();
    let stride = image.stride() as usize;

    // Helper to read pixel value as f64
    let pixel = |x: u32, y: u32| -> f64 { data[y as usize * stride + x as usize] as f64 };

    // Collect line segments from marching squares.
    // Each segment is ((x0,y0),(x1,y1)).
    let mut segments: Vec<((f64, f64), (f64, f64))> = Vec::new();

    for cy in 0..h - 1 {
        for cx in 0..w - 1 {
            let v00 = pixel(cx, cy);
            let v10 = pixel(cx + 1, cy);
            let v01 = pixel(cx, cy + 1);
            let v11 = pixel(cx + 1, cy + 1);

            let mut index: u8 = 0;
            if v00 >= threshold {
                index |= 1;
            }
            if v10 >= threshold {
                index |= 2;
            }
            if v11 >= threshold {
                index |= 4;
            }
            if v01 >= threshold {
                index |= 8;
            }

            // Interpolation helpers — fraction along an edge
            let lerp = |va: f64, vb: f64| -> f64 {
                if (vb - va).abs() < 1e-12 {
                    0.5
                } else {
                    (threshold - va) / (vb - va)
                }
            };

            let fx = cx as f64;
            let fy = cy as f64;

            // Edge midpoints (interpolated)
            // top:    between (cx,cy) and (cx+1,cy)
            // right:  between (cx+1,cy) and (cx+1,cy+1)
            // bottom: between (cx,cy+1) and (cx+1,cy+1)
            // left:   between (cx,cy) and (cx,cy+1)
            let top = || (fx + lerp(v00, v10), fy);
            let right = || (fx + 1.0, fy + lerp(v10, v11));
            let bottom = || (fx + lerp(v01, v11), fy + 1.0);
            let left = || (fx, fy + lerp(v00, v01));

            // Standard 16-case marching-squares lookup.
            // Ambiguous saddle cases (5, 10) are resolved with average.
            match index {
                0 | 15 => {} // no crossing
                1 => segments.push((top(), left())),
                2 => segments.push((top(), right())),
                3 => segments.push((left(), right())),
                4 => segments.push((right(), bottom())),
                5 => {
                    // Saddle — resolve by centre value
                    let centre = (v00 + v10 + v01 + v11) / 4.0;
                    if centre >= threshold {
                        segments.push((top(), right()));
                        segments.push((left(), bottom()));
                    } else {
                        segments.push((top(), left()));
                        segments.push((right(), bottom()));
                    }
                }
                6 => segments.push((top(), bottom())),
                7 => segments.push((left(), bottom())),
                8 => segments.push((left(), bottom())),
                9 => segments.push((top(), bottom())),
                10 => {
                    let centre = (v00 + v10 + v01 + v11) / 4.0;
                    if centre >= threshold {
                        segments.push((top(), left()));
                        segments.push((right(), bottom()));
                    } else {
                        segments.push((top(), right()));
                        segments.push((left(), bottom()));
                    }
                }
                11 => segments.push((right(), bottom())),
                12 => segments.push((left(), right())),
                13 => segments.push((top(), right())),
                14 => segments.push((top(), left())),
                _ => {}
            }
        }
    }

    // Link segments into ordered contours.
    let contours = link_segments(&segments);
    let mut result = HContours::new();
    for c in contours {
        if c.len() >= 2 {
            result.push(c);
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

fn validate_mono8(image: &HImage) -> HResult<()> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "sub-pixel edge extraction requires Mono8 images".into(),
        ));
    }
    Ok(())
}

fn validate_params(alpha: f64, low: f64, high: f64) -> HResult<()> {
    if alpha <= 0.0 {
        return Err(HalconError::InvalidParameter(
            "alpha (sigma) must be > 0".into(),
        ));
    }
    if low < 0.0 || high < 0.0 || low > high {
        return Err(HalconError::InvalidParameter(
            "thresholds must satisfy 0 <= low <= high".into(),
        ));
    }
    Ok(())
}

/// Compute Gaussian-smoothed gradient magnitude and direction.
///
/// Returns `(magnitude, direction, width, height)` where `direction` is in
/// radians (angle of the gradient vector).
fn compute_gradient(image: &HImage, sigma: f64) -> HResult<(Vec<f64>, Vec<f64>, u32, u32)> {
    let w = image.width();
    let h = image.height();
    let data = image.data();
    let stride = image.stride() as usize;

    // Convert to f64 buffer
    let mut img_f: Vec<f64> = vec![0.0; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            img_f[(y * w + x) as usize] = data[y as usize * stride + x as usize] as f64;
        }
    }

    // Gaussian smooth
    let smoothed = gaussian_smooth_f64(&img_f, w, h, sigma);

    // Sobel-style gradient (3×3)
    let mut gx = vec![0.0f64; (w * h) as usize];
    let mut gy = vec![0.0f64; (w * h) as usize];

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = |dx: i32, dy: i32| -> usize {
                ((y as i32 + dy) as u32 * w + (x as i32 + dx) as u32) as usize
            };
            // Sobel kernels
            gx[(y * w + x) as usize] = -smoothed[idx(-1, -1)] - 2.0 * smoothed[idx(-1, 0)]
                - smoothed[idx(-1, 1)]
                + smoothed[idx(1, -1)]
                + 2.0 * smoothed[idx(1, 0)]
                + smoothed[idx(1, 1)];

            gy[(y * w + x) as usize] = -smoothed[idx(-1, -1)] - 2.0 * smoothed[idx(0, -1)]
                - smoothed[idx(1, -1)]
                + smoothed[idx(-1, 1)]
                + 2.0 * smoothed[idx(0, 1)]
                + smoothed[idx(1, 1)];
        }
    }

    let n = (w * h) as usize;
    let mut magnitude = vec![0.0f64; n];
    let mut direction = vec![0.0f64; n];
    for i in 0..n {
        magnitude[i] = (gx[i] * gx[i] + gy[i] * gy[i]).sqrt();
        direction[i] = gy[i].atan2(gx[i]);
    }

    Ok((magnitude, direction, w, h))
}

/// Gaussian smoothing on an f64 buffer (separable 1-D passes).
fn gaussian_smooth_f64(src: &[f64], w: u32, h: u32, sigma: f64) -> Vec<f64> {
    let radius = (3.0 * sigma).ceil() as i32;
    let ksize = 2 * radius + 1;
    let mut kernel = vec![0.0f64; ksize as usize];
    let mut sum = 0.0;
    for i in 0..ksize {
        let x = (i - radius) as f64;
        let v = (-x * x / (2.0 * sigma * sigma)).exp();
        kernel[i as usize] = v;
        sum += v;
    }
    for k in kernel.iter_mut() {
        *k /= sum;
    }

    // Horizontal pass
    let mut tmp = vec![0.0f64; (w * h) as usize];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut acc = 0.0;
            for k in 0..ksize {
                let sx = (x + k - radius).clamp(0, w as i32 - 1);
                acc += src[(y as u32 * w + sx as u32) as usize] * kernel[k as usize];
            }
            tmp[(y as u32 * w + x as u32) as usize] = acc;
        }
    }

    // Vertical pass
    let mut dst = vec![0.0f64; (w * h) as usize];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut acc = 0.0;
            for k in 0..ksize {
                let sy = (y + k - radius).clamp(0, h as i32 - 1);
                acc += tmp[(sy as u32 * w + x as u32) as usize] * kernel[k as usize];
            }
            dst[(y as u32 * w + x as u32) as usize] = acc;
        }
    }

    dst
}

/// Non-maximum suppression along gradient direction.
fn non_max_suppression_gradient(
    magnitude: &[f64],
    direction: &[f64],
    width: u32,
    height: u32,
) -> Vec<f64> {
    let w = width;
    let h = height;
    let n = (w * h) as usize;
    let mut nms = vec![0.0f64; n];

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = (y * w + x) as usize;
            let mag = magnitude[idx];
            let theta = direction[idx];

            let cos_t = theta.cos();
            let sin_t = theta.sin();

            // Interpolated magnitudes in ± gradient direction
            let m_plus = bilinear_f64(
                magnitude,
                w,
                h,
                x as f64 + cos_t,
                y as f64 + sin_t,
            );
            let m_minus = bilinear_f64(
                magnitude,
                w,
                h,
                x as f64 - cos_t,
                y as f64 - sin_t,
            );

            if mag >= m_plus && mag >= m_minus {
                nms[idx] = mag;
            }
        }
    }

    nms
}

/// Hysteresis thresholding with flood-fill edge linking.
fn hysteresis_threshold(
    nms: &[f64],
    width: u32,
    height: u32,
    low: f64,
    high: f64,
) -> Vec<bool> {
    let w = width;
    let h = height;
    let n = (w * h) as usize;
    let mut edge_map = vec![false; n];
    let mut visited = vec![false; n];

    // Seed with strong edges, then propagate to weak neighbours.
    let mut stack: Vec<usize> = Vec::new();

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = (y * w + x) as usize;
            if nms[idx] >= high && !visited[idx] {
                edge_map[idx] = true;
                visited[idx] = true;
                stack.push(idx);

                while let Some(cur) = stack.pop() {
                    let cy = (cur as u32) / w;
                    let cx = (cur as u32) % w;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as i32 + dx;
                            let ny = cy as i32 + dy;
                            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                                continue;
                            }
                            let nidx = (ny as u32 * w + nx as u32) as usize;
                            if !visited[nidx] && nms[nidx] >= low {
                                visited[nidx] = true;
                                edge_map[nidx] = true;
                                stack.push(nidx);
                            }
                        }
                    }
                }
            }
        }
    }

    edge_map
}

/// Refine an edge pixel to sub-pixel position via parabolic interpolation
/// along the gradient direction.
fn refine_sub_pixel(
    magnitude: &[f64],
    direction: &[f64],
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> Point2D {
    let idx = (y * width + x) as usize;
    let theta = direction[idx];
    let cos_t = theta.cos();
    let sin_t = theta.sin();

    let xf = x as f64;
    let yf = y as f64;

    let p_center = magnitude[idx];
    let p_plus = bilinear_f64(magnitude, width, height, xf + cos_t, yf + sin_t);
    let p_minus = bilinear_f64(magnitude, width, height, xf - cos_t, yf - sin_t);

    let denom = 2.0 * (p_minus - 2.0 * p_center + p_plus);
    let delta = if denom.abs() > 1e-12 {
        (p_minus - p_plus) / denom
    } else {
        0.0
    };

    // Clamp delta to avoid overshooting beyond one pixel
    let delta = delta.clamp(-0.5, 0.5);

    Point2D::new(xf + delta * cos_t, yf + delta * sin_t)
}

/// Link edge pixels into ordered contours by following 8-connectivity,
/// preferring the neighbour best aligned with the edge tangent direction.
fn link_edges(
    edge_map: &[bool],
    sub_pixel_positions: &[(f64, f64)],
    width: u32,
    height: u32,
) -> Vec<HContour> {
    let w = width;
    let h = height;
    let mut used = vec![false; (w * h) as usize];
    let mut contours: Vec<HContour> = Vec::new();

    // 8-connectivity offsets
    let offsets: [(i32, i32); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = (y * w + x) as usize;
            if !edge_map[idx] || used[idx] {
                continue;
            }

            // Trace contour in both directions from this seed point.
            let points_forward = trace_direction(
                edge_map,
                sub_pixel_positions,
                &mut used,
                x,
                y,
                w,
                h,
                &offsets,
            );

            // Mark seed as used after forward trace (trace_direction marks
            // visited pixels).  Now trace backward.
            let points_backward = trace_direction(
                edge_map,
                sub_pixel_positions,
                &mut used,
                x,
                y,
                w,
                h,
                &offsets,
            );

            // Combine: reverse(backward) + forward
            let mut pts: Vec<Point2D> = Vec::new();
            for &(px, py) in points_backward.iter().rev().skip(1) {
                pts.push(Point2D::new(px, py));
            }
            // seed point
            let (sx, sy) = sub_pixel_positions[idx];
            pts.push(Point2D::new(sx, sy));
            // forward (skip seed which is first element)
            for &(px, py) in points_forward.iter().skip(1) {
                pts.push(Point2D::new(px, py));
            }

            if pts.is_empty() {
                let (sx, sy) = sub_pixel_positions[idx];
                pts.push(Point2D::new(sx, sy));
            }

            // Check closure: if first and last are neighbours
            let closed = if pts.len() > 2 {
                let d = pts.first().unwrap().distance_to(pts.last().unwrap());
                d < 1.5
            } else {
                false
            };

            contours.push(HContour::from_points(pts, closed));
        }
    }

    contours
}

/// Trace edge pixels in one direction from a seed, returning sub-pixel
/// positions in order.
fn trace_direction(
    edge_map: &[bool],
    sub_pixel_positions: &[(f64, f64)],
    used: &mut [bool],
    start_x: u32,
    start_y: u32,
    w: u32,
    h: u32,
    offsets: &[(i32, i32); 8],
) -> Vec<(f64, f64)> {
    let mut result = Vec::new();
    let mut cx = start_x;
    let mut cy = start_y;

    loop {
        let idx = (cy * w + cx) as usize;
        used[idx] = true;
        result.push(sub_pixel_positions[idx]);

        // Find best unused neighbour
        let mut best: Option<(u32, u32)> = None;
        let mut best_mag = -1.0f64;

        for &(dx, dy) in offsets.iter() {
            let nx = cx as i32 + dx;
            let ny = cy as i32 + dy;
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                continue;
            }
            let nidx = (ny as u32 * w + nx as u32) as usize;
            if edge_map[nidx] && !used[nidx] {
                // For simplicity, we don't have magnitude here, so just pick
                // any unused neighbour (prefer diagonal continuation, but any
                // connected neighbour is fine).
                // We use a simple heuristic: prefer neighbours with more edge
                // neighbours themselves (higher connectivity → more likely on
                // the contour spine).
                let mut score = 0.0f64;
                for &(dx2, dy2) in offsets.iter() {
                    let nx2 = nx + dx2;
                    let ny2 = ny + dy2;
                    if nx2 >= 0 && ny2 >= 0 && nx2 < w as i32 && ny2 < h as i32 {
                        let nidx2 = (ny2 as u32 * w + nx2 as u32) as usize;
                        if edge_map[nidx2] && !used[nidx2] {
                            score += 1.0;
                        }
                    }
                }
                if score > best_mag || best.is_none() {
                    best_mag = score;
                    best = Some((nx as u32, ny as u32));
                }
            }
        }

        match best {
            Some((nx, ny)) => {
                cx = nx;
                cy = ny;
            }
            None => break,
        }
    }

    result
}

/// Bilinear interpolation on an f64 buffer.
fn bilinear_f64(buf: &[f64], w: u32, h: u32, x: f64, y: f64) -> f64 {
    let x0 = (x.floor() as i32).clamp(0, w as i32 - 1) as u32;
    let y0 = (y.floor() as i32).clamp(0, h as i32 - 1) as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let fx = fx.clamp(0.0, 1.0);
    let fy = fy.clamp(0.0, 1.0);

    let v00 = buf[(y0 * w + x0) as usize];
    let v10 = buf[(y0 * w + x1) as usize];
    let v01 = buf[(y1 * w + x0) as usize];
    let v11 = buf[(y1 * w + x1) as usize];

    v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
}

/// Link marching-squares segments into ordered contours by matching
/// endpoints (within a small tolerance).
fn link_segments(segments: &[((f64, f64), (f64, f64))]) -> Vec<HContour> {
    if segments.is_empty() {
        return Vec::new();
    }

    let eps = 1e-9;
    let mut used = vec![false; segments.len()];
    let mut contours: Vec<HContour> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;

        let mut chain: Vec<(f64, f64)> = vec![segments[start_idx].0, segments[start_idx].1];

        // Extend forward (matching the tail)
        loop {
            let tail = *chain.last().unwrap();
            let mut found = false;
            for i in 0..segments.len() {
                if used[i] {
                    continue;
                }
                let (a, b) = segments[i];
                if dist2(tail, a) < eps {
                    used[i] = true;
                    chain.push(b);
                    found = true;
                    break;
                } else if dist2(tail, b) < eps {
                    used[i] = true;
                    chain.push(a);
                    found = true;
                    break;
                }
            }
            if !found {
                break;
            }
        }

        // Extend backward (matching the head)
        loop {
            let head = *chain.first().unwrap();
            let mut found = false;
            for i in 0..segments.len() {
                if used[i] {
                    continue;
                }
                let (a, b) = segments[i];
                if dist2(head, a) < eps {
                    used[i] = true;
                    chain.insert(0, b);
                    found = true;
                    break;
                } else if dist2(head, b) < eps {
                    used[i] = true;
                    chain.insert(0, a);
                    found = true;
                    break;
                }
            }
            if !found {
                break;
            }
        }

        let closed = chain.len() > 2 && dist2(*chain.first().unwrap(), *chain.last().unwrap()) < eps;
        let points: Vec<Point2D> = chain.iter().map(|&(x, y)| Point2D::new(x, y)).collect();
        contours.push(HContour::from_points(points, closed));
    }

    contours
}

#[inline]
fn dist2(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a synthetic Mono8 image.
    fn make_image(w: u32, h: u32, fill: impl Fn(u32, u32) -> u8) -> HImage {
        let stride = w;
        let mut data = vec![0u8; (stride * h) as usize];
        for y in 0..h {
            for x in 0..w {
                data[(y * stride + x) as usize] = fill(x, y);
            }
        }
        HImage::new(&data, w, h, stride, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_vertical_edge_sub_pix() {
        // Left half = 0, right half = 255, edge at column 50
        let img = make_image(100, 100, |x, _y| if x < 50 { 0 } else { 255 });
        let contours = edges_sub_pix(&img, 1.0, 10.0, 30.0).unwrap();

        assert!(!contours.is_empty(), "should detect at least one contour");

        // All sub-pixel x positions should be near column 50
        for c in contours.contours() {
            for pt in c.points() {
                assert!(
                    (pt.x - 50.0).abs() < 3.0,
                    "edge x={:.2} should be near 50.0",
                    pt.x
                );
            }
        }
    }

    #[test]
    fn test_diagonal_edge() {
        // Diagonal edge: below the line y=x → 0, above → 255
        let img = make_image(80, 80, |x, y| if x > y { 255 } else { 0 });
        let contours = edges_sub_pix(&img, 1.0, 10.0, 30.0).unwrap();
        assert!(
            !contours.is_empty(),
            "should detect diagonal edge contour(s)"
        );
        // The contour should roughly follow y ≈ x
        let total_points: usize = contours.contours().iter().map(|c| c.len()).sum();
        assert!(
            total_points > 10,
            "diagonal contour should have a reasonable number of points (got {})",
            total_points
        );
    }

    #[test]
    fn test_threshold_sub_pix_gradient() {
        // Horizontal gradient: pixel value = x * 255 / (w-1)
        // Threshold at 128 → iso-line should be near x ≈ 50.1 (for w=100)
        let w = 100u32;
        let img = make_image(w, 60, |x, _y| {
            ((x as f64 / (w - 1) as f64) * 255.0) as u8
        });
        let contours = threshold_sub_pix(&img, 128.0).unwrap();
        assert!(
            !contours.is_empty(),
            "should find iso-line contour at threshold=128"
        );

        // Expected x position: solve x*255/99 = 128  → x ≈ 49.6
        let expected_x = 128.0 * 99.0 / 255.0;
        for c in contours.contours() {
            for pt in c.points() {
                assert!(
                    (pt.x - expected_x).abs() < 2.0,
                    "iso-line x={:.2} should be near {:.2}",
                    pt.x,
                    expected_x
                );
            }
        }
    }

    #[test]
    fn test_edges_sub_pix_canny() {
        let img = make_image(100, 100, |x, _y| if x < 50 { 0 } else { 255 });
        let contours = edges_sub_pix_canny(&img, 1.0, 50.0, 100.0).unwrap();
        assert!(
            !contours.is_empty(),
            "Canny-based sub-pix should detect edges"
        );
        let total_points: usize = contours.contours().iter().map(|c| c.len()).sum();
        assert!(
            total_points > 10,
            "should have reasonable point count (got {})",
            total_points
        );
    }

    #[test]
    fn test_rejects_non_mono8() {
        let img = HImage::zeros(10, 10, PixelFormat::Rgb24).unwrap();
        assert!(edges_sub_pix(&img, 1.0, 10.0, 30.0).is_err());
        assert!(threshold_sub_pix(&img, 128.0).is_err());
    }

    #[test]
    fn test_invalid_params() {
        let img = HImage::zeros(10, 10, PixelFormat::Mono8).unwrap();
        assert!(edges_sub_pix(&img, -1.0, 10.0, 30.0).is_err());
        assert!(edges_sub_pix(&img, 1.0, 50.0, 30.0).is_err()); // low > high
    }
}
