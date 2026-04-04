//! Template matching algorithms: NCC and Shape-Based Matching
//!
//! - `NccModel`: Normalized Cross-Correlation matching with optional rotation search.
//! - `ShapeModel`: Edge direction-based shape matching with rotation and scale search.

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HContour, HImage, HResult, HalconError, PixelFormat, Point2D};
use opencv::core::{
    self, Mat, MatTraitConst, Point, Scalar, Size, CV_64FC1, BORDER_DEFAULT,
};
use opencv::imgproc;
use opencv::prelude::MatTrait;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// MatchResult
// ---------------------------------------------------------------------------

/// Result of a template match.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchResult {
    /// Center row of the match.
    pub row: f64,
    /// Center column of the match.
    pub col: f64,
    /// Rotation angle in radians (0 for plain NCC).
    pub angle: f64,
    /// Scale factor (1.0 for NCC).
    pub scale: f64,
    /// Match quality in [0, 1].
    pub score: f64,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build gradient magnitude and direction maps from a Mono8 image using Sobel.
///
/// Returns `(magnitude, direction, width, height)` where both vectors are
/// row-major with `width * height` elements.
pub fn build_gradient_map(image: &HImage) -> HResult<(Vec<f64>, Vec<f64>, u32, u32)> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "build_gradient_map requires Mono8 image".into(),
        ));
    }

    let src = himage_to_mat(image)?;

    let mut dx = Mat::default();
    let mut dy = Mat::default();

    imgproc::sobel(&src, &mut dx, CV_64FC1, 1, 0, 3, 1.0, 0.0, BORDER_DEFAULT)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    imgproc::sobel(&src, &mut dy, CV_64FC1, 0, 1, 3, 1.0, 0.0, BORDER_DEFAULT)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let w = image.width();
    let h = image.height();
    let n = (w * h) as usize;
    let mut magnitude = vec![0.0f64; n];
    let mut direction = vec![0.0f64; n];

    for r in 0..h as i32 {
        for c in 0..w as i32 {
            let gx: f64 = *dx
                .at_2d(r, c)
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;
            let gy: f64 = *dy
                .at_2d(r, c)
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;
            let idx = r as usize * w as usize + c as usize;
            magnitude[idx] = (gx * gx + gy * gy).sqrt();
            direction[idx] = gy.atan2(gx);
        }
    }

    Ok((magnitude, direction, w, h))
}

/// Suppress overlapping detections: keep only the best-scoring result within
/// `min_distance` pixels of each other.
pub fn non_max_suppression(results: &[MatchResult], min_distance: f64) -> Vec<MatchResult> {
    let mut sorted: Vec<MatchResult> = results.to_vec();
    sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

    let mut kept: Vec<MatchResult> = Vec::new();
    let dist_sq = min_distance * min_distance;

    for r in &sorted {
        let dominated = kept.iter().any(|k| {
            let dr = r.row - k.row;
            let dc = r.col - k.col;
            dr * dr + dc * dc < dist_sq
        });
        if !dominated {
            kept.push(r.clone());
        }
    }
    kept
}

// ---------------------------------------------------------------------------
// NccModel
// ---------------------------------------------------------------------------

/// Normalized Cross-Correlation template matching model.
pub struct NccModel {
    template: HImage,
    #[allow(dead_code)]
    num_levels: u32,
    angle_start: f64,
    angle_extent: f64,
    angle_step: f64,
}

impl NccModel {
    /// Create a new NCC model from a Mono8 template image.
    pub fn new(
        template: &HImage,
        num_levels: u32,
        angle_start: f64,
        angle_extent: f64,
        angle_step: f64,
    ) -> HResult<Self> {
        if template.format() != PixelFormat::Mono8 {
            return Err(HalconError::UnsupportedFormat(
                "NccModel requires Mono8 template".into(),
            ));
        }

        let step = if angle_step <= 0.0 && angle_extent.abs() > 0.0 {
            // Default: about 1 degree
            (PI / 180.0).min(angle_extent.abs())
        } else {
            angle_step
        };

        Ok(Self {
            template: template.clone(),
            num_levels,
            angle_start,
            angle_extent,
            angle_step: step,
        })
    }

    /// Find instances of the template in `image`.
    ///
    /// Returns up to `max_matches` results with score >= `min_score`, sorted by
    /// score descending.
    pub fn find(
        &self,
        image: &HImage,
        min_score: f64,
        max_matches: usize,
    ) -> HResult<Vec<MatchResult>> {
        if image.format() != PixelFormat::Mono8 {
            return Err(HalconError::UnsupportedFormat(
                "NccModel::find requires Mono8 image".into(),
            ));
        }

        let src_mat = himage_to_mat(image)?;
        let tmpl_mat = himage_to_mat(&self.template)?;

        let tw = self.template.width() as f64;
        let th = self.template.height() as f64;
        let half_w = tw / 2.0;
        let half_h = th / 2.0;

        let mut all_results: Vec<MatchResult> = Vec::new();

        // Generate rotation angles
        let angles = if self.angle_extent.abs() < 1e-12 {
            vec![self.angle_start]
        } else {
            let n = ((self.angle_extent.abs() / self.angle_step).round() as usize).max(1);
            (0..=n)
                .map(|i| self.angle_start + self.angle_extent * i as f64 / n as f64)
                .collect::<Vec<_>>()
        };

        for &angle in &angles {
            // Rotate the template if needed
            let rotated = if angle.abs() < 1e-12 {
                tmpl_mat.clone()
            } else {
                let center_f = core::Point2f::new(half_w as f32, half_h as f32);
                let rot_mat = imgproc::get_rotation_matrix_2d(
                    center_f,
                    angle.to_degrees(),
                    1.0,
                )
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;

                // Compute new bounding size
                let cos_a = angle.cos().abs();
                let sin_a = angle.sin().abs();
                let new_w = (tw * cos_a + th * sin_a).ceil() as i32;
                let new_h = (tw * sin_a + th * cos_a).ceil() as i32;

                // Adjust translation in rotation matrix
                let mut rot_clone = rot_mat.clone();
                let tx: f64 = *rot_clone
                    .at_2d::<f64>(0, 2)
                    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
                let ty: f64 = *rot_clone
                    .at_2d::<f64>(1, 2)
                    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
                *rot_clone
                    .at_2d_mut::<f64>(0, 2)
                    .map_err(|e| HalconError::OpenCv(e.to_string()))? =
                    tx + (new_w as f64 - tw) / 2.0;
                *rot_clone
                    .at_2d_mut::<f64>(1, 2)
                    .map_err(|e| HalconError::OpenCv(e.to_string()))? =
                    ty + (new_h as f64 - th) / 2.0;

                let mut dst = Mat::default();
                imgproc::warp_affine(
                    &tmpl_mat,
                    &mut dst,
                    &rot_clone,
                    Size::new(new_w, new_h),
                    imgproc::INTER_LINEAR,
                    core::BORDER_CONSTANT,
                    Scalar::all(0.0),
                )
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;
                dst
            };

            let rtw = rotated.cols();
            let rth = rotated.rows();
            if rtw > src_mat.cols() || rth > src_mat.rows() {
                continue; // rotated template larger than image — skip
            }

            // Run matchTemplate TM_CCOEFF_NORMED
            let mut result = Mat::default();
            imgproc::match_template(
                &src_mat,
                &rotated,
                &mut result,
                imgproc::TM_CCOEFF_NORMED,
                &Mat::default(),
            )
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;

            // Extract peaks above min_score
            let res_w = result.cols();
            let res_h = result.rows();

            for ry in 0..res_h {
                for rx in 0..res_w {
                    let score: f32 = *result
                        .at_2d(ry, rx)
                        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
                    if score as f64 >= min_score {
                        // Match center in the original image
                        let center_col = rx as f64 + rtw as f64 / 2.0;
                        let center_row = ry as f64 + rth as f64 / 2.0;
                        all_results.push(MatchResult {
                            row: center_row,
                            col: center_col,
                            angle,
                            scale: 1.0,
                            score: score as f64,
                        });
                    }
                }
            }
        }

        // Non-maximum suppression using the template diagonal as min distance
        let diag = (tw * tw + th * th).sqrt() / 2.0;
        let mut results = non_max_suppression(&all_results, diag.max(5.0));
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(max_matches);

        Ok(results)
    }
}

// ---------------------------------------------------------------------------
// ShapeModel
// ---------------------------------------------------------------------------

/// Shape-based matching model using edge direction features.
pub struct ShapeModel {
    /// Edge point coordinates relative to model center.
    edge_points: Vec<Point2D>,
    /// Edge direction at each point (radians).
    edge_directions: Vec<f64>,
    /// Center of the model.
    #[allow(dead_code)]
    model_center: Point2D,
    /// Pyramid levels (reserved for future multi-resolution).
    #[allow(dead_code)]
    num_levels: u32,
    angle_start: f64,
    angle_extent: f64,
    angle_step: f64,
    scale_min: f64,
    scale_max: f64,
    scale_step: f64,
}

impl ShapeModel {
    /// Create a shape model from a Mono8 template image.
    ///
    /// Edges are extracted with Canny; gradient directions come from Sobel.
    /// `min_contrast` controls the minimum gradient magnitude to keep a point.
    pub fn new(
        template: &HImage,
        num_levels: u32,
        angle_start: f64,
        angle_extent: f64,
        angle_step: f64,
        scale_min: f64,
        scale_max: f64,
        scale_step: f64,
        min_contrast: f64,
    ) -> HResult<Self> {
        if template.format() != PixelFormat::Mono8 {
            return Err(HalconError::UnsupportedFormat(
                "ShapeModel requires Mono8 template".into(),
            ));
        }

        let (magnitude, direction, w, h) = build_gradient_map(template)?;

        let cx = w as f64 / 2.0;
        let cy = h as f64 / 2.0;

        let mut edge_points = Vec::new();
        let mut edge_directions = Vec::new();

        for r in 0..h {
            for c in 0..w {
                let idx = r as usize * w as usize + c as usize;
                if magnitude[idx] >= min_contrast {
                    edge_points.push(Point2D::new(c as f64 - cx, r as f64 - cy));
                    edge_directions.push(direction[idx]);
                }
            }
        }

        if edge_points.is_empty() {
            return Err(HalconError::InvalidParameter(
                "No edge points extracted (min_contrast too high or template blank)".into(),
            ));
        }

        let a_step = if angle_step <= 0.0 && angle_extent.abs() > 0.0 {
            (PI / 180.0).min(angle_extent.abs())
        } else if angle_step <= 0.0 {
            PI / 180.0
        } else {
            angle_step
        };

        let s_step = if scale_step <= 0.0 && (scale_max - scale_min).abs() > 1e-12 {
            0.05_f64.min((scale_max - scale_min).abs())
        } else if scale_step <= 0.0 {
            0.05
        } else {
            scale_step
        };

        Ok(Self {
            edge_points,
            edge_directions,
            model_center: Point2D::new(cx, cy),
            num_levels,
            angle_start,
            angle_extent,
            angle_step: a_step,
            scale_min,
            scale_max,
            scale_step: s_step,
        })
    }

    /// Create a shape model from a contour.
    ///
    /// Directions are computed from consecutive point tangent vectors.
    pub fn from_contour(
        contour: &HContour,
        num_levels: u32,
        angle_start: f64,
        angle_extent: f64,
        angle_step: f64,
        scale_min: f64,
        scale_max: f64,
        scale_step: f64,
    ) -> HResult<Self> {
        let pts = contour.points();
        if pts.len() < 2 {
            return Err(HalconError::InvalidParameter(
                "Contour needs at least 2 points".into(),
            ));
        }

        let centroid = contour.centroid().ok_or_else(|| {
            HalconError::InvalidParameter("Cannot compute centroid of empty contour".into())
        })?;

        let mut edge_points = Vec::with_capacity(pts.len());
        let mut edge_directions = Vec::with_capacity(pts.len());

        for i in 0..pts.len() {
            let next = if i + 1 < pts.len() {
                i + 1
            } else if contour.is_closed() {
                0
            } else {
                // For the last point of an open contour, re-use previous direction
                edge_points.push(Point2D::new(
                    pts[i].x - centroid.x,
                    pts[i].y - centroid.y,
                ));
                if let Some(last_dir) = edge_directions.last() {
                    edge_directions.push(*last_dir);
                } else {
                    edge_directions.push(0.0);
                }
                continue;
            };

            let dx = pts[next].x - pts[i].x;
            let dy = pts[next].y - pts[i].y;
            // Edge direction is perpendicular to tangent
            let dir = dy.atan2(dx) + PI / 2.0;
            edge_points.push(Point2D::new(
                pts[i].x - centroid.x,
                pts[i].y - centroid.y,
            ));
            edge_directions.push(dir);
        }

        let a_step = if angle_step <= 0.0 && angle_extent.abs() > 0.0 {
            (PI / 180.0).min(angle_extent.abs())
        } else if angle_step <= 0.0 {
            PI / 180.0
        } else {
            angle_step
        };

        let s_step = if scale_step <= 0.0 && (scale_max - scale_min).abs() > 1e-12 {
            0.05_f64.min((scale_max - scale_min).abs())
        } else if scale_step <= 0.0 {
            0.05
        } else {
            scale_step
        };

        Ok(Self {
            edge_points,
            edge_directions,
            model_center: centroid,
            num_levels,
            angle_start,
            angle_extent,
            angle_step: a_step,
            scale_min,
            scale_max,
            scale_step: s_step,
        })
    }

    /// Find instances of the shape model in `image`.
    ///
    /// Uses a coarse-to-fine strategy:
    /// 1. Coarse grid search with a sub-sampled set of model points.
    /// 2. Refine top candidates with all model points.
    /// 3. Non-maximum suppression.
    pub fn find(
        &self,
        image: &HImage,
        min_score: f64,
        max_matches: usize,
    ) -> HResult<Vec<MatchResult>> {
        if image.format() != PixelFormat::Mono8 {
            return Err(HalconError::UnsupportedFormat(
                "ShapeModel::find requires Mono8 image".into(),
            ));
        }

        let (img_mag, img_dir, img_w, img_h) = build_gradient_map(image)?;

        let n_total = self.edge_points.len();

        // Sub-sample model points for coarse search (every Nth point, at most ~200)
        let coarse_step = (n_total / 200).max(1);
        let coarse_indices: Vec<usize> = (0..n_total).step_by(coarse_step).collect();

        // Generate (angle, scale) combinations
        let angles = if self.angle_extent.abs() < 1e-12 {
            vec![self.angle_start]
        } else {
            let n =
                ((self.angle_extent.abs() / self.angle_step).round() as usize).max(1);
            (0..=n)
                .map(|i| self.angle_start + self.angle_extent * i as f64 / n as f64)
                .collect::<Vec<_>>()
        };

        let scales = if (self.scale_max - self.scale_min).abs() < 1e-12 {
            vec![self.scale_min]
        } else {
            let n =
                (((self.scale_max - self.scale_min).abs() / self.scale_step).round() as usize)
                    .max(1);
            (0..=n)
                .map(|i| self.scale_min + (self.scale_max - self.scale_min) * i as f64 / n as f64)
                .collect::<Vec<_>>()
        };

        // Compute bounding radius of model for margin
        let model_radius = self
            .edge_points
            .iter()
            .map(|p| (p.x * p.x + p.y * p.y).sqrt())
            .fold(0.0f64, f64::max);

        // Coarse grid step: 4 pixels
        let grid_step: i32 = 4;

        // Coarse threshold (lower than min_score to avoid missing candidates)
        let coarse_threshold = (min_score - 0.15).max(0.1);

        let mut candidates: Vec<MatchResult> = Vec::new();

        for &angle in &angles {
            let cos_a = angle.cos();
            let sin_a = angle.sin();

            for &scale in &scales {
                let margin = (model_radius * scale).ceil() as i32 + 1;
                let y_min = margin;
                let y_max = img_h as i32 - margin;
                let x_min = margin;
                let x_max = img_w as i32 - margin;

                if y_min >= y_max || x_min >= x_max {
                    continue;
                }

                // Pre-transform coarse model points and directions
                let coarse_transformed: Vec<(f64, f64, f64)> = coarse_indices
                    .iter()
                    .map(|&i| {
                        let px = self.edge_points[i].x * scale;
                        let py = self.edge_points[i].y * scale;
                        let tx = px * cos_a - py * sin_a;
                        let ty = px * sin_a + py * cos_a;
                        let td = self.edge_directions[i] + angle;
                        (tx, ty, td)
                    })
                    .collect();

                let _n_coarse = coarse_transformed.len() as f64;

                let mut row = y_min;
                while row < y_max {
                    let mut col = x_min;
                    while col < x_max {
                        // Evaluate score at (row, col)
                        let score = self.evaluate_score_subset(
                            &coarse_transformed,
                            col as f64,
                            row as f64,
                            &img_dir,
                            &img_mag,
                            img_w,
                            img_h,
                        );

                        if score >= coarse_threshold {
                            candidates.push(MatchResult {
                                row: row as f64,
                                col: col as f64,
                                angle,
                                scale,
                                score,
                            });
                        }

                        col += grid_step;
                    }
                    row += grid_step;
                }
            }
        }

        // Sort coarse candidates and keep top ones for refinement
        candidates
            .sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let refine_count = (max_matches * 20).min(candidates.len());
        candidates.truncate(refine_count);

        // Refine: search ±grid_step around each coarse candidate with all points
        let mut refined: Vec<MatchResult> = Vec::new();

        for c in &candidates {
            let cos_a = c.angle.cos();
            let sin_a = c.angle.sin();

            // Pre-transform ALL model points for this (angle, scale)
            let all_transformed: Vec<(f64, f64, f64)> = (0..n_total)
                .map(|i| {
                    let px = self.edge_points[i].x * c.scale;
                    let py = self.edge_points[i].y * c.scale;
                    let tx = px * cos_a - py * sin_a;
                    let ty = px * sin_a + py * cos_a;
                    let td = self.edge_directions[i] + c.angle;
                    (tx, ty, td)
                })
                .collect();

            let mut best_score = 0.0f64;
            let mut best_row = c.row;
            let mut best_col = c.col;

            for dy in -grid_step..=grid_step {
                for dx in -grid_step..=grid_step {
                    let ry = c.row + dy as f64;
                    let rx = c.col + dx as f64;

                    let score = self.evaluate_score_subset(
                        &all_transformed,
                        rx,
                        ry,
                        &img_dir,
                        &img_mag,
                        img_w,
                        img_h,
                    );

                    if score > best_score {
                        best_score = score;
                        best_row = ry;
                        best_col = rx;
                    }
                }
            }

            if best_score >= min_score {
                refined.push(MatchResult {
                    row: best_row,
                    col: best_col,
                    angle: c.angle,
                    scale: c.scale,
                    score: best_score,
                });
            }
        }

        // NMS and final sort
        let nms_dist = (model_radius * 0.5).max(5.0);
        let mut results = non_max_suppression(&refined, nms_dist);
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(max_matches);

        Ok(results)
    }

    /// Evaluate the shape match score at position (cx, cy) using pre-transformed
    /// model points/directions.
    ///
    /// `transformed` is a slice of `(dx, dy, direction)` already rotated+scaled.
    /// Score = (1/N) * sum( cos(model_dir - image_dir) ) over points that land on
    /// strong edges.
    fn evaluate_score_subset(
        &self,
        transformed: &[(f64, f64, f64)],
        cx: f64,
        cy: f64,
        img_dir: &[f64],
        img_mag: &[f64],
        img_w: u32,
        img_h: u32,
    ) -> f64 {
        let n = transformed.len();
        if n == 0 {
            return 0.0;
        }

        let mut sum = 0.0f64;
        let mut count = 0usize;
        let w = img_w as usize;

        for &(dx, dy, model_dir) in transformed {
            let ix = (cx + dx).round() as i64;
            let iy = (cy + dy).round() as i64;

            if ix < 0 || iy < 0 || ix >= img_w as i64 || iy >= img_h as i64 {
                continue;
            }

            let idx = iy as usize * w + ix as usize;

            // Only consider points with meaningful gradient
            if img_mag[idx] < 5.0 {
                // Penalize — this point has no edge in the image
                // We still count it to normalize correctly
                count += 1;
                // sum += 0 (no contribution)
                continue;
            }

            let diff = model_dir - img_dir[idx];
            sum += diff.cos(); // cos(a - b) = dot-product of unit direction vectors
            count += 1;
        }

        if count == 0 {
            return 0.0;
        }

        // Normalize by total expected points, not just the ones in-bounds,
        // so models partially out of the image get penalized.
        sum / n as f64
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::{HImage, PixelFormat, Point2D, HContour};

    /// Helper: create a Mono8 image filled with a single value.
    fn make_gray_image(width: u32, height: u32, value: u8) -> HImage {
        let stride = width;
        let data = vec![value; (stride * height) as usize];
        HImage::new(&data, width, height, stride, PixelFormat::Mono8).unwrap()
    }

    /// Helper: draw a filled white rectangle on a gray image.
    fn draw_rect(img: &mut HImage, x: u32, y: u32, w: u32, h: u32, value: u8) {
        let img_w = img.width();
        let img_h = img.height();
        let data = img.data_mut();
        for r in y..(y + h).min(img_h) {
            for c in x..(x + w).min(img_w) {
                data[r as usize * img_w as usize + c as usize] = value;
            }
        }
    }

    /// Helper: draw a filled circle on a gray image.
    fn draw_circle(img: &mut HImage, cx: u32, cy: u32, radius: u32, value: u8) {
        let img_w = img.width();
        let img_h = img.height();
        let data = img.data_mut();
        let r2 = (radius * radius) as i64;
        for r in 0..img_h {
            for c in 0..img_w {
                let dr = r as i64 - cy as i64;
                let dc = c as i64 - cx as i64;
                if dr * dr + dc * dc <= r2 {
                    data[r as usize * img_w as usize + c as usize] = value;
                }
            }
        }
    }

    // ----- NCC tests -----

    #[test]
    fn test_ncc_basic_find() {
        // Create a 200x200 dark image, paste a bright square with dark border
        // at position (row=80, col=60). The template has the same pattern.
        let mut scene = make_gray_image(200, 200, 30);
        draw_rect(&mut scene, 60, 80, 30, 30, 220);

        // Template: 40x40 with dark border, bright 30x30 center
        // This matches the scene region around the pasted square.
        let mut tmpl = make_gray_image(40, 40, 30);
        draw_rect(&mut tmpl, 5, 5, 30, 30, 220);

        let model = NccModel::new(&tmpl, 1, 0.0, 0.0, 0.0).unwrap();
        let results = model.find(&scene, 0.8, 5).unwrap();

        assert!(!results.is_empty(), "Should find at least one match");
        let best = &results[0];
        // The template center aligns when the pattern matches:
        // scene square at (col=60..90, row=80..110), scene pattern center at (75, 95)
        // template square at (col=5..35, row=5..35), template center at (20, 20)
        // matchTemplate top-left result = scene_center - template_center = (55, 75)
        // our center = top_left + template_size/2 = (55+20, 75+20) = (75, 95)
        assert!(
            (best.row - 95.0).abs() < 5.0,
            "Row mismatch: expected ~95, got {}",
            best.row
        );
        assert!(
            (best.col - 75.0).abs() < 5.0,
            "Col mismatch: expected ~75, got {}",
            best.col
        );
        assert!(best.score > 0.8, "Score should be high, got {}", best.score);
    }

    #[test]
    fn test_ncc_multiple_matches() {
        // Place the same pattern at two locations — template has contrast
        let mut scene = make_gray_image(300, 300, 20);
        draw_rect(&mut scene, 50, 50, 30, 30, 200);
        draw_rect(&mut scene, 200, 180, 30, 30, 200);

        // Template with border for contrast
        let mut tmpl = make_gray_image(40, 40, 20);
        draw_rect(&mut tmpl, 5, 5, 30, 30, 200);

        let model = NccModel::new(&tmpl, 1, 0.0, 0.0, 0.0).unwrap();
        let results = model.find(&scene, 0.8, 10).unwrap();

        assert!(
            results.len() >= 2,
            "Should find 2 matches, found {}",
            results.len()
        );
    }

    #[test]
    fn test_ncc_no_match() {
        // Template completely different from scene
        let scene = make_gray_image(200, 200, 128);
        let tmpl = make_gray_image(30, 30, 128);

        let model = NccModel::new(&tmpl, 1, 0.0, 0.0, 0.0).unwrap();
        // With a uniform template, NCC should not produce high scores
        // (the denominator normalizes the template). matchTemplate may produce NaN
        // or low scores; we mainly check it doesn't crash.
        let results = model.find(&scene, 0.99, 5).unwrap();
        // uniform template against uniform image — correlation is undefined/0
        // Just verify no crash.
        let _ = results;
    }

    // ----- Shape model tests -----

    #[test]
    fn test_shape_model_basic() {
        // Create template: white rectangle on black
        let mut tmpl = make_gray_image(40, 40, 0);
        draw_rect(&mut tmpl, 5, 5, 30, 30, 255);

        // Create scene: same rectangle at a known position
        let mut scene = make_gray_image(200, 200, 0);
        draw_rect(&mut scene, 80, 60, 30, 30, 255);

        let model = ShapeModel::new(
            &tmpl,
            1,
            0.0,
            0.0,
            0.0, // no rotation
            1.0,
            1.0,
            0.0, // no scale variation
            30.0, // min_contrast
        )
        .unwrap();

        let results = model.find(&scene, 0.5, 5).unwrap();
        assert!(!results.is_empty(), "ShapeModel should find the rectangle");
        let best = &results[0];
        // Expected center: col ~ 80 + 15 = 95, row ~ 60 + 15 = 75
        assert!(
            (best.col - 95.0).abs() < 8.0,
            "Col mismatch: expected ~95, got {}",
            best.col
        );
        assert!(
            (best.row - 75.0).abs() < 8.0,
            "Row mismatch: expected ~75, got {}",
            best.row
        );
        assert!(best.score > 0.4, "Score too low: {}", best.score);
    }

    #[test]
    fn test_shape_model_circle() {
        // Template: circle
        let mut tmpl = make_gray_image(60, 60, 0);
        draw_circle(&mut tmpl, 30, 30, 20, 255);

        // Scene: same circle at known location
        let mut scene = make_gray_image(250, 250, 0);
        draw_circle(&mut scene, 130, 100, 20, 255);

        let model = ShapeModel::new(
            &tmpl,
            1,
            0.0,
            0.0,
            0.0, // no rotation
            1.0,
            1.0,
            0.0, // no scale
            30.0,
        )
        .unwrap();

        let results = model.find(&scene, 0.4, 5).unwrap();
        assert!(
            !results.is_empty(),
            "ShapeModel should find the circle"
        );
        let best = &results[0];
        assert!(
            (best.col - 130.0).abs() < 8.0,
            "Col mismatch: expected ~130, got {}",
            best.col
        );
        assert!(
            (best.row - 100.0).abs() < 8.0,
            "Row mismatch: expected ~100, got {}",
            best.row
        );
    }

    #[test]
    fn test_shape_model_from_contour() {
        // Build a square contour
        let contour = HContour::from_points(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(30.0, 0.0),
                Point2D::new(30.0, 30.0),
                Point2D::new(0.0, 30.0),
            ],
            true,
        );

        let model = ShapeModel::from_contour(
            &contour, 1, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0,
        )
        .unwrap();

        assert_eq!(model.edge_points.len(), 4);
        assert_eq!(model.edge_directions.len(), 4);
    }

    #[test]
    fn test_non_max_suppression() {
        let results = vec![
            MatchResult { row: 10.0, col: 10.0, angle: 0.0, scale: 1.0, score: 0.9 },
            MatchResult { row: 12.0, col: 12.0, angle: 0.0, scale: 1.0, score: 0.85 },
            MatchResult { row: 100.0, col: 100.0, angle: 0.0, scale: 1.0, score: 0.8 },
        ];

        let kept = non_max_suppression(&results, 5.0);
        assert_eq!(kept.len(), 2, "Should suppress one overlapping result");
        assert!((kept[0].score - 0.9).abs() < 1e-6);
        assert!((kept[1].score - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_build_gradient_map() {
        // A simple image with a vertical edge
        let mut img = make_gray_image(50, 50, 0);
        draw_rect(&mut img, 20, 0, 30, 50, 200);

        let (mag, dir, w, h) = build_gradient_map(&img).unwrap();
        assert_eq!(w, 50);
        assert_eq!(h, 50);
        assert_eq!(mag.len(), 2500);
        assert_eq!(dir.len(), 2500);

        // At the vertical edge (col ~20), magnitude should be high
        let edge_mag = mag[25 * 50 + 20]; // row 25, col 20
        assert!(edge_mag > 10.0, "Edge magnitude should be significant, got {}", edge_mag);
    }
}
