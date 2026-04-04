//! Industrial OCR (Optical Character Recognition) module
//!
//! Feature-based OCR for reading printed text (date codes, lot numbers, part IDs)
//! from machine vision images. Uses grid-based intensity features with
//! nearest-neighbor classification.

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{connection, HImage, HRegion, HResult, HalconError, PixelFormat};
use opencv::core::{Mat, Size};
use opencv::imgproc;
use serde::{Deserialize, Serialize};

/// Grid dimensions for feature extraction (GRID_ROWS x GRID_COLS cells)
const GRID_ROWS: u32 = 4;
const GRID_COLS: u32 = 4;

/// Result of OCR recognition
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    /// Recognized text
    pub text: String,
    /// Per-character recognition details
    pub char_results: Vec<CharResult>,
}

/// Recognition result for a single character
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharResult {
    /// Recognized character
    pub character: char,
    /// Confidence score in [0, 1]
    pub confidence: f64,
    /// Bounding box as (row, col, height, width)
    pub bounding_box: (u32, u32, u32, u32),
}

/// Trained OCR model using grid-based intensity features
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrModel {
    char_templates: Vec<CharTemplate>,
    /// Normalized character width for feature extraction
    char_width: u32,
    /// Normalized character height for feature extraction
    char_height: u32,
}

/// Internal template storing a character's feature vector
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CharTemplate {
    character: char,
    features: Vec<f64>,
}

impl OcrModel {
    /// Create an empty OCR model with specified normalization size.
    ///
    /// All character images will be resized to (char_width, char_height) before
    /// feature extraction.
    pub fn new(char_width: u32, char_height: u32) -> Self {
        Self {
            char_templates: Vec::new(),
            char_width,
            char_height,
        }
    }

    /// Train the model with a single character example.
    ///
    /// Crops the region from the image, resizes to the model's normalization size,
    /// extracts grid-based intensity features, and stores the template.
    pub fn train_char(
        &mut self,
        image: &HImage,
        region: &HRegion,
        character: char,
    ) -> HResult<()> {
        let features = extract_char_features(image, region, self.char_width, self.char_height)?;
        self.char_templates.push(CharTemplate {
            character,
            features,
        });
        Ok(())
    }

    /// Train multiple characters at once (one region per character).
    ///
    /// The number of regions must match the number of characters in `text`.
    pub fn train_chars(
        &mut self,
        image: &HImage,
        regions: &[HRegion],
        text: &str,
    ) -> HResult<()> {
        let chars: Vec<char> = text.chars().collect();
        if regions.len() != chars.len() {
            return Err(HalconError::InvalidParameter(format!(
                "regions count ({}) != text length ({})",
                regions.len(),
                chars.len()
            )));
        }
        for (region, &ch) in regions.iter().zip(chars.iter()) {
            self.train_char(image, region, ch)?;
        }
        Ok(())
    }

    /// Read text from an image region.
    ///
    /// Segments the region into individual characters using connected component
    /// analysis, then classifies each character against the trained templates.
    pub fn read_text(&self, image: &HImage, region: &HRegion) -> HResult<OcrResult> {
        if self.char_templates.is_empty() {
            return Err(HalconError::InvalidParameter(
                "OCR model has no trained templates".into(),
            ));
        }

        let char_regions = segment_characters(image, region, 0.0)?;

        let mut text = String::new();
        let mut char_results = Vec::new();

        for char_region in &char_regions {
            let features =
                extract_char_features(image, char_region, self.char_width, self.char_height)?;

            let (best_char, best_confidence) = self.classify(&features);

            let bbox = char_region.bounding_box().unwrap_or((0, 0, 0, 0));
            let (r1, c1, r2, c2) = bbox;
            let height = r2.saturating_sub(r1) + 1;
            let width = c2.saturating_sub(c1) + 1;

            text.push(best_char);
            char_results.push(CharResult {
                character: best_char,
                confidence: best_confidence,
                bounding_box: (r1, c1, height, width),
            });
        }

        Ok(OcrResult { text, char_results })
    }

    /// Classify a feature vector against all templates.
    /// Returns (best_character, confidence).
    ///
    /// Uses normalized correlation (cosine similarity) for matching.
    fn classify(&self, features: &[f64]) -> (char, f64) {
        let mut best_char = '?';
        let mut best_score = f64::NEG_INFINITY;

        let feat_norm = vec_norm(features);

        for template in &self.char_templates {
            let score = if feat_norm > 1e-12 && vec_norm(&template.features) > 1e-12 {
                cosine_similarity(features, &template.features)
            } else {
                0.0
            };

            if score > best_score {
                best_score = score;
                best_char = template.character;
            }
        }

        // Clamp confidence to [0, 1]
        let confidence = best_score.clamp(0.0, 1.0);
        (best_char, confidence)
    }
}

/// Segment an image region into individual character regions.
///
/// Uses thresholding and connected component analysis, then sorts
/// components left-to-right by centroid x coordinate.
///
/// `char_width_hint` is currently reserved for future use (merge/split logic).
/// Pass 0.0 to use defaults.
pub fn segment_characters(
    image: &HImage,
    region: &HRegion,
    _char_width_hint: f64,
) -> HResult<Vec<HRegion>> {
    // Get the bounding box of the input region
    let (r1, c1, r2, c2) = region
        .bounding_box()
        .ok_or_else(|| HalconError::InvalidParameter("empty region".into()))?;

    let width = c2 - c1 + 1;
    let height = r2 - r1 + 1;

    // Crop the image to the region's bounding box
    let cropped = image.crop(c1, r1, width, height)?;

    // Threshold: use Otsu-like approach — compute mean intensity, threshold around it
    let thresh_region = compute_foreground_region(&cropped, region, r1, c1)?;

    // Connected component analysis
    let mut components = connection(&thresh_region);

    // Filter out very small components (noise)
    let total_area: u64 = components.iter().map(|c| c.area()).sum();
    let avg_area = if components.is_empty() {
        0
    } else {
        total_area / components.len() as u64
    };
    let min_area = (avg_area as f64 * 0.1).max(2.0) as u64;
    components.retain(|c| c.area() >= min_area);

    // Sort left-to-right by centroid column
    components.sort_by(|a, b| {
        let ca = a.centroid().map(|(_, col)| col).unwrap_or(0.0);
        let cb = b.centroid().map(|(_, col)| col).unwrap_or(0.0);
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });

    // Translate regions back to original image coordinates
    let result: Vec<HRegion> = components
        .into_iter()
        .map(|comp| offset_region(&comp, r1, c1))
        .collect();

    Ok(result)
}

/// Extract grid-based intensity features from a character region.
///
/// 1. Crops the region bounding box from the image
/// 2. Resizes to (width, height) using OpenCV
/// 3. Divides into a GRID_ROWS x GRID_COLS grid
/// 4. Computes mean pixel intensity per cell
/// 5. Normalizes the feature vector to unit length
pub fn extract_char_features(
    image: &HImage,
    region: &HRegion,
    width: u32,
    height: u32,
) -> HResult<Vec<f64>> {
    let (r1, c1, r2, c2) = region
        .bounding_box()
        .ok_or_else(|| HalconError::InvalidParameter("empty region for feature extraction".into()))?;

    let rw = c2 - c1 + 1;
    let rh = r2 - r1 + 1;

    // Crop the bounding box from the image
    let cropped = image.crop(c1, r1, rw, rh)?;

    // Convert to grayscale if needed
    let gray = ensure_grayscale(&cropped)?;

    // Resize to normalized dimensions using OpenCV
    let resized = resize_image(&gray, width, height)?;

    // Extract grid features
    let features = compute_grid_features(&resized, GRID_ROWS, GRID_COLS)?;

    // Normalize to unit vector
    Ok(normalize_vector(&features))
}

// --- Internal helper functions ---

/// Ensure image is Mono8 grayscale. If already Mono8, return as-is.
/// Otherwise, convert using simple luminance formula.
fn ensure_grayscale(image: &HImage) -> HResult<HImage> {
    match image.format() {
        PixelFormat::Mono8 => Ok(image.clone()),
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
            let w = image.width();
            let h = image.height();
            let bpp = image.format().bytes_per_pixel();
            let is_bgr = image.format() == PixelFormat::Bgr24;
            let mut gray = HImage::zeros(w, h, PixelFormat::Mono8)?;

            for y in 0..h {
                let src = image.row(y)?;
                let dst = gray.row_mut(y)?;
                for x in 0..w as usize {
                    let offset = x * bpp;
                    let (r, g, b) = if is_bgr {
                        (src[offset + 2], src[offset + 1], src[offset])
                    } else {
                        (src[offset], src[offset + 1], src[offset + 2])
                    };
                    // ITU-R BT.601 luminance
                    dst[x] =
                        (0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64).round() as u8;
                }
            }
            Ok(gray)
        }
        _ => Err(HalconError::UnsupportedFormat(format!(
            "OCR does not support {:?}, convert to Mono8 first",
            image.format()
        ))),
    }
}

/// Resize a Mono8 image using OpenCV's resize.
fn resize_image(image: &HImage, target_width: u32, target_height: u32) -> HResult<HImage> {
    let src_mat = himage_to_mat(image)?;
    let mut dst_mat = Mat::default();
    let size = Size::new(target_width as i32, target_height as i32);

    imgproc::resize(
        &src_mat,
        &mut dst_mat,
        size,
        0.0,
        0.0,
        imgproc::INTER_LINEAR,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&dst_mat)
}

/// Compute grid-based mean intensity features from a Mono8 image.
fn compute_grid_features(image: &HImage, grid_rows: u32, grid_cols: u32) -> HResult<Vec<f64>> {
    let w = image.width();
    let h = image.height();
    let mut features = vec![0.0f64; (grid_rows * grid_cols) as usize];

    let cell_h = h as f64 / grid_rows as f64;
    let cell_w = w as f64 / grid_cols as f64;

    for y in 0..h {
        let row_data = image.row(y)?;
        let grid_r = ((y as f64 / cell_h) as u32).min(grid_rows - 1);

        for x in 0..w as usize {
            let grid_c = ((x as f64 / cell_w) as u32).min(grid_cols - 1);
            let idx = (grid_r * grid_cols + grid_c) as usize;
            features[idx] += row_data[x] as f64;
        }
    }

    // Convert sums to means
    for gr in 0..grid_rows {
        for gc in 0..grid_cols {
            let idx = (gr * grid_cols + gc) as usize;
            let cell_y_start = (gr as f64 * cell_h) as u32;
            let cell_y_end = (((gr + 1) as f64 * cell_h) as u32).min(h);
            let cell_x_start = (gc as f64 * cell_w) as u32;
            let cell_x_end = (((gc + 1) as f64 * cell_w) as u32).min(w);
            let cell_pixels = (cell_y_end - cell_y_start) as f64 * (cell_x_end - cell_x_start) as f64;
            if cell_pixels > 0.0 {
                features[idx] /= cell_pixels;
            }
        }
    }

    Ok(features)
}

/// Compute foreground region from cropped image using intensity thresholding.
/// The returned region is in the cropped image's coordinate system.
fn compute_foreground_region(
    cropped: &HImage,
    original_region: &HRegion,
    offset_row: u32,
    offset_col: u32,
) -> HResult<HRegion> {
    let gray = ensure_grayscale(cropped)?;
    let w = gray.width();
    let h = gray.height();

    // Compute mean intensity within the region
    let mut sum: f64 = 0.0;
    let mut count: u64 = 0;

    for y in 0..h {
        let row_data = gray.row(y)?;
        for x in 0..w as usize {
            // Check if this pixel is within the original region
            if original_region.contains(y + offset_row, x as u32 + offset_col) {
                sum += row_data[x] as f64;
                count += 1;
            }
        }
    }

    if count == 0 {
        return Err(HalconError::InvalidParameter("region has no pixels in image".into()));
    }

    let mean = sum / count as f64;

    // Determine if text is dark-on-light or light-on-dark
    // by checking if more pixels are above or below mean
    let mut above = 0u64;
    let mut below = 0u64;
    for y in 0..h {
        let row_data = gray.row(y)?;
        for x in 0..w as usize {
            if original_region.contains(y + offset_row, x as u32 + offset_col) {
                if (row_data[x] as f64) < mean {
                    below += 1;
                } else {
                    above += 1;
                }
            }
        }
    }

    // Text characters are typically the minority: if fewer dark pixels,
    // text is dark-on-light background (threshold below mean).
    // Otherwise, text is light-on-dark background.
    let dark_text = below <= above;

    // Build the foreground region in cropped coordinates
    let mut runs = Vec::new();
    for y in 0..h {
        let row_data = gray.row(y)?;
        let mut x = 0u32;
        while x < w {
            let pixel = row_data[x as usize] as f64;
            let is_foreground = if dark_text {
                pixel < mean
            } else {
                pixel >= mean
            };

            if !is_foreground || !original_region.contains(y + offset_row, x + offset_col) {
                x += 1;
                continue;
            }

            let start = x;
            while x < w {
                let px = row_data[x as usize] as f64;
                let fg = if dark_text { px < mean } else { px >= mean };
                if !fg || !original_region.contains(y + offset_row, x + offset_col) {
                    break;
                }
                x += 1;
            }
            runs.push(halcon_core::Run::new(y, start, x - 1));
        }
    }

    Ok(HRegion::from_runs(runs))
}

/// Offset all runs in a region by (row_offset, col_offset).
fn offset_region(region: &HRegion, row_offset: u32, col_offset: u32) -> HRegion {
    let runs: Vec<halcon_core::Run> = region
        .runs()
        .iter()
        .map(|r| halcon_core::Run::new(r.row + row_offset, r.col_start + col_offset, r.col_end + col_offset))
        .collect();
    HRegion::from_runs(runs)
}

/// Euclidean norm of a vector.
fn vec_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Cosine similarity between two vectors.
fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = vec_norm(a);
    let nb = vec_norm(b);
    if na < 1e-12 || nb < 1e-12 {
        return 0.0;
    }
    dot / (na * nb)
}

/// Normalize a vector to unit length. Returns zero vector if input is near-zero.
fn normalize_vector(v: &[f64]) -> Vec<f64> {
    let norm = vec_norm(v);
    if norm < 1e-12 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::{HImage, HRegion, PixelFormat, Run};

    /// Helper: create a Mono8 image filled with a single value.
    fn make_uniform_image(width: u32, height: u32, value: u8) -> HImage {
        let stride = width;
        let data = vec![value; (stride * height) as usize];
        HImage::new(&data, width, height, stride, PixelFormat::Mono8).unwrap()
    }

    /// Helper: create a Mono8 image with specific pixel data.
    fn make_image_from_data(width: u32, height: u32, data: &[u8]) -> HImage {
        let stride = width;
        HImage::new(data, width, height, stride, PixelFormat::Mono8).unwrap()
    }

    /// Helper: create a rectangular character on a white background.
    /// The character is a dark block at the given position.
    fn draw_block_char(
        image_data: &mut Vec<u8>,
        width: u32,
        char_row: u32,
        char_col: u32,
        char_w: u32,
        char_h: u32,
        intensity: u8,
    ) {
        for r in char_row..char_row + char_h {
            for c in char_col..char_col + char_w {
                image_data[(r * width + c) as usize] = intensity;
            }
        }
    }

    #[test]
    fn test_feature_extraction_consistency() {
        // Create a simple pattern image
        let w = 16u32;
        let h = 16u32;
        let mut data = vec![200u8; (w * h) as usize];
        // Draw a dark square in the top-left quadrant
        for r in 0..8 {
            for c in 0..8 {
                data[(r * w + c) as usize] = 20;
            }
        }
        let image = make_image_from_data(w, h, &data);
        let region = HRegion::rectangle(0, 0, h - 1, w - 1);

        // Extract features twice — should be identical
        let f1 = extract_char_features(&image, &region, 16, 16).unwrap();
        let f2 = extract_char_features(&image, &region, 16, 16).unwrap();

        assert_eq!(f1.len(), f2.len());
        for (a, b) in f1.iter().zip(f2.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "Features should be identical: {} vs {}",
                a,
                b
            );
        }

        // Features should be normalized (unit vector)
        let norm: f64 = f1.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "Feature vector should be unit length, got {}",
            norm
        );
    }

    #[test]
    fn test_feature_extraction_different_patterns() {
        let w = 16u32;
        let h = 16u32;

        // Pattern A: dark on left
        let mut data_a = vec![200u8; (w * h) as usize];
        for r in 0..h {
            for c in 0..w / 2 {
                data_a[(r * w + c) as usize] = 20;
            }
        }
        let img_a = make_image_from_data(w, h, &data_a);
        let region = HRegion::rectangle(0, 0, h - 1, w - 1);
        let f_a = extract_char_features(&img_a, &region, 16, 16).unwrap();

        // Pattern B: dark on right
        let mut data_b = vec![200u8; (w * h) as usize];
        for r in 0..h {
            for c in w / 2..w {
                data_b[(r * w + c) as usize] = 20;
            }
        }
        let img_b = make_image_from_data(w, h, &data_b);
        let f_b = extract_char_features(&img_b, &region, 16, 16).unwrap();

        // The features should be different
        let sim = cosine_similarity(&f_a, &f_b);
        assert!(
            sim < 0.99,
            "Different patterns should have different features, sim={}",
            sim
        );
    }

    #[test]
    fn test_train_and_recognize_single_char() {
        let w = 32u32;
        let h = 32u32;
        let mut model = OcrModel::new(16, 16);

        // Use the full image as the region so the grid captures spatial position.
        let full_region = HRegion::rectangle(0, 0, h - 1, w - 1);

        // Train with a pattern for 'A': dark top-left quadrant on light background
        let mut data_a = vec![200u8; (w * h) as usize];
        for r in 0..h / 2 {
            for c in 0..w / 2 {
                data_a[(r * w + c) as usize] = 20;
            }
        }
        let img_a = make_image_from_data(w, h, &data_a);
        model.train_char(&img_a, &full_region, 'A').unwrap();

        // Train with a pattern for 'B': dark bottom-right quadrant on light background
        let mut data_b = vec![200u8; (w * h) as usize];
        for r in h / 2..h {
            for c in w / 2..w {
                data_b[(r * w + c) as usize] = 20;
            }
        }
        let img_b = make_image_from_data(w, h, &data_b);
        model.train_char(&img_b, &full_region, 'B').unwrap();

        // Recognize: present pattern similar to 'A'
        let (ch, confidence) = model.classify(
            &extract_char_features(&img_a, &full_region, 16, 16).unwrap(),
        );
        assert_eq!(ch, 'A');
        assert!(confidence > 0.9, "confidence for A should be high: {}", confidence);

        // Recognize: present pattern similar to 'B'
        let (ch, confidence) = model.classify(
            &extract_char_features(&img_b, &full_region, 16, 16).unwrap(),
        );
        assert_eq!(ch, 'B');
        assert!(confidence > 0.9, "confidence for B should be high: {}", confidence);
    }

    #[test]
    fn test_train_chars_batch() {
        let w = 32u32;
        let h = 32u32;
        let mut model = OcrModel::new(16, 16);

        // Create two different patterns
        let mut data = vec![200u8; (w * h) as usize];
        // Pattern at (0,0): dark block
        for r in 2..14 {
            for c in 2..14 {
                data[(r * w + c) as usize] = 20;
            }
        }
        // Pattern at (0,16): dark L-shape
        for r in 2..14 {
            data[(r * w + 18) as usize] = 20;
            data[(r * w + 19) as usize] = 20;
        }
        for c in 18..30 {
            data[(12 * w + c) as usize] = 20;
            data[(13 * w + c) as usize] = 20;
        }

        let image = make_image_from_data(w, h, &data);
        let regions = vec![
            HRegion::rectangle(2, 2, 13, 13),
            HRegion::rectangle(2, 18, 13, 29),
        ];

        model.train_chars(&image, &regions, "XL").unwrap();
        assert_eq!(model.char_templates.len(), 2);
        assert_eq!(model.char_templates[0].character, 'X');
        assert_eq!(model.char_templates[1].character, 'L');
    }

    #[test]
    fn test_train_chars_length_mismatch() {
        let mut model = OcrModel::new(16, 16);
        let image = make_uniform_image(32, 32, 128);
        let regions = vec![HRegion::rectangle(0, 0, 15, 15)];
        let result = model.train_chars(&image, &regions, "AB");
        assert!(result.is_err());
    }

    #[test]
    fn test_read_text_empty_model() {
        let model = OcrModel::new(16, 16);
        let image = make_uniform_image(64, 32, 128);
        let region = HRegion::rectangle(0, 0, 31, 63);
        let result = model.read_text(&image, &region);
        assert!(result.is_err());
    }

    #[test]
    fn test_segment_characters_separated_blocks() {
        // Create an image with 3 well-separated dark blocks on white background
        let w = 100u32;
        let h = 30u32;
        let mut data = vec![220u8; (w * h) as usize];

        // Block 1 at col 5..15
        draw_block_char(&mut data, w, 5, 5, 10, 20, 30);
        // Block 2 at col 35..45
        draw_block_char(&mut data, w, 5, 35, 10, 20, 30);
        // Block 3 at col 65..75
        draw_block_char(&mut data, w, 5, 65, 10, 20, 30);

        let image = make_image_from_data(w, h, &data);
        let region = HRegion::rectangle(0, 0, h - 1, w - 1);

        let chars = segment_characters(&image, &region, 0.0).unwrap();
        assert_eq!(
            chars.len(),
            3,
            "Should find 3 character regions, found {}",
            chars.len()
        );

        // Verify left-to-right ordering
        let centroids: Vec<f64> = chars
            .iter()
            .map(|c| c.centroid().unwrap().1)
            .collect();
        for i in 1..centroids.len() {
            assert!(
                centroids[i] > centroids[i - 1],
                "Characters should be sorted left-to-right: {:?}",
                centroids
            );
        }
    }

    #[test]
    fn test_model_serialization() {
        let mut model = OcrModel::new(16, 16);
        let w = 16u32;
        let h = 16u32;
        let mut data = vec![200u8; (w * h) as usize];
        for r in 0..8 {
            for c in 0..8 {
                data[(r * w + c) as usize] = 20;
            }
        }
        let image = make_image_from_data(w, h, &data);
        let region = HRegion::rectangle(0, 0, 7, 7);
        model.train_char(&image, &region, 'Q').unwrap();

        // Serialize and deserialize
        let json = serde_json::to_string(&model).unwrap();
        let loaded: OcrModel = serde_json::from_str(&json).unwrap();

        assert_eq!(loaded.char_width, model.char_width);
        assert_eq!(loaded.char_height, model.char_height);
        assert_eq!(loaded.char_templates.len(), 1);
        assert_eq!(loaded.char_templates[0].character, 'Q');
        assert_eq!(loaded.char_templates[0].features.len(), model.char_templates[0].features.len());
    }

    #[test]
    fn test_normalize_vector() {
        let v = vec![3.0, 4.0];
        let n = normalize_vector(&v);
        assert!((n[0] - 0.6).abs() < 1e-10);
        assert!((n[1] - 0.8).abs() < 1e-10);
    }

    #[test]
    fn test_normalize_zero_vector() {
        let v = vec![0.0, 0.0, 0.0];
        let n = normalize_vector(&v);
        assert!(n.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&a, &a);
        assert!((sim - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-10);
    }

    #[test]
    fn test_end_to_end_train_and_read() {
        // Create a test image with two distinct character patterns side by side.
        // Each character is drawn within a fixed-size cell that includes background,
        // so features capture internal structure after crop+resize.
        let w = 100u32;
        let h = 32u32;

        // --- Training images (separate images per character) ---
        let cell_w = 24u32;
        let cell_h = 28u32;

        // Pattern 'L': vertical bar on left + horizontal bar on bottom
        let mut data_l = vec![220u8; (cell_w * cell_h) as usize];
        for r in 0..cell_h {
            for c in 0..4 {
                data_l[(r * cell_w + c) as usize] = 20;
            }
        }
        for c in 0..cell_w {
            for r in (cell_h - 4)..cell_h {
                data_l[(r * cell_w + c) as usize] = 20;
            }
        }
        let img_l = make_image_from_data(cell_w, cell_h, &data_l);
        let region_cell = HRegion::rectangle(0, 0, cell_h - 1, cell_w - 1);

        // Pattern 'T': horizontal bar on top + vertical bar in center
        let mut data_t = vec![220u8; (cell_w * cell_h) as usize];
        for c in 0..cell_w {
            for r in 0..4 {
                data_t[(r * cell_w + c) as usize] = 20;
            }
        }
        for r in 0..cell_h {
            for c in 10..14 {
                data_t[(r * cell_w + c) as usize] = 20;
            }
        }
        let img_t = make_image_from_data(cell_w, cell_h, &data_t);

        let mut model = OcrModel::new(16, 16);
        model.train_char(&img_l, &region_cell, 'L').unwrap();
        model.train_char(&img_t, &region_cell, 'T').unwrap();

        // --- Test image with L and T side by side ---
        let mut data = vec![220u8; (w * h) as usize];

        // Draw 'L' at col offset 5, row offset 2
        for r in 0..cell_h {
            for c in 0..cell_w {
                if data_l[(r * cell_w + c) as usize] == 20 {
                    data[((r + 2) * w + (c + 5)) as usize] = 20;
                }
            }
        }

        // Draw 'T' at col offset 55, row offset 2
        for r in 0..cell_h {
            for c in 0..cell_w {
                if data_t[(r * cell_w + c) as usize] == 20 {
                    data[((r + 2) * w + (c + 55)) as usize] = 20;
                }
            }
        }

        let full_image = make_image_from_data(w, h, &data);
        let full_region = HRegion::rectangle(0, 0, h - 1, w - 1);
        let result = model.read_text(&full_image, &full_region).unwrap();

        assert_eq!(result.char_results.len(), 2, "Should detect 2 characters");
        assert_eq!(result.char_results[0].character, 'L');
        assert_eq!(result.char_results[1].character, 'T');
        assert_eq!(result.text, "LT");
    }
}
