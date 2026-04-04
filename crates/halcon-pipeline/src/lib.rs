//! halcon-pipeline: Pipeline execution engine for rust-halcon
//!
//! Represents an inspection "recipe" as a sequence of processing steps.
//! Each step takes typed inputs and produces typed outputs.

use std::time::Instant;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use halcon_core::{connection, select_shape, HImage, HRegion, HResult, HalconError, PixelFormat, ShapeFeature};

// =============================================================================
// PipelineValue
// =============================================================================

/// A value that flows between pipeline nodes.
#[derive(Debug, Clone)]
pub enum PipelineValue {
    Image(HImage),
    Region(HRegion),
    Regions(Vec<HRegion>),
    Number(f64),
    Text(String),
}

impl PipelineValue {
    /// Extract an image reference, or return an error.
    pub fn as_image(&self) -> HResult<&HImage> {
        match self {
            PipelineValue::Image(img) => Ok(img),
            other => Err(HalconError::InvalidParameter(format!(
                "expected Image, got {}",
                other.type_name()
            ))),
        }
    }

    /// Extract a region reference, or return an error.
    pub fn as_region(&self) -> HResult<&HRegion> {
        match self {
            PipelineValue::Region(r) => Ok(r),
            other => Err(HalconError::InvalidParameter(format!(
                "expected Region, got {}",
                other.type_name()
            ))),
        }
    }

    /// Extract a regions reference, or return an error.
    pub fn as_regions(&self) -> HResult<&Vec<HRegion>> {
        match self {
            PipelineValue::Regions(rs) => Ok(rs),
            other => Err(HalconError::InvalidParameter(format!(
                "expected Regions, got {}",
                other.type_name()
            ))),
        }
    }

    fn type_name(&self) -> &'static str {
        match self {
            PipelineValue::Image(_) => "Image",
            PipelineValue::Region(_) => "Region",
            PipelineValue::Regions(_) => "Regions",
            PipelineValue::Number(_) => "Number",
            PipelineValue::Text(_) => "Text",
        }
    }
}

// -- Custom Serialize/Deserialize for PipelineValue --
// HImage doesn't derive Serialize, so we use a tagged enum helper with base64 data.

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
enum PipelineValueSerde {
    Image {
        data_base64: String,
        width: u32,
        height: u32,
        stride: u32,
        format: PixelFormat,
    },
    Region(HRegion),
    Regions {
        items: Vec<HRegion>,
    },
    Number {
        value: f64,
    },
    Text {
        value: String,
    },
}

impl Serialize for PipelineValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let helper = match self {
            PipelineValue::Image(img) => PipelineValueSerde::Image {
                data_base64: BASE64.encode(img.data()),
                width: img.width(),
                height: img.height(),
                stride: img.stride(),
                format: img.format(),
            },
            PipelineValue::Region(r) => PipelineValueSerde::Region(r.clone()),
            PipelineValue::Regions(rs) => PipelineValueSerde::Regions { items: rs.clone() },
            PipelineValue::Number(v) => PipelineValueSerde::Number { value: *v },
            PipelineValue::Text(s) => PipelineValueSerde::Text { value: s.clone() },
        };
        helper.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PipelineValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let helper = PipelineValueSerde::deserialize(deserializer)?;
        match helper {
            PipelineValueSerde::Image {
                data_base64,
                width,
                height,
                stride,
                format,
            } => {
                let data = BASE64
                    .decode(&data_base64)
                    .map_err(serde::de::Error::custom)?;
                let img = HImage::new(&data, width, height, stride, format)
                    .map_err(serde::de::Error::custom)?;
                Ok(PipelineValue::Image(img))
            }
            PipelineValueSerde::Region(r) => Ok(PipelineValue::Region(r)),
            PipelineValueSerde::Regions { items } => Ok(PipelineValue::Regions(items)),
            PipelineValueSerde::Number { value } => Ok(PipelineValue::Number(value)),
            PipelineValueSerde::Text { value } => Ok(PipelineValue::Text(value)),
        }
    }
}

// =============================================================================
// Operation
// =============================================================================

/// Available operations in the pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Operation {
    // Image I/O
    ReadImage,
    WriteImage,

    // Preprocessing
    GaussianBlur,
    MedianBlur,
    MeanBlur,

    // Threshold
    Threshold,
    OtsuThreshold,
    AdaptiveThreshold,

    // Morphology
    Dilate,
    Erode,
    Opening,
    Closing,

    // Edge detection
    Canny,
    Sobel,

    // Region operations
    Connection,
    SelectShape,

    // Color
    RgbToGray,
    EqualizeHist,

    // Arithmetic
    InvertImage,
    ScaleImage,
}

// =============================================================================
// PipelineStep / StepResult
// =============================================================================

/// A single processing step in the pipeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStep {
    pub id: String,
    pub op: Operation,
    pub params: serde_json::Value,
}

/// Result of executing a pipeline step.
#[derive(Debug, Clone)]
pub struct StepResult {
    pub step_id: String,
    pub output: PipelineValue,
    pub duration_ms: f64,
}

// =============================================================================
// Pipeline
// =============================================================================

/// The pipeline — a sequence of processing steps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pipeline {
    steps: Vec<PipelineStep>,
}

impl Pipeline {
    /// Create an empty pipeline.
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    /// Append a step to the pipeline.
    pub fn add_step(&mut self, step: PipelineStep) {
        self.steps.push(step);
    }

    /// Return a reference to all steps.
    pub fn steps(&self) -> &[PipelineStep] {
        &self.steps
    }

    /// Execute all steps sequentially, returning intermediate results.
    ///
    /// Each step receives the output of the previous step as input.
    /// The first step receives the pipeline's `input`.
    pub fn execute(&self, input: PipelineValue) -> HResult<Vec<StepResult>> {
        let mut results = Vec::with_capacity(self.steps.len());
        let mut current = input;

        for step in &self.steps {
            let start = Instant::now();
            let output = execute_step(&step.op, &step.params, &current)?;
            let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
            current = output.clone();
            results.push(StepResult {
                step_id: step.id.clone(),
                output,
                duration_ms,
            });
        }

        Ok(results)
    }

    /// Deserialize a pipeline from JSON.
    pub fn from_json(json: &str) -> HResult<Self> {
        serde_json::from_str(json)
            .map_err(|e| HalconError::Other(format!("pipeline JSON parse error: {e}")))
    }

    /// Serialize the pipeline to JSON.
    pub fn to_json(&self) -> HResult<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| HalconError::Other(format!("pipeline JSON serialize error: {e}")))
    }
}

impl Default for Pipeline {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Step execution dispatch
// =============================================================================

/// Execute a single step, dispatching to the correct halcon function.
pub fn execute_step(
    op: &Operation,
    params: &serde_json::Value,
    input: &PipelineValue,
) -> HResult<PipelineValue> {
    match op {
        // ---- Image I/O ----
        Operation::ReadImage => {
            let path = params["path"]
                .as_str()
                .ok_or_else(|| HalconError::InvalidParameter("ReadImage: missing 'path' param".into()))?;
            let img = halcon_io::read_image(path)?;
            Ok(PipelineValue::Image(img))
        }

        Operation::WriteImage => {
            let image = input.as_image()?;
            let path = params["path"]
                .as_str()
                .ok_or_else(|| HalconError::InvalidParameter("WriteImage: missing 'path' param".into()))?;
            halcon_io::write_image(image, path)?;
            // Pass through the image so later steps can still use it
            Ok(PipelineValue::Image(image.clone()))
        }

        // ---- Preprocessing / Filters ----
        Operation::GaussianBlur => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(5) as i32;
            let sigma = params["sigma"].as_f64().unwrap_or(0.0);
            let result = halcon_imgproc::gaussian_blur(image, ksize, sigma)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::MedianBlur => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(5) as i32;
            let result = halcon_imgproc::median_blur(image, ksize)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::MeanBlur => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(5) as i32;
            let result = halcon_imgproc::mean_blur(image, ksize)?;
            Ok(PipelineValue::Image(result))
        }

        // ---- Threshold ----
        Operation::Threshold => {
            let image = input.as_image()?;
            let low = params["low"].as_u64().unwrap_or(128) as u8;
            let high = params["high"].as_u64().unwrap_or(255) as u8;
            let result = halcon_imgproc::threshold(image, low, high)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::OtsuThreshold => {
            let image = input.as_image()?;
            let (result, _thresh_val) = halcon_imgproc::otsu_threshold(image)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::AdaptiveThreshold => {
            let image = input.as_image()?;
            let block_size = params["block_size"].as_i64().unwrap_or(11) as i32;
            let constant = params["constant"].as_f64().unwrap_or(2.0);
            let use_gaussian = params["use_gaussian"].as_bool().unwrap_or(true);
            let result = halcon_imgproc::adaptive_threshold(image, block_size, constant, use_gaussian)?;
            Ok(PipelineValue::Image(result))
        }

        // ---- Morphology ----
        Operation::Dilate => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(3) as i32;
            let iterations = params["iterations"].as_i64().unwrap_or(1) as i32;
            let result = halcon_imgproc::dilate(image, ksize, halcon_imgproc::KernelShape::Rect, iterations)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::Erode => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(3) as i32;
            let iterations = params["iterations"].as_i64().unwrap_or(1) as i32;
            let result = halcon_imgproc::erode(image, ksize, halcon_imgproc::KernelShape::Rect, iterations)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::Opening => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(3) as i32;
            let result = halcon_imgproc::opening(image, ksize, halcon_imgproc::KernelShape::Rect)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::Closing => {
            let image = input.as_image()?;
            let ksize = params["ksize"].as_u64().unwrap_or(3) as i32;
            let result = halcon_imgproc::closing(image, ksize, halcon_imgproc::KernelShape::Rect)?;
            Ok(PipelineValue::Image(result))
        }

        // ---- Edge Detection ----
        Operation::Canny => {
            let image = input.as_image()?;
            let threshold1 = params["threshold1"].as_f64().unwrap_or(50.0);
            let threshold2 = params["threshold2"].as_f64().unwrap_or(150.0);
            // Canny requires an aperture_size param; default to 3
            let aperture_size = params["aperture_size"].as_i64().unwrap_or(3) as i32;
            let result = halcon_imgproc::canny(image, threshold1, threshold2, aperture_size)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::Sobel => {
            let image = input.as_image()?;
            let dx = params["dx"].as_i64().unwrap_or(1) as i32;
            let dy = params["dy"].as_i64().unwrap_or(0) as i32;
            let ksize = params["ksize"].as_i64().unwrap_or(3) as i32;
            let result = halcon_imgproc::sobel(image, dx, dy, ksize)?;
            Ok(PipelineValue::Image(result))
        }

        // ---- Region Operations ----
        Operation::Connection => {
            // Input can be an Image (binary) which we convert to a region first,
            // or directly a Region.
            match input {
                PipelineValue::Image(img) => {
                    // Treat as binary image: non-zero pixels form the region
                    let region = HRegion::from_binary_image(
                        img.data(),
                        img.width(),
                        img.height(),
                        img.stride(),
                    );
                    let components = connection(&region);
                    Ok(PipelineValue::Regions(components))
                }
                PipelineValue::Region(r) => {
                    let components = connection(r);
                    Ok(PipelineValue::Regions(components))
                }
                other => Err(HalconError::InvalidParameter(format!(
                    "Connection: expected Image or Region, got {}",
                    other.type_name()
                ))),
            }
        }

        Operation::SelectShape => {
            let regions = input.as_regions()?;
            let feature_str = params["feature"]
                .as_str()
                .ok_or_else(|| HalconError::InvalidParameter("SelectShape: missing 'feature' param".into()))?;
            let feature = parse_shape_feature(feature_str)?;
            let min = params["min"].as_f64().unwrap_or(0.0);
            let max = params["max"].as_f64().unwrap_or(f64::MAX);
            let selected = select_shape(regions, feature, min, max);
            Ok(PipelineValue::Regions(selected))
        }

        // ---- Color ----
        Operation::RgbToGray => {
            let image = input.as_image()?;
            let result = halcon_io::rgb_to_gray(image)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::EqualizeHist => {
            let image = input.as_image()?;
            let result = halcon_imgproc::equalize_hist(image)?;
            Ok(PipelineValue::Image(result))
        }

        // ---- Arithmetic ----
        Operation::InvertImage => {
            let image = input.as_image()?;
            let result = halcon_imgproc::invert_image(image)?;
            Ok(PipelineValue::Image(result))
        }

        Operation::ScaleImage => {
            let image = input.as_image()?;
            let factor = params["factor"].as_f64().unwrap_or(1.0);
            let offset = params["offset"].as_f64().unwrap_or(0.0);
            let result = halcon_imgproc::scale_image(image, factor, offset)?;
            Ok(PipelineValue::Image(result))
        }
    }
}

// =============================================================================
// Helpers
// =============================================================================

fn parse_shape_feature(s: &str) -> HResult<ShapeFeature> {
    match s.to_lowercase().as_str() {
        "area" => Ok(ShapeFeature::Area),
        "compactness" => Ok(ShapeFeature::Compactness),
        "circularity" => Ok(ShapeFeature::Circularity),
        "rectangularity" => Ok(ShapeFeature::Rectangularity),
        "orientation" => Ok(ShapeFeature::Orientation),
        "aspect_ratio" | "aspectratio" => Ok(ShapeFeature::AspectRatio),
        _ => Err(HalconError::InvalidParameter(format!(
            "unknown shape feature: '{s}'"
        ))),
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::{HImage, HRegion, PixelFormat};

    /// Helper: create a synthetic grayscale test image.
    /// Produces a 100x100 Mono8 image with a bright rectangle in the center.
    fn make_test_image() -> HImage {
        let w = 100u32;
        let h = 100u32;
        let mut data = vec![0u8; (w * h) as usize];
        // Draw a bright rectangle from (20,20) to (79,79)
        for y in 20..80u32 {
            for x in 20..80u32 {
                data[(y * w + x) as usize] = 200;
            }
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_pipeline_threshold_connection_select() {
        // Build pipeline: Threshold -> Connection -> SelectShape
        let mut pipeline = Pipeline::new();
        pipeline.add_step(PipelineStep {
            id: "threshold".into(),
            op: Operation::Threshold,
            params: serde_json::json!({ "low": 100, "high": 255 }),
        });
        pipeline.add_step(PipelineStep {
            id: "connection".into(),
            op: Operation::Connection,
            params: serde_json::json!({}),
        });
        pipeline.add_step(PipelineStep {
            id: "select".into(),
            op: Operation::SelectShape,
            params: serde_json::json!({ "feature": "area", "min": 100.0, "max": 100000.0 }),
        });

        let input = PipelineValue::Image(make_test_image());
        let results = pipeline.execute(input).expect("pipeline should succeed");

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].step_id, "threshold");
        assert_eq!(results[1].step_id, "connection");
        assert_eq!(results[2].step_id, "select");

        // After threshold, we should have a binary image
        assert!(matches!(results[0].output, PipelineValue::Image(_)));
        // After connection, we should have regions
        assert!(matches!(results[1].output, PipelineValue::Regions(_)));
        // After select_shape, we should still have regions
        if let PipelineValue::Regions(ref regions) = results[2].output {
            // Our bright rectangle should be one connected component with area = 60*60 = 3600
            assert_eq!(regions.len(), 1);
            assert_eq!(regions[0].area(), 3600);
        } else {
            panic!("expected Regions output from SelectShape");
        }

        // Verify timing is positive
        for r in &results {
            assert!(r.duration_ms >= 0.0);
        }
    }

    #[test]
    fn test_pipeline_serialization_roundtrip() {
        let mut pipeline = Pipeline::new();
        pipeline.add_step(PipelineStep {
            id: "blur".into(),
            op: Operation::GaussianBlur,
            params: serde_json::json!({ "ksize": 5, "sigma": 1.5 }),
        });
        pipeline.add_step(PipelineStep {
            id: "thresh".into(),
            op: Operation::Threshold,
            params: serde_json::json!({ "low": 128, "high": 255 }),
        });
        pipeline.add_step(PipelineStep {
            id: "conn".into(),
            op: Operation::Connection,
            params: serde_json::json!({}),
        });

        let json = pipeline.to_json().expect("serialize should succeed");
        let restored = Pipeline::from_json(&json).expect("deserialize should succeed");

        assert_eq!(restored.steps().len(), 3);
        assert_eq!(restored.steps()[0].id, "blur");
        assert_eq!(restored.steps()[1].id, "thresh");
        assert_eq!(restored.steps()[2].id, "conn");

        // Roundtrip again to verify consistency
        let json2 = restored.to_json().expect("re-serialize should succeed");
        assert_eq!(json, json2);
    }

    #[test]
    fn test_error_wrong_input_type() {
        // Passing a Number where an Image is expected should fail
        let mut pipeline = Pipeline::new();
        pipeline.add_step(PipelineStep {
            id: "blur".into(),
            op: Operation::GaussianBlur,
            params: serde_json::json!({ "ksize": 5, "sigma": 1.0 }),
        });

        let input = PipelineValue::Number(42.0);
        let result = pipeline.execute(input);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("expected Image"),
            "error should mention expected type, got: {err_msg}"
        );
    }

    #[test]
    fn test_error_select_shape_needs_regions() {
        // SelectShape expects Regions, not Image
        let mut pipeline = Pipeline::new();
        pipeline.add_step(PipelineStep {
            id: "select".into(),
            op: Operation::SelectShape,
            params: serde_json::json!({ "feature": "area", "min": 0.0, "max": 10000.0 }),
        });

        let input = PipelineValue::Image(make_test_image());
        let result = pipeline.execute(input);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("expected Regions"),
            "error should mention expected Regions, got: {err_msg}"
        );
    }

    #[test]
    fn test_invert_image() {
        let mut pipeline = Pipeline::new();
        pipeline.add_step(PipelineStep {
            id: "invert".into(),
            op: Operation::InvertImage,
            params: serde_json::json!({}),
        });

        let input = PipelineValue::Image(make_test_image());
        let results = pipeline.execute(input).expect("invert should succeed");
        assert_eq!(results.len(), 1);
        assert!(matches!(results[0].output, PipelineValue::Image(_)));
    }

    #[test]
    fn test_scale_image() {
        let mut pipeline = Pipeline::new();
        pipeline.add_step(PipelineStep {
            id: "scale".into(),
            op: Operation::ScaleImage,
            params: serde_json::json!({ "factor": 0.5, "offset": 10.0 }),
        });

        let input = PipelineValue::Image(make_test_image());
        let results = pipeline.execute(input).expect("scale should succeed");
        assert_eq!(results.len(), 1);
        assert!(matches!(results[0].output, PipelineValue::Image(_)));
    }

    #[test]
    fn test_pipeline_from_json() {
        let json = r#"{
            "steps": [
                {
                    "id": "step1",
                    "op": "Threshold",
                    "params": { "low": 100, "high": 255 }
                },
                {
                    "id": "step2",
                    "op": "Connection",
                    "params": {}
                }
            ]
        }"#;

        let pipeline = Pipeline::from_json(json).expect("parse should succeed");
        assert_eq!(pipeline.steps().len(), 2);

        // Execute it
        let input = PipelineValue::Image(make_test_image());
        let results = pipeline.execute(input).expect("execution should succeed");
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_connection_from_region_input() {
        // Test Connection with direct Region input
        let region = HRegion::rectangle(10, 10, 20, 20)
            .union(&HRegion::rectangle(50, 50, 60, 60));
        let result = execute_step(
            &Operation::Connection,
            &serde_json::json!({}),
            &PipelineValue::Region(region),
        )
        .expect("connection should succeed");

        if let PipelineValue::Regions(regions) = result {
            assert_eq!(regions.len(), 2, "two separate rectangles should give 2 components");
        } else {
            panic!("expected Regions output");
        }
    }

    #[test]
    fn test_empty_pipeline() {
        let pipeline = Pipeline::new();
        let input = PipelineValue::Number(1.0);
        let results = pipeline.execute(input).expect("empty pipeline should succeed");
        assert!(results.is_empty());
    }

    #[test]
    fn test_pipeline_value_serde_roundtrip() {
        // Test PipelineValue serialization for Region
        let region = HRegion::rectangle(5, 5, 15, 15);
        let val = PipelineValue::Region(region);
        let json = serde_json::to_string(&val).expect("serialize PipelineValue");
        let restored: PipelineValue = serde_json::from_str(&json).expect("deserialize PipelineValue");
        if let PipelineValue::Region(r) = restored {
            assert_eq!(r.area(), 121); // 11 * 11
        } else {
            panic!("expected Region after roundtrip");
        }

        // Test Number
        let val = PipelineValue::Number(3.14);
        let json = serde_json::to_string(&val).unwrap();
        let restored: PipelineValue = serde_json::from_str(&json).unwrap();
        if let PipelineValue::Number(n) = restored {
            assert!((n - 3.14).abs() < 1e-10);
        } else {
            panic!("expected Number");
        }

        // Test Text
        let val = PipelineValue::Text("hello".into());
        let json = serde_json::to_string(&val).unwrap();
        let restored: PipelineValue = serde_json::from_str(&json).unwrap();
        if let PipelineValue::Text(s) = restored {
            assert_eq!(s, "hello");
        } else {
            panic!("expected Text");
        }
    }
}
