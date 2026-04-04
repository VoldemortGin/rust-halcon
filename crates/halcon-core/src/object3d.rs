//! 3D vision data types: Point3D, HeightMap, BoundingBox3D, PointCloud

use crate::error::{HResult, HalconError};
use crate::image::{HImage, PixelFormat};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, BufWriter, Write};

/// 3D point
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Point3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3D {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    /// Euclidean distance to another point
    pub fn distance_to(&self, other: &Point3D) -> f64 {
        self.distance_sq(other).sqrt()
    }

    /// Squared Euclidean distance (avoids sqrt)
    pub fn distance_sq(&self, other: &Point3D) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }
}

/// A 2.5D height map — a single-channel float image where each pixel represents a Z value
#[derive(Debug, Clone)]
pub struct HeightMap {
    data: Vec<f64>,
    width: u32,
    height: u32,
    scale_x: f64,
    scale_y: f64,
    scale_z: f64,
}

impl HeightMap {
    /// Create a height map initialized to zero
    pub fn new(width: u32, height: u32, scale_x: f64, scale_y: f64, scale_z: f64) -> Self {
        Self {
            data: vec![0.0; (width as usize) * (height as usize)],
            width,
            height,
            scale_x,
            scale_y,
            scale_z,
        }
    }

    /// Create from existing data vector
    pub fn from_data(
        data: Vec<f64>,
        width: u32,
        height: u32,
        scale_x: f64,
        scale_y: f64,
        scale_z: f64,
    ) -> HResult<Self> {
        let expected = (width as usize) * (height as usize);
        if data.len() != expected {
            return Err(HalconError::InvalidParameter(format!(
                "data length {} != expected {} ({}x{})",
                data.len(),
                expected,
                width,
                height
            )));
        }
        Ok(Self {
            data,
            width,
            height,
            scale_x,
            scale_y,
            scale_z,
        })
    }

    /// Convert a Mono8 or Float32 HImage to a HeightMap
    pub fn from_image(image: &HImage, scale_z: f64) -> HResult<Self> {
        let w = image.width();
        let h = image.height();
        let mut data = Vec::with_capacity((w as usize) * (h as usize));

        match image.format() {
            PixelFormat::Mono8 => {
                for row in 0..h {
                    let row_data = image.row(row)?;
                    for &pixel in row_data.iter() {
                        data.push(pixel as f64);
                    }
                }
            }
            PixelFormat::Float32 => {
                for row in 0..h {
                    let row_data = image.row(row)?;
                    // Each pixel is 4 bytes (f32)
                    for chunk in row_data.chunks_exact(4) {
                        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        data.push(val as f64);
                    }
                }
            }
            other => {
                return Err(HalconError::UnsupportedFormat(format!(
                    "HeightMap::from_image only supports Mono8 and Float32, got {:?}",
                    other
                )));
            }
        }

        Ok(Self {
            data,
            width: w,
            height: h,
            scale_x: 1.0,
            scale_y: 1.0,
            scale_z,
        })
    }

    /// Convert to a Mono8 image (values scaled to 0..255)
    pub fn to_image(&self) -> HResult<HImage> {
        let (min_val, max_val) = self.min_max();
        let range = max_val - min_val;
        let w = self.width;
        let h = self.height;
        let stride = w;
        let mut pixels = Vec::with_capacity((stride as usize) * (h as usize));

        for &val in &self.data {
            let normalized = if range > f64::EPSILON {
                ((val - min_val) / range * 255.0).clamp(0.0, 255.0) as u8
            } else {
                0u8
            };
            pixels.push(normalized);
        }

        HImage::new(&pixels, w, h, stride, PixelFormat::Mono8)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn scale_x(&self) -> f64 {
        self.scale_x
    }

    pub fn scale_y(&self) -> f64 {
        self.scale_y
    }

    pub fn scale_z(&self) -> f64 {
        self.scale_z
    }

    /// Get value at (row, col)
    pub fn get(&self, row: u32, col: u32) -> Option<f64> {
        if row < self.height && col < self.width {
            Some(self.data[(row as usize) * (self.width as usize) + (col as usize)])
        } else {
            None
        }
    }

    /// Set value at (row, col). No-op if out of bounds.
    pub fn set(&mut self, row: u32, col: u32, value: f64) {
        if row < self.height && col < self.width {
            self.data[(row as usize) * (self.width as usize) + (col as usize)] = value;
        }
    }

    /// Return (min, max) Z values
    pub fn min_max(&self) -> (f64, f64) {
        let mut min_val = f64::INFINITY;
        let mut max_val = f64::NEG_INFINITY;
        for &v in &self.data {
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        (min_val, max_val)
    }

    /// Mean Z value
    pub fn mean(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.data.iter().sum();
        sum / self.data.len() as f64
    }

    /// Raw data reference (row-major)
    pub fn data(&self) -> &[f64] {
        &self.data
    }
}

/// 3D axis-aligned bounding box
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundingBox3D {
    pub min: Point3D,
    pub max: Point3D,
}

impl BoundingBox3D {
    /// Compute bounding box from a set of points. Returns None if empty.
    pub fn from_points(points: &[Point3D]) -> Option<Self> {
        if points.is_empty() {
            return None;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;

        for p in points {
            if p.x < min_x { min_x = p.x; }
            if p.y < min_y { min_y = p.y; }
            if p.z < min_z { min_z = p.z; }
            if p.x > max_x { max_x = p.x; }
            if p.y > max_y { max_y = p.y; }
            if p.z > max_z { max_z = p.z; }
        }

        Some(Self {
            min: Point3D::new(min_x, min_y, min_z),
            max: Point3D::new(max_x, max_y, max_z),
        })
    }

    /// Volume of the bounding box
    pub fn volume(&self) -> f64 {
        let (dx, dy, dz) = self.dimensions();
        dx * dy * dz
    }

    /// Center point
    pub fn center(&self) -> Point3D {
        Point3D::new(
            (self.min.x + self.max.x) * 0.5,
            (self.min.y + self.max.y) * 0.5,
            (self.min.z + self.max.z) * 0.5,
        )
    }

    /// Dimensions (dx, dy, dz)
    pub fn dimensions(&self) -> (f64, f64, f64) {
        (
            self.max.x - self.min.x,
            self.max.y - self.min.y,
            self.max.z - self.min.z,
        )
    }
}

/// Point cloud — a collection of 3D points
#[derive(Debug, Clone)]
pub struct PointCloud {
    points: Vec<Point3D>,
}

impl PointCloud {
    pub fn new() -> Self {
        Self { points: Vec::new() }
    }

    pub fn from_points(points: Vec<Point3D>) -> Self {
        Self { points }
    }

    /// Convert a height map to a point cloud, using the height map's scale factors
    pub fn from_height_map(height_map: &HeightMap) -> Self {
        let mut points = Vec::with_capacity((height_map.width() as usize) * (height_map.height() as usize));
        for row in 0..height_map.height() {
            for col in 0..height_map.width() {
                if let Some(z) = height_map.get(row, col) {
                    points.push(Point3D::new(
                        col as f64 * height_map.scale_x(),
                        row as f64 * height_map.scale_y(),
                        z * height_map.scale_z(),
                    ));
                }
            }
        }
        Self { points }
    }

    pub fn push(&mut self, point: Point3D) {
        self.points.push(point);
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn points(&self) -> &[Point3D] {
        &self.points
    }

    pub fn bounding_box(&self) -> Option<BoundingBox3D> {
        BoundingBox3D::from_points(&self.points)
    }

    /// Compute the centroid (average of all points)
    pub fn centroid(&self) -> Option<Point3D> {
        if self.points.is_empty() {
            return None;
        }
        let n = self.points.len() as f64;
        let (sx, sy, sz) = self.points.iter().fold((0.0, 0.0, 0.0), |(ax, ay, az), p| {
            (ax + p.x, ay + p.y, az + p.z)
        });
        Some(Point3D::new(sx / n, sy / n, sz / n))
    }

    /// Write point cloud to ASCII PLY file
    pub fn write_ply(&self, path: &str) -> HResult<()> {
        let file = std::fs::File::create(path)?;
        let mut w = BufWriter::new(file);

        writeln!(w, "ply")?;
        writeln!(w, "format ascii 1.0")?;
        writeln!(w, "element vertex {}", self.points.len())?;
        writeln!(w, "property float x")?;
        writeln!(w, "property float y")?;
        writeln!(w, "property float z")?;
        writeln!(w, "end_header")?;

        for p in &self.points {
            writeln!(w, "{} {} {}", p.x, p.y, p.z)?;
        }

        w.flush()?;
        Ok(())
    }

    /// Read point cloud from ASCII PLY file
    pub fn read_ply(path: &str) -> HResult<Self> {
        let file = std::fs::File::open(path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        // Parse header
        let first = lines
            .next()
            .ok_or_else(|| HalconError::InvalidParameter("Empty PLY file".into()))??;
        if first.trim() != "ply" {
            return Err(HalconError::InvalidParameter(
                "Not a PLY file (missing 'ply' magic)".into(),
            ));
        }

        let mut vertex_count: usize = 0;
        let mut in_header = true;

        while in_header {
            let line = lines
                .next()
                .ok_or_else(|| HalconError::InvalidParameter("Unexpected end of PLY header".into()))??;
            let trimmed = line.trim();

            if trimmed == "end_header" {
                in_header = false;
            } else if trimmed.starts_with("element vertex") {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() >= 3 {
                    vertex_count = parts[2].parse().map_err(|_| {
                        HalconError::InvalidParameter("Invalid vertex count in PLY".into())
                    })?;
                }
            }
            // Skip other header lines (format, property, comments, etc.)
        }

        // Parse vertices
        let mut points = Vec::with_capacity(vertex_count);
        for _ in 0..vertex_count {
            let line = lines
                .next()
                .ok_or_else(|| HalconError::InvalidParameter("Unexpected end of PLY data".into()))??;
            let parts: Vec<&str> = line.trim().split_whitespace().collect();
            if parts.len() < 3 {
                return Err(HalconError::InvalidParameter(
                    "PLY vertex line needs at least 3 values".into(),
                ));
            }
            let x: f64 = parts[0]
                .parse()
                .map_err(|_| HalconError::InvalidParameter("Invalid x coordinate".into()))?;
            let y: f64 = parts[1]
                .parse()
                .map_err(|_| HalconError::InvalidParameter("Invalid y coordinate".into()))?;
            let z: f64 = parts[2]
                .parse()
                .map_err(|_| HalconError::InvalidParameter("Invalid z coordinate".into()))?;
            points.push(Point3D::new(x, y, z));
        }

        Ok(Self { points })
    }
}

impl Default for PointCloud {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point3d_distance() {
        let a = Point3D::new(0.0, 0.0, 0.0);
        let b = Point3D::new(3.0, 4.0, 0.0);
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-10);
        assert!((a.distance_sq(&b) - 25.0).abs() < 1e-10);
    }

    #[test]
    fn test_point3d_distance_3d() {
        let a = Point3D::new(1.0, 2.0, 3.0);
        let b = Point3D::new(4.0, 6.0, 3.0);
        // distance = sqrt(9 + 16 + 0) = 5
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_height_map_basic() {
        let mut hm = HeightMap::new(10, 10, 1.0, 1.0, 1.0);
        assert_eq!(hm.width(), 10);
        assert_eq!(hm.height(), 10);
        assert_eq!(hm.get(0, 0), Some(0.0));

        hm.set(5, 5, 42.0);
        assert_eq!(hm.get(5, 5), Some(42.0));

        // out of bounds
        assert_eq!(hm.get(10, 0), None);
    }

    #[test]
    fn test_height_map_from_data() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let hm = HeightMap::from_data(data, 2, 2, 1.0, 1.0, 1.0).unwrap();
        assert_eq!(hm.get(0, 0), Some(1.0));
        assert_eq!(hm.get(0, 1), Some(2.0));
        assert_eq!(hm.get(1, 0), Some(3.0));
        assert_eq!(hm.get(1, 1), Some(4.0));
    }

    #[test]
    fn test_height_map_from_data_wrong_len() {
        let data = vec![1.0, 2.0, 3.0];
        let result = HeightMap::from_data(data, 2, 2, 1.0, 1.0, 1.0);
        assert!(result.is_err());
    }

    #[test]
    fn test_height_map_min_max_mean() {
        let data = vec![1.0, 5.0, 3.0, 7.0, 2.0, 6.0];
        let hm = HeightMap::from_data(data, 3, 2, 1.0, 1.0, 1.0).unwrap();
        assert_eq!(hm.min_max(), (1.0, 7.0));
        assert!((hm.mean() - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_height_map_from_mono8_image() {
        let pixels: Vec<u8> = vec![0, 128, 255, 64];
        let img = HImage::new(&pixels, 2, 2, 2, PixelFormat::Mono8).unwrap();
        let hm = HeightMap::from_image(&img, 0.1).unwrap();
        assert_eq!(hm.get(0, 0), Some(0.0));
        assert_eq!(hm.get(0, 1), Some(128.0));
        assert_eq!(hm.get(1, 0), Some(255.0));
        assert_eq!(hm.get(1, 1), Some(64.0));
    }

    #[test]
    fn test_height_map_to_image() {
        let data = vec![0.0, 50.0, 100.0, 200.0];
        let hm = HeightMap::from_data(data, 2, 2, 1.0, 1.0, 1.0).unwrap();
        let img = hm.to_image().unwrap();
        assert_eq!(img.format(), PixelFormat::Mono8);
        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 2);
        // min=0, max=200, so 0->0, 50->63(.75), 100->127(.5), 200->255
        let row0 = img.row(0).unwrap();
        assert_eq!(row0[0], 0);
        assert!((row0[1] as i32 - 64).abs() <= 1);
    }

    #[test]
    fn test_bounding_box_from_points() {
        let points = vec![
            Point3D::new(1.0, 2.0, 3.0),
            Point3D::new(-1.0, 5.0, 0.0),
            Point3D::new(3.0, -2.0, 7.0),
        ];
        let bb = BoundingBox3D::from_points(&points).unwrap();
        assert!((bb.min.x - (-1.0)).abs() < 1e-10);
        assert!((bb.min.y - (-2.0)).abs() < 1e-10);
        assert!((bb.min.z - 0.0).abs() < 1e-10);
        assert!((bb.max.x - 3.0).abs() < 1e-10);
        assert!((bb.max.y - 5.0).abs() < 1e-10);
        assert!((bb.max.z - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_bounding_box_empty() {
        assert!(BoundingBox3D::from_points(&[]).is_none());
    }

    #[test]
    fn test_bounding_box_volume_center_dimensions() {
        let bb = BoundingBox3D {
            min: Point3D::new(0.0, 0.0, 0.0),
            max: Point3D::new(2.0, 3.0, 4.0),
        };
        assert!((bb.volume() - 24.0).abs() < 1e-10);
        let c = bb.center();
        assert!((c.x - 1.0).abs() < 1e-10);
        assert!((c.y - 1.5).abs() < 1e-10);
        assert!((c.z - 2.0).abs() < 1e-10);
        let (dx, dy, dz) = bb.dimensions();
        assert!((dx - 2.0).abs() < 1e-10);
        assert!((dy - 3.0).abs() < 1e-10);
        assert!((dz - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_point_cloud_basic() {
        let mut pc = PointCloud::new();
        assert!(pc.is_empty());
        pc.push(Point3D::new(1.0, 2.0, 3.0));
        pc.push(Point3D::new(4.0, 5.0, 6.0));
        assert_eq!(pc.len(), 2);
        assert!(!pc.is_empty());
    }

    #[test]
    fn test_point_cloud_centroid() {
        let pc = PointCloud::from_points(vec![
            Point3D::new(0.0, 0.0, 0.0),
            Point3D::new(2.0, 4.0, 6.0),
        ]);
        let c = pc.centroid().unwrap();
        assert!((c.x - 1.0).abs() < 1e-10);
        assert!((c.y - 2.0).abs() < 1e-10);
        assert!((c.z - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_point_cloud_centroid_empty() {
        let pc = PointCloud::new();
        assert!(pc.centroid().is_none());
    }

    #[test]
    fn test_point_cloud_from_height_map() {
        let data = vec![10.0, 20.0, 30.0, 40.0];
        let hm = HeightMap::from_data(data, 2, 2, 0.5, 0.5, 2.0).unwrap();
        let pc = PointCloud::from_height_map(&hm);
        assert_eq!(pc.len(), 4);
        // (row=0, col=0): x=0*0.5=0, y=0*0.5=0, z=10*2=20
        let p = &pc.points()[0];
        assert!((p.x - 0.0).abs() < 1e-10);
        assert!((p.y - 0.0).abs() < 1e-10);
        assert!((p.z - 20.0).abs() < 1e-10);
        // (row=0, col=1): x=1*0.5=0.5, y=0, z=20*2=40
        let p = &pc.points()[1];
        assert!((p.x - 0.5).abs() < 1e-10);
        assert!((p.z - 40.0).abs() < 1e-10);
    }

    #[test]
    fn test_ply_roundtrip() {
        let pc = PointCloud::from_points(vec![
            Point3D::new(1.5, 2.5, 3.5),
            Point3D::new(-1.0, 0.0, 100.0),
            Point3D::new(0.0, 0.0, 0.0),
        ]);

        let dir = std::env::temp_dir();
        let path = dir.join("test_roundtrip.ply");
        let path_str = path.to_str().unwrap();

        pc.write_ply(path_str).unwrap();
        let loaded = PointCloud::read_ply(path_str).unwrap();

        assert_eq!(loaded.len(), 3);
        assert!((loaded.points()[0].x - 1.5).abs() < 1e-6);
        assert!((loaded.points()[0].y - 2.5).abs() < 1e-6);
        assert!((loaded.points()[0].z - 3.5).abs() < 1e-6);
        assert!((loaded.points()[1].x - (-1.0)).abs() < 1e-6);
        assert!((loaded.points()[2].z - 0.0).abs() < 1e-6);

        std::fs::remove_file(path_str).ok();
    }

    #[test]
    fn test_ply_read_invalid() {
        let dir = std::env::temp_dir();
        let path = dir.join("test_invalid.ply");
        std::fs::write(&path, "not a ply file\n").unwrap();
        let result = PointCloud::read_ply(path.to_str().unwrap());
        assert!(result.is_err());
        std::fs::remove_file(&path).ok();
    }
}
