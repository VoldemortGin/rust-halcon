use serde::{Deserialize, Serialize};

/// 2D 点（亚像素精度）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// 到另一个点的欧氏距离
    pub fn distance_to(&self, other: &Point2D) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }

    /// 到另一个点的平方距离（避免开方，用于比较）
    pub fn distance_sq(&self, other: &Point2D) -> f64 {
        (self.x - other.x).powi(2) + (self.y - other.y).powi(2)
    }
}

/// 亚像素精度的轮廓（XLD — eXtended Line Description）
///
/// Halcon 中 XLD 是核心概念，表示亚像素精度的轮廓线。
/// 每个轮廓由一系列有序的 2D 点组成。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HContour {
    points: Vec<Point2D>,
    /// 是否为闭合轮廓
    closed: bool,
}

impl HContour {
    pub fn new() -> Self {
        Self {
            points: Vec::new(),
            closed: false,
        }
    }

    pub fn from_points(points: Vec<Point2D>, closed: bool) -> Self {
        Self { points, closed }
    }

    /// 从整数坐标数组创建（常用于从 OpenCV findContours 的结果转换）
    pub fn from_integer_coords(rows: &[i32], cols: &[i32], closed: bool) -> Self {
        let points = rows
            .iter()
            .zip(cols.iter())
            .map(|(&r, &c)| Point2D::new(c as f64, r as f64))
            .collect();
        Self { points, closed }
    }

    // --- 访问器 ---

    pub fn points(&self) -> &[Point2D] {
        &self.points
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn push(&mut self, point: Point2D) {
        self.points.push(point);
    }

    pub fn set_closed(&mut self, closed: bool) {
        self.closed = closed;
    }

    // --- 几何计算 ---

    /// 轮廓周长
    pub fn perimeter(&self) -> f64 {
        if self.points.len() < 2 {
            return 0.0;
        }
        let mut length = 0.0;
        for i in 1..self.points.len() {
            length += self.points[i - 1].distance_to(&self.points[i]);
        }
        if self.closed && self.points.len() > 2 {
            length += self.points.last().unwrap().distance_to(&self.points[0]);
        }
        length
    }

    /// 轮廓围成的面积（Shoelace 公式，仅对闭合轮廓有意义）
    pub fn area(&self) -> f64 {
        if self.points.len() < 3 {
            return 0.0;
        }
        let mut sum = 0.0;
        let n = self.points.len();
        for i in 0..n {
            let j = (i + 1) % n;
            sum += self.points[i].x * self.points[j].y;
            sum -= self.points[j].x * self.points[i].y;
        }
        (sum / 2.0).abs()
    }

    /// 圆度 = 4π * area / perimeter²
    /// 完美圆的圆度为 1.0
    pub fn circularity(&self) -> f64 {
        let p = self.perimeter();
        if p == 0.0 {
            return 0.0;
        }
        let a = self.area();
        4.0 * std::f64::consts::PI * a / (p * p)
    }

    /// 重心
    pub fn centroid(&self) -> Option<Point2D> {
        if self.points.is_empty() {
            return None;
        }
        let n = self.points.len() as f64;
        let sum_x: f64 = self.points.iter().map(|p| p.x).sum();
        let sum_y: f64 = self.points.iter().map(|p| p.y).sum();
        Some(Point2D::new(sum_x / n, sum_y / n))
    }

    /// 最小外接矩形 (min_x, min_y, max_x, max_y)
    pub fn bounding_box(&self) -> Option<(f64, f64, f64, f64)> {
        if self.points.is_empty() {
            return None;
        }
        let min_x = self.points.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let min_y = self.points.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let max_x = self
            .points
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let max_y = self
            .points
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max);
        Some((min_x, min_y, max_x, max_y))
    }
}

/// 一组轮廓的集合
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HContours {
    contours: Vec<HContour>,
}

impl HContours {
    pub fn new() -> Self {
        Self {
            contours: Vec::new(),
        }
    }

    pub fn push(&mut self, contour: HContour) {
        self.contours.push(contour);
    }

    pub fn contours(&self) -> &[HContour] {
        &self.contours
    }

    pub fn len(&self) -> usize {
        self.contours.len()
    }

    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }

    /// 按面积筛选轮廓
    pub fn select_by_area(&self, min_area: f64, max_area: f64) -> HContours {
        let contours = self
            .contours
            .iter()
            .filter(|c| {
                let a = c.area();
                a >= min_area && a <= max_area
            })
            .cloned()
            .collect();
        HContours { contours }
    }

    /// 按圆度筛选轮廓
    pub fn select_by_circularity(&self, min: f64, max: f64) -> HContours {
        let contours = self
            .contours
            .iter()
            .filter(|c| {
                let circ = c.circularity();
                circ >= min && circ <= max
            })
            .cloned()
            .collect();
        HContours { contours }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_distance() {
        let a = Point2D::new(0.0, 0.0);
        let b = Point2D::new(3.0, 4.0);
        assert!((a.distance_to(&b) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_square_area() {
        // 单位正方形
        let contour = HContour::from_points(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(1.0, 0.0),
                Point2D::new(1.0, 1.0),
                Point2D::new(0.0, 1.0),
            ],
            true,
        );
        assert!((contour.area() - 1.0).abs() < 1e-10);
        assert!((contour.perimeter() - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_centroid() {
        let contour = HContour::from_points(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(2.0, 0.0),
                Point2D::new(2.0, 2.0),
                Point2D::new(0.0, 2.0),
            ],
            true,
        );
        let c = contour.centroid().unwrap();
        assert!((c.x - 1.0).abs() < 1e-10);
        assert!((c.y - 1.0).abs() < 1e-10);
    }
}
