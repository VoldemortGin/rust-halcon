use crate::contour::Point2D;
use serde::{Deserialize, Serialize};

/// 2D 直线（ax + by + c = 0）
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Line2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

impl Line2D {
    /// 从两点构造直线
    pub fn from_two_points(p1: &Point2D, p2: &Point2D) -> Self {
        let a = p2.y - p1.y;
        let b = p1.x - p2.x;
        let c = p2.x * p1.y - p1.x * p2.y;
        Self { a, b, c }
    }

    /// 点到直线的距离
    pub fn distance_to_point(&self, p: &Point2D) -> f64 {
        (self.a * p.x + self.b * p.y + self.c).abs() / (self.a * self.a + self.b * self.b).sqrt()
    }

    /// 两条直线的夹角（弧度）
    pub fn angle_to(&self, other: &Line2D) -> f64 {
        let dot = self.a * other.a + self.b * other.b;
        let norm1 = (self.a * self.a + self.b * self.b).sqrt();
        let norm2 = (other.a * other.a + other.b * other.b).sqrt();
        (dot / (norm1 * norm2)).clamp(-1.0, 1.0).acos()
    }
}

/// 2D 线段
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LineSegment2D {
    pub start: Point2D,
    pub end: Point2D,
}

impl LineSegment2D {
    pub fn new(start: Point2D, end: Point2D) -> Self {
        Self { start, end }
    }

    pub fn length(&self) -> f64 {
        self.start.distance_to(&self.end)
    }

    /// 线段的角度（弧度，相对 X 轴正方向）
    pub fn angle(&self) -> f64 {
        (self.end.y - self.start.y).atan2(self.end.x - self.start.x)
    }

    pub fn midpoint(&self) -> Point2D {
        Point2D::new(
            (self.start.x + self.end.x) / 2.0,
            (self.start.y + self.end.y) / 2.0,
        )
    }
}

/// 2D 圆
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Circle2D {
    pub center: Point2D,
    pub radius: f64,
}

impl Circle2D {
    pub fn new(center: Point2D, radius: f64) -> Self {
        Self { center, radius }
    }

    pub fn area(&self) -> f64 {
        std::f64::consts::PI * self.radius * self.radius
    }

    pub fn circumference(&self) -> f64 {
        2.0 * std::f64::consts::PI * self.radius
    }

    /// 点是否在圆内
    pub fn contains(&self, p: &Point2D) -> bool {
        self.center.distance_sq(p) <= self.radius * self.radius
    }
}

/// 2D 椭圆
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Ellipse2D {
    pub center: Point2D,
    /// 半长轴
    pub semi_major: f64,
    /// 半短轴
    pub semi_minor: f64,
    /// 旋转角度（弧度）
    pub angle: f64,
}

/// 2D 矩形（可旋转）
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RotatedRect2D {
    pub center: Point2D,
    pub width: f64,
    pub height: f64,
    /// 旋转角度（弧度）
    pub angle: f64,
}

impl RotatedRect2D {
    /// 获取四个顶点
    pub fn corners(&self) -> [Point2D; 4] {
        let cos = self.angle.cos();
        let sin = self.angle.sin();
        let hw = self.width / 2.0;
        let hh = self.height / 2.0;

        let offsets = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];

        offsets.map(|(dx, dy)| {
            Point2D::new(
                self.center.x + dx * cos - dy * sin,
                self.center.y + dx * sin + dy * cos,
            )
        })
    }

    pub fn area(&self) -> f64 {
        self.width * self.height
    }
}

// --- 几何拟合函数 ---

/// 最小二乘法拟合直线
///
/// 对一组 2D 点拟合直线 ax + by + c = 0
pub fn fit_line_least_squares(points: &[Point2D]) -> Option<Line2D> {
    let n = points.len() as f64;
    if points.len() < 2 {
        return None;
    }

    let sum_x: f64 = points.iter().map(|p| p.x).sum();
    let sum_y: f64 = points.iter().map(|p| p.y).sum();
    let sum_xx: f64 = points.iter().map(|p| p.x * p.x).sum();
    let sum_xy: f64 = points.iter().map(|p| p.x * p.y).sum();

    let denom = n * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        // 垂直线 x = mean_x
        let mean_x = sum_x / n;
        return Some(Line2D {
            a: 1.0,
            b: 0.0,
            c: -mean_x,
        });
    }

    let slope = (n * sum_xy - sum_x * sum_y) / denom;
    let intercept = (sum_y - slope * sum_x) / n;

    // y = slope * x + intercept => slope*x - y + intercept = 0
    Some(Line2D {
        a: slope,
        b: -1.0,
        c: intercept,
    })
}

/// 最小二乘法拟合圆
///
/// 使用 Kasa 方法对一组 2D 点拟合圆
pub fn fit_circle_least_squares(points: &[Point2D]) -> Option<Circle2D> {
    let n = points.len() as f64;
    if points.len() < 3 {
        return None;
    }

    let sum_x: f64 = points.iter().map(|p| p.x).sum();
    let sum_y: f64 = points.iter().map(|p| p.y).sum();
    let sum_xx: f64 = points.iter().map(|p| p.x * p.x).sum();
    let sum_yy: f64 = points.iter().map(|p| p.y * p.y).sum();
    let sum_xy: f64 = points.iter().map(|p| p.x * p.y).sum();
    let sum_xxx: f64 = points.iter().map(|p| p.x * p.x * p.x).sum();
    let sum_yyy: f64 = points.iter().map(|p| p.y * p.y * p.y).sum();
    let sum_xxy: f64 = points.iter().map(|p| p.x * p.x * p.y).sum();
    let sum_xyy: f64 = points.iter().map(|p| p.x * p.y * p.y).sum();

    let a = n * sum_xx - sum_x * sum_x;
    let b = n * sum_xy - sum_x * sum_y;
    let c = n * sum_yy - sum_y * sum_y;
    let d = 0.5 * (n * (sum_xxx + sum_xyy) - sum_x * (sum_xx + sum_yy));
    let e = 0.5 * (n * (sum_xxy + sum_yyy) - sum_y * (sum_xx + sum_yy));

    let denom = a * c - b * b;
    if denom.abs() < 1e-12 {
        return None;
    }

    let cx = (d * c - b * e) / denom;
    let cy = (a * e - b * d) / denom;
    let r = ((sum_xx + sum_yy - 2.0 * cx * sum_x - 2.0 * cy * sum_y) / n
        + cx * cx
        + cy * cy)
        .sqrt();

    Some(Circle2D::new(Point2D::new(cx, cy), r))
}

/// 计算两点之间的距离
pub fn distance_pp(p1: &Point2D, p2: &Point2D) -> f64 {
    p1.distance_to(p2)
}

/// 计算两条直线的夹角（度）
pub fn angle_ll(l1: &Line2D, l2: &Line2D) -> f64 {
    l1.angle_to(l2).to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_line_from_points() {
        let p1 = Point2D::new(0.0, 0.0);
        let p2 = Point2D::new(1.0, 1.0);
        let line = Line2D::from_two_points(&p1, &p2);
        // y=x => x-y=0 => a=1, b=-1, c=0 (up to scale)
        let d = line.distance_to_point(&Point2D::new(0.0, 1.0));
        assert!((d - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-10);
    }

    #[test]
    fn test_fit_line() {
        let points: Vec<Point2D> = (0..10)
            .map(|i| Point2D::new(i as f64, 2.0 * i as f64 + 1.0))
            .collect();
        let line = fit_line_least_squares(&points).unwrap();
        // y = 2x + 1 => 2x - y + 1 = 0
        // 检查任意一点的距离应该为 0
        let d = line.distance_to_point(&points[5]);
        assert!(d < 1e-10, "d = {}", d);
    }

    #[test]
    fn test_fit_circle() {
        // 在圆 (5, 5, r=3) 上采样点
        let points: Vec<Point2D> = (0..36)
            .map(|i| {
                let angle = (i as f64) * std::f64::consts::PI * 2.0 / 36.0;
                Point2D::new(5.0 + 3.0 * angle.cos(), 5.0 + 3.0 * angle.sin())
            })
            .collect();
        let circle = fit_circle_least_squares(&points).unwrap();
        assert!((circle.center.x - 5.0).abs() < 0.01);
        assert!((circle.center.y - 5.0).abs() < 0.01);
        assert!((circle.radius - 3.0).abs() < 0.01);
    }
}
