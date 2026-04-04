use crate::contour::Point2D;
use nalgebra::Matrix3;
use serde::{Deserialize, Serialize};

/// 2D 齐次变换矩阵
///
/// 封装 3x3 齐次矩阵，支持平移、旋转、缩放等仿射/投影变换。
/// 内部使用 nalgebra::Matrix3<f64> 存储。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomMat2D {
    mat: Matrix3<f64>,
}

impl HomMat2D {
    /// 创建单位变换矩阵
    pub fn identity() -> Self {
        Self {
            mat: Matrix3::identity(),
        }
    }

    /// 从 nalgebra Matrix3 构造
    pub fn from_matrix(mat: Matrix3<f64>) -> Self {
        Self { mat }
    }

    /// 获取内部矩阵的引用
    pub fn as_matrix(&self) -> &Matrix3<f64> {
        &self.mat
    }

    /// 添加平移变换
    ///
    /// 返回 T(tx, ty) * self，即在当前变换之后追加平移。
    pub fn translate(&self, tx: f64, ty: f64) -> Self {
        let t = Matrix3::new(1.0, 0.0, tx, 0.0, 1.0, ty, 0.0, 0.0, 1.0);
        Self { mat: t * self.mat }
    }

    /// 添加绕点 (cx, cy) 的旋转变换
    ///
    /// angle 为弧度，正值为逆时针旋转。
    pub fn rotate(&self, angle: f64, cx: f64, cy: f64) -> Self {
        let cos = angle.cos();
        let sin = angle.sin();
        // 先平移到原点，旋转，再平移回去
        let r = Matrix3::new(
            cos,
            -sin,
            cx - cx * cos + cy * sin,
            sin,
            cos,
            cy - cx * sin - cy * cos,
            0.0,
            0.0,
            1.0,
        );
        Self { mat: r * self.mat }
    }

    /// 添加绕点 (cx, cy) 的缩放变换
    pub fn scale(&self, sx: f64, sy: f64, cx: f64, cy: f64) -> Self {
        let s = Matrix3::new(
            sx,
            0.0,
            cx - sx * cx,
            0.0,
            sy,
            cy - sy * cy,
            0.0,
            0.0,
            1.0,
        );
        Self { mat: s * self.mat }
    }

    /// 矩阵复合：self * other
    ///
    /// 结果表示先应用 other 再应用 self。
    pub fn compose(&self, other: &HomMat2D) -> Self {
        Self {
            mat: self.mat * other.mat,
        }
    }

    /// 求逆变换矩阵
    ///
    /// 如果矩阵不可逆则返回 None。
    pub fn inverse(&self) -> Option<Self> {
        self.mat.try_inverse().map(|inv| Self { mat: inv })
    }

    /// 变换单个点
    pub fn transform_point(&self, p: &Point2D) -> Point2D {
        let v = self.mat * nalgebra::Vector3::new(p.x, p.y, 1.0);
        if v.z.abs() < 1e-15 {
            // 投影变换中 w≈0 的退化情况
            Point2D::new(f64::INFINITY, f64::INFINITY)
        } else {
            Point2D::new(v.x / v.z, v.y / v.z)
        }
    }

    /// 批量变换点
    pub fn transform_points(&self, points: &[Point2D]) -> Vec<Point2D> {
        points.iter().map(|p| self.transform_point(p)).collect()
    }
}

impl Default for HomMat2D {
    fn default() -> Self {
        Self::identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const EPS: f64 = 1e-10;

    #[test]
    fn test_identity() {
        let m = HomMat2D::identity();
        let p = Point2D::new(3.0, 4.0);
        let q = m.transform_point(&p);
        assert!((q.x - 3.0).abs() < EPS);
        assert!((q.y - 4.0).abs() < EPS);
    }

    #[test]
    fn test_translate() {
        let m = HomMat2D::identity().translate(10.0, 20.0);
        let p = Point2D::new(1.0, 2.0);
        let q = m.transform_point(&p);
        assert!((q.x - 11.0).abs() < EPS);
        assert!((q.y - 22.0).abs() < EPS);
    }

    #[test]
    fn test_rotate_90_around_origin() {
        let m = HomMat2D::identity().rotate(PI / 2.0, 0.0, 0.0);
        let p = Point2D::new(1.0, 0.0);
        let q = m.transform_point(&p);
        assert!((q.x - 0.0).abs() < EPS, "x = {}", q.x);
        assert!((q.y - 1.0).abs() < EPS, "y = {}", q.y);
    }

    #[test]
    fn test_rotate_around_center() {
        // Rotate (1, 0) by 90 degrees around (0.5, 0.5)
        let m = HomMat2D::identity().rotate(PI / 2.0, 0.5, 0.5);
        let p = Point2D::new(1.0, 0.0);
        let q = m.transform_point(&p);
        // Expected: (1,0) -> relative to center (0.5, -0.5) -> rotated (0.5, 0.5) -> + center (1.0, 1.0)
        assert!((q.x - 1.0).abs() < EPS, "x = {}", q.x);
        assert!((q.y - 1.0).abs() < EPS, "y = {}", q.y);
    }

    #[test]
    fn test_scale() {
        let m = HomMat2D::identity().scale(2.0, 3.0, 0.0, 0.0);
        let p = Point2D::new(5.0, 10.0);
        let q = m.transform_point(&p);
        assert!((q.x - 10.0).abs() < EPS);
        assert!((q.y - 30.0).abs() < EPS);
    }

    #[test]
    fn test_scale_around_center() {
        // Scale by 2x around center (5, 5): point (10, 10) -> (15, 15)
        let m = HomMat2D::identity().scale(2.0, 2.0, 5.0, 5.0);
        let p = Point2D::new(10.0, 10.0);
        let q = m.transform_point(&p);
        assert!((q.x - 15.0).abs() < EPS, "x = {}", q.x);
        assert!((q.y - 15.0).abs() < EPS, "y = {}", q.y);
    }

    #[test]
    fn test_compose() {
        let t = HomMat2D::identity().translate(10.0, 0.0);
        let s = HomMat2D::identity().scale(2.0, 2.0, 0.0, 0.0);
        // compose: s * t means first apply t (translate), then s (scale)
        let m = s.compose(&t);
        let p = Point2D::new(1.0, 0.0);
        let q = m.transform_point(&p);
        // t: (1,0) -> (11, 0), s: (11,0) -> (22, 0)
        assert!((q.x - 22.0).abs() < EPS, "x = {}", q.x);
        assert!((q.y - 0.0).abs() < EPS, "y = {}", q.y);
    }

    #[test]
    fn test_inverse() {
        let m = HomMat2D::identity()
            .translate(5.0, 10.0)
            .rotate(PI / 4.0, 0.0, 0.0)
            .scale(2.0, 3.0, 0.0, 0.0);
        let inv = m.inverse().unwrap();
        let p = Point2D::new(7.0, 13.0);
        let q = m.transform_point(&p);
        let r = inv.transform_point(&q);
        assert!((r.x - p.x).abs() < 1e-8, "x: {} vs {}", r.x, p.x);
        assert!((r.y - p.y).abs() < 1e-8, "y: {} vs {}", r.y, p.y);
    }

    #[test]
    fn test_transform_points() {
        let m = HomMat2D::identity().translate(1.0, 2.0);
        let pts = vec![Point2D::new(0.0, 0.0), Point2D::new(3.0, 4.0)];
        let result = m.transform_points(&pts);
        assert!((result[0].x - 1.0).abs() < EPS);
        assert!((result[0].y - 2.0).abs() < EPS);
        assert!((result[1].x - 4.0).abs() < EPS);
        assert!((result[1].y - 6.0).abs() < EPS);
    }

    #[test]
    fn test_from_matrix_and_as_matrix() {
        let raw = Matrix3::new(1.0, 0.0, 5.0, 0.0, 1.0, 10.0, 0.0, 0.0, 1.0);
        let m = HomMat2D::from_matrix(raw);
        assert_eq!(*m.as_matrix(), raw);
        let p = Point2D::new(0.0, 0.0);
        let q = m.transform_point(&p);
        assert!((q.x - 5.0).abs() < EPS);
        assert!((q.y - 10.0).abs() < EPS);
    }
}
