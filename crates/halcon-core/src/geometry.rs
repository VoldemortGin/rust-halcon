use crate::contour::{HContour, Point2D};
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

impl Ellipse2D {
    pub fn new(center: Point2D, semi_major: f64, semi_minor: f64, angle: f64) -> Self {
        Self {
            center,
            semi_major,
            semi_minor,
            angle,
        }
    }

    /// 椭圆面积 = π * a * b
    pub fn area(&self) -> f64 {
        std::f64::consts::PI * self.semi_major * self.semi_minor
    }

    /// 椭圆周长（Ramanujan 近似公式）
    pub fn perimeter(&self) -> f64 {
        let a = self.semi_major;
        let b = self.semi_minor;
        let h = (a - b).powi(2) / (a + b).powi(2);
        std::f64::consts::PI * (a + b) * (1.0 + 3.0 * h / (10.0 + (4.0 - 3.0 * h).sqrt()))
    }

    /// 点是否在椭圆内
    pub fn contains(&self, p: &Point2D) -> bool {
        let cos = self.angle.cos();
        let sin = self.angle.sin();
        let dx = p.x - self.center.x;
        let dy = p.y - self.center.y;
        // 旋转到椭圆局部坐标系
        let lx = dx * cos + dy * sin;
        let ly = -dx * sin + dy * cos;
        (lx / self.semi_major).powi(2) + (ly / self.semi_minor).powi(2) <= 1.0
    }

    /// 在椭圆上均匀采样点，生成轮廓
    pub fn to_contour(&self, num_points: usize) -> HContour {
        let cos_a = self.angle.cos();
        let sin_a = self.angle.sin();
        let points: Vec<Point2D> = (0..num_points)
            .map(|i| {
                let t = 2.0 * std::f64::consts::PI * (i as f64) / (num_points as f64);
                let lx = self.semi_major * t.cos();
                let ly = self.semi_minor * t.sin();
                Point2D::new(
                    self.center.x + lx * cos_a - ly * sin_a,
                    self.center.y + lx * sin_a + ly * cos_a,
                )
            })
            .collect();
        HContour::from_points(points, true)
    }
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

// --- 凸包、最小外接形状、椭圆拟合 ---

/// 计算一组点的凸包（Andrew's monotone chain 算法）
///
/// 返回凸包顶点，按逆时针顺序排列。O(n log n)。
pub fn convex_hull(points: &[Point2D]) -> Vec<Point2D> {
    if points.len() <= 1 {
        return points.to_vec();
    }

    let mut pts: Vec<Point2D> = points.to_vec();
    pts.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap()
            .then(a.y.partial_cmp(&b.y).unwrap())
    });
    pts.dedup_by(|a, b| (a.x - b.x).abs() < 1e-12 && (a.y - b.y).abs() < 1e-12);

    if pts.len() <= 2 {
        return pts;
    }

    // cross product of vectors OA and OB where O is origin
    fn cross(o: &Point2D, a: &Point2D, b: &Point2D) -> f64 {
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
    }

    let n = pts.len();
    let mut hull: Vec<Point2D> = Vec::with_capacity(2 * n);

    // 下凸包
    for i in 0..n {
        while hull.len() >= 2 && cross(&hull[hull.len() - 2], &hull[hull.len() - 1], &pts[i]) <= 0.0
        {
            hull.pop();
        }
        hull.push(pts[i]);
    }

    // 上凸包
    let lower_len = hull.len() + 1;
    for i in (0..n).rev() {
        while hull.len() >= lower_len
            && cross(&hull[hull.len() - 2], &hull[hull.len() - 1], &pts[i]) <= 0.0
        {
            hull.pop();
        }
        hull.push(pts[i]);
    }

    hull.pop(); // 移除最后一个重复的起点
    hull
}

/// 最小外接圆（Welzl 算法的确定性变体）
///
/// 返回包含所有输入点的最小圆。
pub fn min_enclosing_circle(points: &[Point2D]) -> Option<Circle2D> {
    if points.is_empty() {
        return None;
    }
    if points.len() == 1 {
        return Some(Circle2D::new(points[0], 0.0));
    }

    // 用简单 LCG 做确定性洗牌
    let mut pts: Vec<Point2D> = points.to_vec();
    let n = pts.len();
    let mut seed: u64 = 12345;
    for i in (1..n).rev() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let j = (seed >> 33) as usize % (i + 1);
        pts.swap(i, j);
    }

    let mut circle = circle_from_two(&pts[0], &pts[1]);

    for i in 2..n {
        if !circle_contains(&circle, &pts[i]) {
            circle = circle_from_two(&pts[0], &pts[i]);
            for j in 1..i {
                if !circle_contains(&circle, &pts[j]) {
                    circle = circle_from_two(&pts[j], &pts[i]);
                    for k in 0..j {
                        if !circle_contains(&circle, &pts[k]) {
                            circle = circle_from_three(&pts[k], &pts[j], &pts[i]);
                        }
                    }
                }
            }
        }
    }

    Some(circle)
}

fn circle_contains(c: &Circle2D, p: &Point2D) -> bool {
    c.center.distance_sq(p) <= (c.radius + 1e-10) * (c.radius + 1e-10)
}

fn circle_from_two(a: &Point2D, b: &Point2D) -> Circle2D {
    let center = Point2D::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
    let radius = a.distance_to(b) / 2.0;
    Circle2D::new(center, radius)
}

fn circle_from_three(a: &Point2D, b: &Point2D, c: &Point2D) -> Circle2D {
    let ax = a.x;
    let ay = a.y;
    let bx = b.x;
    let by = b.y;
    let cx = c.x;
    let cy = c.y;

    let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if d.abs() < 1e-12 {
        // 三点共线，取最远两点的直径圆
        let d_ab = a.distance_sq(b);
        let d_bc = b.distance_sq(c);
        let d_ac = a.distance_sq(c);
        if d_ab >= d_bc && d_ab >= d_ac {
            return circle_from_two(a, b);
        } else if d_bc >= d_ac {
            return circle_from_two(b, c);
        } else {
            return circle_from_two(a, c);
        }
    }

    let ux = ((ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by))
        / d;
    let uy = ((ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax))
        / d;
    let center = Point2D::new(ux, uy);
    let radius = center.distance_to(a);
    Circle2D::new(center, radius)
}

/// 最小面积外接矩形（旋转卡尺法）
///
/// 先计算凸包，再在凸包边上使用旋转卡尺找最小面积矩形。
pub fn min_area_rect(points: &[Point2D]) -> Option<RotatedRect2D> {
    if points.len() < 2 {
        return None;
    }

    let hull = convex_hull(points);
    let n = hull.len();

    if n == 1 {
        return Some(RotatedRect2D {
            center: hull[0],
            width: 0.0,
            height: 0.0,
            angle: 0.0,
        });
    }
    if n == 2 {
        let cx = (hull[0].x + hull[1].x) / 2.0;
        let cy = (hull[0].y + hull[1].y) / 2.0;
        let len = hull[0].distance_to(&hull[1]);
        let angle = (hull[1].y - hull[0].y).atan2(hull[1].x - hull[0].x);
        return Some(RotatedRect2D {
            center: Point2D::new(cx, cy),
            width: len,
            height: 0.0,
            angle,
        });
    }

    // 旋转卡尺
    let mut min_area = f64::INFINITY;
    let mut best_rect = RotatedRect2D {
        center: Point2D::new(0.0, 0.0),
        width: 0.0,
        height: 0.0,
        angle: 0.0,
    };

    for i in 0..n {
        let j = (i + 1) % n;
        let edge_x = hull[j].x - hull[i].x;
        let edge_y = hull[j].y - hull[i].y;
        let edge_len = (edge_x * edge_x + edge_y * edge_y).sqrt();
        if edge_len < 1e-12 {
            continue;
        }

        // 单位方向向量
        let ux = edge_x / edge_len;
        let uy = edge_y / edge_len;
        // 法向量
        let vx = -uy;
        let vy = ux;

        // 将所有凸包点投影到 (u, v) 坐标系
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;

        for p in &hull {
            let proj_u = p.x * ux + p.y * uy;
            let proj_v = p.x * vx + p.y * vy;
            if proj_u < min_u {
                min_u = proj_u;
            }
            if proj_u > max_u {
                max_u = proj_u;
            }
            if proj_v < min_v {
                min_v = proj_v;
            }
            if proj_v > max_v {
                max_v = proj_v;
            }
        }

        let width = max_u - min_u;
        let height = max_v - min_v;
        let area = width * height;

        if area < min_area {
            min_area = area;
            let center_u = (min_u + max_u) / 2.0;
            let center_v = (min_v + max_v) / 2.0;
            let cx = center_u * ux + center_v * vx;
            let cy = center_u * uy + center_v * vy;
            let angle = uy.atan2(ux);

            best_rect = RotatedRect2D {
                center: Point2D::new(cx, cy),
                width,
                height,
                angle,
            };
        }
    }

    Some(best_rect)
}

/// 最小二乘法拟合椭圆（直接法）
///
/// 拟合代数方程 ax² + bxy + cy² + dx + ey + f = 0，约束 4ac - b² = 1。
/// 使用 Fitzgibbon 简化方法：通过特征值分解将 6×6 广义特征值问题
/// 转化为 3×3 特征值问题。至少需要 5 个点。
pub fn fit_ellipse_least_squares(points: &[Point2D]) -> Option<Ellipse2D> {
    if points.len() < 5 {
        return None;
    }

    let n = points.len();

    // 先平移到质心以改善数值稳定性
    let mean_x: f64 = points.iter().map(|p| p.x).sum::<f64>() / n as f64;
    let mean_y: f64 = points.iter().map(|p| p.y).sum::<f64>() / n as f64;

    let centered: Vec<(f64, f64)> = points
        .iter()
        .map(|p| (p.x - mean_x, p.y - mean_y))
        .collect();

    // 构建设计矩阵的散布矩阵
    // D = [x², xy, y², x, y, 1] 对每个点
    // 我们需要 S = D^T * D (6×6)
    let mut s = [[0.0f64; 6]; 6];
    for &(x, y) in &centered {
        let d = [x * x, x * y, y * y, x, y, 1.0];
        for ii in 0..6 {
            for jj in ii..6 {
                s[ii][jj] += d[ii] * d[jj];
            }
        }
    }
    // 对称化
    for ii in 0..6 {
        for jj in 0..ii {
            s[ii][jj] = s[jj][ii];
        }
    }

    // 约束矩阵 C: 4ac - b² = 1
    // 分块：S = [[S1, S2], [S2^T, S3]], C = [[C1, 0], [0, 0]]
    // C1 = [[0,0,2],[0,-1,0],[2,0,0]]

    let s1 = [
        [s[0][0], s[0][1], s[0][2]],
        [s[1][0], s[1][1], s[1][2]],
        [s[2][0], s[2][1], s[2][2]],
    ];
    let s2 = [
        [s[0][3], s[0][4], s[0][5]],
        [s[1][3], s[1][4], s[1][5]],
        [s[2][3], s[2][4], s[2][5]],
    ];
    let s3 = [
        [s[3][3], s[3][4], s[3][5]],
        [s[4][3], s[4][4], s[4][5]],
        [s[5][3], s[5][4], s[5][5]],
    ];

    // S3_inv
    let s3_inv = mat3_inverse(&s3)?;

    // T = -S3_inv * S2^T
    let s2t = mat3_transpose(&s2);
    let neg_s3_inv = mat3_scale(&s3_inv, -1.0);
    let t = mat3_mul(&neg_s3_inv, &s2t);

    // M = S1 + S2 * T
    let s2_t = mat3_mul(&s2, &t);
    let m = mat3_add(&s1, &s2_t);

    // C1_inv * M 的特征值问题
    // C1_inv = [[0, 0, 0.5], [0, -1, 0], [0.5, 0, 0]]
    let c1_inv = [[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]];

    let mm = mat3_mul(&c1_inv, &m);

    // 求 mm 的特征值和特征向量
    let (eigenvalues, eigenvectors) = eigen3(&mm)?;

    // 选择满足 4ac - b² > 0 的特征向量（椭圆条件）
    // 在多个满足条件的中选择最小正特征值对应的
    let mut best_idx: Option<usize> = None;
    let mut best_eval = f64::INFINITY;
    for i in 0..3 {
        let a1 = eigenvectors[0][i];
        let b1 = eigenvectors[1][i];
        let c1 = eigenvectors[2][i];
        let cond = 4.0 * a1 * c1 - b1 * b1;
        if cond > 1e-15 && eigenvalues[i] > 0.0 && eigenvalues[i] < best_eval {
            best_eval = eigenvalues[i];
            best_idx = Some(i);
        }
    }

    // 如果没有正特征值满足条件，取 cond 最大的
    if best_idx.is_none() {
        let mut max_cond = f64::NEG_INFINITY;
        for i in 0..3 {
            let a1 = eigenvectors[0][i];
            let b1 = eigenvectors[1][i];
            let c1 = eigenvectors[2][i];
            let cond = 4.0 * a1 * c1 - b1 * b1;
            if cond > max_cond {
                max_cond = cond;
                best_idx = Some(i);
            }
        }
    }

    let idx = best_idx?;
    let a1 = [eigenvectors[0][idx], eigenvectors[1][idx], eigenvectors[2][idx]];
    // a2 = T * a1
    let a2 = mat3_vec_mul(&t, &a1);

    let (a, b, c, d, e, f) = (a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]);

    // 在平移坐标中求几何参数
    let ellipse_centered = algebraic_to_geometric(a, b, c, d, e, f)?;

    // 平移回原坐标
    Some(Ellipse2D::new(
        Point2D::new(
            ellipse_centered.center.x + mean_x,
            ellipse_centered.center.y + mean_y,
        ),
        ellipse_centered.semi_major,
        ellipse_centered.semi_minor,
        ellipse_centered.angle,
    ))
}

/// 将椭圆代数参数 (a,b,c,d,e,f) 转化为几何参数
fn algebraic_to_geometric(
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
) -> Option<Ellipse2D> {
    let disc = b * b - 4.0 * a * c;
    if disc >= 0.0 {
        return None; // 不是椭圆
    }

    // 中心
    let cx = (2.0 * c * d - b * e) / (b * b - 4.0 * a * c);
    let cy = (2.0 * a * e - b * d) / (b * b - 4.0 * a * c);

    // 旋转角
    let angle = if (a - c).abs() < 1e-15 {
        if b > 0.0 {
            std::f64::consts::FRAC_PI_4
        } else if b < 0.0 {
            -std::f64::consts::FRAC_PI_4
        } else {
            0.0
        }
    } else {
        0.5 * b.atan2(a - c)
    };

    // 半轴长度
    let num = 2.0
        * (a * e * e + c * d * d - b * d * e + (b * b - 4.0 * a * c) * f);
    let term1 = a + c;
    let term2 = ((a - c).powi(2) + b * b).sqrt();

    let denom1 = (b * b - 4.0 * a * c) * (term2 - term1);
    let denom2 = (b * b - 4.0 * a * c) * (-term2 - term1);

    if denom1 == 0.0 || denom2 == 0.0 {
        return None;
    }

    let semi_a_sq = num / denom1;
    let semi_b_sq = num / denom2;

    if semi_a_sq <= 0.0 || semi_b_sq <= 0.0 {
        return None;
    }

    let mut semi_major = semi_a_sq.sqrt();
    let mut semi_minor = semi_b_sq.sqrt();
    let mut final_angle = angle;

    if semi_major < semi_minor {
        std::mem::swap(&mut semi_major, &mut semi_minor);
        final_angle += std::f64::consts::FRAC_PI_2;
    }

    // 规范化角度到 [-π/2, π/2)
    while final_angle >= std::f64::consts::FRAC_PI_2 {
        final_angle -= std::f64::consts::PI;
    }
    while final_angle < -std::f64::consts::FRAC_PI_2 {
        final_angle += std::f64::consts::PI;
    }

    Some(Ellipse2D::new(
        Point2D::new(cx, cy),
        semi_major,
        semi_minor,
        final_angle,
    ))
}

// --- 3×3 矩阵工具函数 ---

type Mat3 = [[f64; 3]; 3];

fn mat3_inverse(m: &Mat3) -> Option<Mat3> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-20 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ])
}

fn mat3_transpose(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

fn mat3_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][j] + b[i][j];
        }
    }
    r
}

fn mat3_scale(m: &Mat3, s: f64) -> Mat3 {
    let mut r = *m;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] *= s;
        }
    }
    r
}

fn mat3_vec_mul(m: &Mat3, v: &[f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// 3×3 实矩阵特征值分解（QR 迭代法）
///
/// 返回 (eigenvalues, eigenvectors) 其中 eigenvectors[row][col] 是第 col 个特征向量的第 row 个分量。
fn eigen3(m: &Mat3) -> Option<([f64; 3], Mat3)> {
    let mut a = *m;
    let mut v: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    // Jacobi 迭代法
    for _ in 0..200 {
        // 找最大的非对角元素
        let mut max_val = 0.0f64;
        let mut p = 0;
        let mut q = 1;
        for i in 0..3 {
            for j in (i + 1)..3 {
                if a[i][j].abs() > max_val {
                    max_val = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }

        if max_val < 1e-15 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];

        let theta = if (app - aqq).abs() < 1e-15 {
            std::f64::consts::FRAC_PI_4
        } else {
            0.5 * (2.0 * apq / (app - aqq)).atan()
        };

        let cos_t = theta.cos();
        let sin_t = theta.sin();

        // Givens 旋转
        let mut new_a = a;
        for i in 0..3 {
            new_a[i][p] = a[i][p] * cos_t + a[i][q] * sin_t;
            new_a[i][q] = -a[i][p] * sin_t + a[i][q] * cos_t;
        }
        let temp = new_a;
        for j in 0..3 {
            new_a[p][j] = cos_t * temp[p][j] + sin_t * temp[q][j];
            new_a[q][j] = -sin_t * temp[p][j] + cos_t * temp[q][j];
        }
        a = new_a;

        // 累积特征向量
        let mut new_v = v;
        for i in 0..3 {
            new_v[i][p] = v[i][p] * cos_t + v[i][q] * sin_t;
            new_v[i][q] = -v[i][p] * sin_t + v[i][q] * cos_t;
        }
        v = new_v;
    }

    let eigenvalues = [a[0][0], a[1][1], a[2][2]];
    Some((eigenvalues, v))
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
    fn test_convex_hull_triangle() {
        // 三角形 + 内部点
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(4.0, 0.0),
            Point2D::new(2.0, 3.0),
            Point2D::new(2.0, 1.0), // 内部点
            Point2D::new(1.0, 0.5), // 内部点
        ];
        let hull = convex_hull(&points);
        assert_eq!(hull.len(), 3, "hull should have 3 vertices, got {:?}", hull);
    }

    #[test]
    fn test_convex_hull_square() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(1.0, 1.0),
            Point2D::new(0.0, 1.0),
            Point2D::new(0.5, 0.5), // 内部点
        ];
        let hull = convex_hull(&points);
        assert_eq!(hull.len(), 4, "hull should have 4 vertices, got {:?}", hull);
    }

    #[test]
    fn test_min_enclosing_circle_three_points() {
        // 三角形的外接圆
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(4.0, 0.0),
            Point2D::new(2.0, 2.0),
        ];
        let circle = min_enclosing_circle(&points).unwrap();
        // 所有点应该在圆上或圆内
        for p in &points {
            let d = circle.center.distance_to(p);
            assert!(d <= circle.radius + 1e-6, "point {:?} outside circle, d={}, r={}", p, d, circle.radius);
        }
    }

    #[test]
    fn test_min_enclosing_circle_diameter() {
        // 两点: 圆应该以两点为直径
        let points = vec![Point2D::new(0.0, 0.0), Point2D::new(4.0, 0.0)];
        let circle = min_enclosing_circle(&points).unwrap();
        assert!((circle.center.x - 2.0).abs() < 1e-6);
        assert!((circle.center.y - 0.0).abs() < 1e-6);
        assert!((circle.radius - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_min_area_rect_axis_aligned() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(4.0, 0.0),
            Point2D::new(4.0, 2.0),
            Point2D::new(0.0, 2.0),
        ];
        let rect = min_area_rect(&points).unwrap();
        assert!((rect.area() - 8.0).abs() < 1e-6, "area = {}", rect.area());
    }

    #[test]
    fn test_min_area_rect_rotated() {
        // 45度旋转的正方形
        let s = 1.0_f64 / 2.0_f64.sqrt();
        let points = vec![
            Point2D::new(s, 0.0),
            Point2D::new(0.0, s),
            Point2D::new(-s, 0.0),
            Point2D::new(0.0, -s),
        ];
        let rect = min_area_rect(&points).unwrap();
        // 该正方形面积 = (sqrt(2))^2 / 2... 实际是边长 sqrt(2)*s = 1 的正方形, 面积 = 1
        // 最小面积矩形应该是 1.0
        assert!((rect.area() - 1.0).abs() < 1e-4, "area = {}", rect.area());
    }

    #[test]
    fn test_ellipse2d_area() {
        let e = Ellipse2D::new(Point2D::new(0.0, 0.0), 3.0, 2.0, 0.0);
        let expected = std::f64::consts::PI * 3.0 * 2.0;
        assert!((e.area() - expected).abs() < 1e-10);
    }

    #[test]
    fn test_ellipse2d_perimeter() {
        // 圆的情况: a=b=r, 周长 = 2πr
        let e = Ellipse2D::new(Point2D::new(0.0, 0.0), 5.0, 5.0, 0.0);
        let expected = 2.0 * std::f64::consts::PI * 5.0;
        assert!((e.perimeter() - expected).abs() < 0.01, "perimeter = {}", e.perimeter());
    }

    #[test]
    fn test_ellipse2d_contains() {
        let e = Ellipse2D::new(Point2D::new(0.0, 0.0), 3.0, 2.0, 0.0);
        assert!(e.contains(&Point2D::new(0.0, 0.0)));  // 中心
        assert!(e.contains(&Point2D::new(2.0, 1.0)));  // 内部
        assert!(!e.contains(&Point2D::new(3.1, 0.0))); // 外部
        assert!(!e.contains(&Point2D::new(0.0, 2.1))); // 外部
    }

    #[test]
    fn test_ellipse2d_contains_rotated() {
        let e = Ellipse2D::new(
            Point2D::new(0.0, 0.0),
            4.0,
            1.0,
            std::f64::consts::FRAC_PI_4,
        );
        // 沿45度方向的点应该在内
        assert!(e.contains(&Point2D::new(2.0, 2.0)));
        // 沿垂直方向远离的点应该在外
        assert!(!e.contains(&Point2D::new(-2.0, 2.0)));
    }

    #[test]
    fn test_ellipse2d_to_contour() {
        let e = Ellipse2D::new(Point2D::new(5.0, 3.0), 4.0, 2.0, 0.0);
        let contour = e.to_contour(100);
        assert_eq!(contour.len(), 100);
        assert!(contour.is_closed());
        // 所有采样点应在椭圆上（contains 用 <=, 所以恰好在边上的点也满足）
        for p in contour.points() {
            let dx = p.x - 5.0;
            let dy = p.y - 3.0;
            let val = (dx / 4.0).powi(2) + (dy / 2.0).powi(2);
            assert!((val - 1.0).abs() < 1e-10, "point {:?} not on ellipse, val={}", p, val);
        }
    }

    #[test]
    fn test_fit_ellipse() {
        // 在已知椭圆上采样点（无旋转，更多采样点以提高精度）
        let true_ellipse = Ellipse2D::new(Point2D::new(10.0, 20.0), 5.0, 3.0, 0.0);
        let contour = true_ellipse.to_contour(100);
        let fitted = fit_ellipse_least_squares(contour.points()).unwrap();

        assert!(
            (fitted.center.x - 10.0).abs() < 0.5,
            "cx = {}",
            fitted.center.x
        );
        assert!(
            (fitted.center.y - 20.0).abs() < 0.5,
            "cy = {}",
            fitted.center.y
        );
        assert!(
            (fitted.semi_major - 5.0).abs() < 1.0,
            "semi_major = {}",
            fitted.semi_major
        );
        assert!(
            (fitted.semi_minor - 3.0).abs() < 1.0,
            "semi_minor = {}",
            fitted.semi_minor
        );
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
