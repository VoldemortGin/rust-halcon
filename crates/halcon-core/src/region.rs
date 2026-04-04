use crate::contour::{HContour, Point2D};
use crate::geometry::{self, Circle2D, Ellipse2D, RotatedRect2D};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// 行程编码的一段（Run）
///
/// 表示图像中某一行上的一段连续像素区域 [col_start, col_end]（包含两端）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Run {
    pub row: u32,
    pub col_start: u32,
    pub col_end: u32,
}

impl Run {
    pub fn new(row: u32, col_start: u32, col_end: u32) -> Self {
        debug_assert!(col_start <= col_end);
        Self {
            row,
            col_start,
            col_end,
        }
    }

    /// 该段的像素数
    pub fn length(&self) -> u32 {
        self.col_end - self.col_start + 1
    }
}

/// 行程编码（Run-Length Encoding）表示的二值区域
///
/// 这是 Halcon 的核心数据结构之一。相比位图掩膜，RLE 表示在工业视觉中
/// 更节省内存，集合运算更高效。
///
/// runs 必须按 (row, col_start) 排序，同一行的 runs 不重叠。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HRegion {
    runs: Vec<Run>,
}

impl HRegion {
    /// 创建空区域
    pub fn empty() -> Self {
        Self { runs: Vec::new() }
    }

    /// 从已排序的 runs 构建区域
    pub fn from_runs(runs: Vec<Run>) -> Self {
        let mut region = Self { runs };
        region.normalize();
        region
    }

    /// 从二值图像创建区域（非零像素为区域内）
    pub fn from_binary_image(data: &[u8], width: u32, height: u32, stride: u32) -> Self {
        let mut runs = Vec::new();
        for row in 0..height {
            let row_offset = row as usize * stride as usize;
            let mut col = 0u32;
            while col < width {
                // 跳过零像素
                if data[row_offset + col as usize] == 0 {
                    col += 1;
                    continue;
                }
                // 找到连续非零区间
                let col_start = col;
                while col < width && data[row_offset + col as usize] != 0 {
                    col += 1;
                }
                runs.push(Run::new(row, col_start, col - 1));
            }
        }
        Self { runs }
    }

    /// 创建矩形区域
    pub fn rectangle(row1: u32, col1: u32, row2: u32, col2: u32) -> Self {
        let mut runs = Vec::with_capacity((row2 - row1 + 1) as usize);
        for row in row1..=row2 {
            runs.push(Run::new(row, col1, col2));
        }
        Self { runs }
    }

    /// 创建圆形区域
    pub fn circle(center_row: f64, center_col: f64, radius: f64) -> Self {
        let r2 = radius * radius;
        let row_min = (center_row - radius).floor().max(0.0) as u32;
        let row_max = (center_row + radius).ceil() as u32;

        let mut runs = Vec::new();
        for row in row_min..=row_max {
            let dy = row as f64 - center_row;
            let dx_sq = r2 - dy * dy;
            if dx_sq < 0.0 {
                continue;
            }
            let dx = dx_sq.sqrt();
            let col_start = (center_col - dx).ceil().max(0.0) as u32;
            let col_end = (center_col + dx).floor() as u32;
            if col_start <= col_end {
                runs.push(Run::new(row, col_start, col_end));
            }
        }
        Self { runs }
    }

    // --- 访问器 ---

    pub fn runs(&self) -> &[Run] {
        &self.runs
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// 区域包含的像素总数
    pub fn area(&self) -> u64 {
        self.runs.iter().map(|r| r.length() as u64).sum()
    }

    /// 最小外接矩形 (row1, col1, row2, col2)
    pub fn bounding_box(&self) -> Option<(u32, u32, u32, u32)> {
        if self.runs.is_empty() {
            return None;
        }
        let row1 = self.runs.first().unwrap().row;
        let row2 = self.runs.last().unwrap().row;
        let col1 = self.runs.iter().map(|r| r.col_start).min().unwrap();
        let col2 = self.runs.iter().map(|r| r.col_end).max().unwrap();
        Some((row1, col1, row2, col2))
    }

    /// 区域重心 (row, col)
    pub fn centroid(&self) -> Option<(f64, f64)> {
        if self.runs.is_empty() {
            return None;
        }
        let mut sum_row: f64 = 0.0;
        let mut sum_col: f64 = 0.0;
        let mut total: f64 = 0.0;
        for run in &self.runs {
            let len = run.length() as f64;
            total += len;
            sum_row += run.row as f64 * len;
            // 该 run 的列中心
            sum_col += (run.col_start as f64 + run.col_end as f64) / 2.0 * len;
        }
        Some((sum_row / total, sum_col / total))
    }

    // --- 集合运算 ---

    /// 并集
    pub fn union(&self, other: &HRegion) -> HRegion {
        let mut runs = Vec::with_capacity(self.runs.len() + other.runs.len());
        runs.extend_from_slice(&self.runs);
        runs.extend_from_slice(&other.runs);
        let mut result = HRegion { runs };
        result.normalize();
        result
    }

    /// 交集
    pub fn intersection(&self, other: &HRegion) -> HRegion {
        let mut runs = Vec::new();
        let mut i = 0;
        let mut j = 0;

        while i < self.runs.len() && j < other.runs.len() {
            let a = &self.runs[i];
            let b = &other.runs[j];

            if a.row < b.row {
                i += 1;
            } else if a.row > b.row {
                j += 1;
            } else {
                // 同一行，计算列交集
                let col_start = a.col_start.max(b.col_start);
                let col_end = a.col_end.min(b.col_end);
                if col_start <= col_end {
                    runs.push(Run::new(a.row, col_start, col_end));
                }
                // 哪个 run 先结束就推进哪个
                if a.col_end <= b.col_end {
                    i += 1;
                } else {
                    j += 1;
                }
            }
        }

        HRegion { runs }
    }

    /// 差集 (self - other)
    pub fn difference(&self, other: &HRegion) -> HRegion {
        let mut runs = Vec::new();
        let mut j = 0;

        for a in &self.runs {
            let mut col = a.col_start;

            // 找到同一行中 other 的 runs
            while j < other.runs.len() && other.runs[j].row < a.row {
                j += 1;
            }

            let mut k = j;
            while k < other.runs.len() && other.runs[k].row == a.row {
                let b = &other.runs[k];
                if b.col_start > a.col_end {
                    break;
                }
                if b.col_end >= col && b.col_start <= a.col_end {
                    if col < b.col_start {
                        runs.push(Run::new(a.row, col, b.col_start - 1));
                    }
                    col = b.col_end + 1;
                }
                k += 1;
            }

            if col <= a.col_end {
                runs.push(Run::new(a.row, col, a.col_end));
            }
        }

        HRegion { runs }
    }

    /// 补集（在给定图像尺寸内）
    pub fn complement(&self, width: u32, height: u32) -> HRegion {
        let full = HRegion::rectangle(0, 0, height - 1, width - 1);
        full.difference(self)
    }

    /// 将区域转换为二值图像数据（非零 = 区域内，0 = 区域外）
    ///
    /// 返回 `width * height` 字节的 Vec，stride = width。
    pub fn to_image(&self, width: u32, height: u32) -> Vec<u8> {
        let mut data = vec![0u8; (width * height) as usize];
        for run in &self.runs {
            if run.row >= height {
                continue;
            }
            let row_offset = run.row as usize * width as usize;
            let c_start = run.col_start.min(width - 1) as usize;
            let c_end = run.col_end.min(width - 1) as usize;
            for c in c_start..=c_end {
                data[row_offset + c] = 255;
            }
        }
        data
    }

    /// 检查点是否在区域内
    pub fn contains(&self, row: u32, col: u32) -> bool {
        self.runs
            .iter()
            .any(|r| r.row == row && col >= r.col_start && col <= r.col_end)
    }

    // --- 内部方法 ---

    /// 排序并合并重叠的 runs
    fn normalize(&mut self) {
        if self.runs.len() <= 1 {
            return;
        }

        self.runs
            .sort_by(|a, b| a.row.cmp(&b.row).then(a.col_start.cmp(&b.col_start)));

        let mut merged = Vec::with_capacity(self.runs.len());
        let mut current = self.runs[0];

        for run in &self.runs[1..] {
            if run.row == current.row && run.col_start <= current.col_end + 1 {
                // 重叠或相邻，合并
                current.col_end = current.col_end.max(run.col_end);
            } else {
                merged.push(current);
                current = *run;
            }
        }
        merged.push(current);
        self.runs = merged;
    }

    // --- 形状特征 ---

    /// 区域周长
    ///
    /// 对于 RLE 区域，通过计算边界贡献来得出：
    /// - 每个 run 的左右端各贡献 1（共 2）
    /// - 每个 run 的每个像素，如果上方或下方没有被同区域覆盖，则贡献 1
    pub fn perimeter(&self) -> f64 {
        if self.runs.is_empty() {
            return 0.0;
        }

        // 按行分组 runs，方便查找相邻行
        let mut rows_map: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for run in &self.runs {
            rows_map
                .entry(run.row)
                .or_default()
                .push((run.col_start, run.col_end));
        }

        let mut perim: f64 = 0.0;

        for run in &self.runs {
            let len = run.length() as f64;

            // 左右边各贡献 1
            perim += 2.0;

            // 上边和下边：对于 run 的每个像素列，检查上/下行是否覆盖
            for (dr_row, contribution_per_exposed) in
                [(run.row.wrapping_sub(1), 1.0), (run.row + 1, 1.0)]
            {
                if let Some(adj_runs) = rows_map.get(&dr_row) {
                    // 计算该 run 与相邻行 runs 的列交集长度
                    let mut covered: f64 = 0.0;
                    for &(cs, ce) in adj_runs {
                        let overlap_start = run.col_start.max(cs);
                        let overlap_end = run.col_end.min(ce);
                        if overlap_start <= overlap_end {
                            covered += (overlap_end - overlap_start + 1) as f64;
                        }
                    }
                    // 未被覆盖的像素贡献边界
                    perim += (len - covered) * contribution_per_exposed;
                } else {
                    // 相邻行完全没有覆盖
                    perim += len;
                }
            }
        }

        perim
    }

    /// 紧凑度 = perimeter² / (4π × area)
    ///
    /// 完美圆的紧凑度为 1.0，形状越不规则值越大。
    pub fn compactness(&self) -> f64 {
        let a = self.area() as f64;
        if a == 0.0 {
            return 0.0;
        }
        let p = self.perimeter();
        p * p / (4.0 * std::f64::consts::PI * a)
    }

    /// 圆度 = 4π × area / perimeter²
    ///
    /// 完美圆的圆度为 1.0，是紧凑度的倒数。
    pub fn circularity(&self) -> f64 {
        let p = self.perimeter();
        if p == 0.0 {
            return 0.0;
        }
        let a = self.area() as f64;
        4.0 * std::f64::consts::PI * a / (p * p)
    }

    /// 矩形度 = area / (width × height)
    ///
    /// 完美矩形的矩形度为 1.0。
    pub fn rectangularity(&self) -> f64 {
        if let Some((r1, c1, r2, c2)) = self.bounding_box() {
            let bb_area = (r2 - r1 + 1) as f64 * (c2 - c1 + 1) as f64;
            if bb_area == 0.0 {
                return 0.0;
            }
            self.area() as f64 / bb_area
        } else {
            0.0
        }
    }

    /// 纵横比 = max(width, height) / min(width, height)
    ///
    /// 正方形的纵横比为 1.0。
    pub fn aspect_ratio(&self) -> f64 {
        if let Some((r1, c1, r2, c2)) = self.bounding_box() {
            let w = (c2 - c1 + 1) as f64;
            let h = (r2 - r1 + 1) as f64;
            let max_dim = w.max(h);
            let min_dim = w.min(h);
            if min_dim == 0.0 {
                return 0.0;
            }
            max_dim / min_dim
        } else {
            0.0
        }
    }

    /// 二阶中心矩 (μ20, μ02, μ11)
    ///
    /// 标准图像处理定义：
    /// - μ20 = Σ(col - cx)² — 列方向的扩展
    /// - μ02 = Σ(row - cy)² — 行方向的扩展
    /// - μ11 = Σ(col - cx)(row - cy)
    pub fn moments(&self) -> (f64, f64, f64) {
        if self.runs.is_empty() {
            return (0.0, 0.0, 0.0);
        }

        let (cy, cx) = match self.centroid() {
            Some(c) => c,
            None => return (0.0, 0.0, 0.0),
        };

        let mut mu20: f64 = 0.0;
        let mut mu02: f64 = 0.0;
        let mut mu11: f64 = 0.0;

        for run in &self.runs {
            let r = run.row as f64;
            let dr = r - cy;
            for c in run.col_start..=run.col_end {
                let dc = c as f64 - cx;
                mu20 += dc * dc;
                mu02 += dr * dr;
                mu11 += dc * dr;
            }
        }

        (mu20, mu02, mu11)
    }

    /// 主轴方向角（弧度）
    ///
    /// 由二阶中心矩计算，返回值范围 [-π/2, π/2]。
    pub fn orientation(&self) -> f64 {
        let (mu20, mu02, mu11) = self.moments();
        let denom = mu20 - mu02;
        if denom.abs() < 1e-15 && mu11.abs() < 1e-15 {
            return 0.0;
        }
        0.5 * (2.0 * mu11).atan2(denom)
    }

    // --- 凸包与外接形状 ---

    /// 提取区域边界像素坐标（凸包/拟合的输入）
    ///
    /// 对每个 run，取左右端点。坐标使用像素中心。
    fn boundary_points(&self) -> Vec<Point2D> {
        if self.runs.is_empty() {
            return Vec::new();
        }
        let mut points = Vec::with_capacity(self.runs.len() * 2);
        for run in &self.runs {
            // (col, row) 对应 (x, y)
            points.push(Point2D::new(run.col_start as f64, run.row as f64));
            if run.col_end != run.col_start {
                points.push(Point2D::new(run.col_end as f64, run.row as f64));
            }
        }
        points
    }

    /// 提取区域边界像素坐标（使用像素边界而非中心，用于面积精确计算）
    ///
    /// 每个像素占据 [col-0.5, col+0.5] x [row-0.5, row+0.5]。
    /// 对每个 run，生成四个角点以覆盖完整像素范围。
    fn boundary_points_pixel_extent(&self) -> Vec<Point2D> {
        if self.runs.is_empty() {
            return Vec::new();
        }
        let mut points = Vec::with_capacity(self.runs.len() * 4);
        for run in &self.runs {
            let y_lo = run.row as f64 - 0.5;
            let y_hi = run.row as f64 + 0.5;
            let x_lo = run.col_start as f64 - 0.5;
            let x_hi = run.col_end as f64 + 0.5;
            points.push(Point2D::new(x_lo, y_lo));
            points.push(Point2D::new(x_hi, y_lo));
            points.push(Point2D::new(x_lo, y_hi));
            points.push(Point2D::new(x_hi, y_hi));
        }
        points
    }

    /// 凸包轮廓
    pub fn convex_hull_contour(&self) -> HContour {
        let pts = self.boundary_points();
        let hull = geometry::convex_hull(&pts);
        HContour::from_points(hull, true)
    }

    /// 凸包区域（填充）
    ///
    /// 使用像素边界坐标计算凸包，然后扫描线填充。
    pub fn convex_hull_region(&self) -> HRegion {
        let hull = geometry::convex_hull(&self.boundary_points_pixel_extent());
        if hull.len() < 3 {
            return self.clone();
        }
        polygon_to_region(&hull)
    }

    /// 最小外接圆
    pub fn min_enclosing_circle(&self) -> Option<Circle2D> {
        let pts = self.boundary_points_pixel_extent();
        geometry::min_enclosing_circle(&pts)
    }

    /// 最小面积外接矩形
    pub fn min_area_rect(&self) -> Option<RotatedRect2D> {
        let pts = self.boundary_points_pixel_extent();
        geometry::min_area_rect(&pts)
    }

    /// 椭圆拟合
    pub fn ellipse_fit(&self) -> Option<Ellipse2D> {
        let pts = self.boundary_points();
        geometry::fit_ellipse_least_squares(&pts)
    }

    /// 凸度 = area / convex_hull_area
    ///
    /// 凸形区域为 1.0，凹形区域 < 1.0。
    pub fn convexity(&self) -> f64 {
        let area = self.area() as f64;
        if area == 0.0 {
            return 0.0;
        }
        let hull_area = self.convex_hull_region().area() as f64;
        if hull_area == 0.0 {
            return 0.0;
        }
        area / hull_area
    }
}

/// 将凸多边形（逆时针顶点）转换为 RLE 区域
fn polygon_to_region(vertices: &[Point2D]) -> HRegion {
    if vertices.is_empty() {
        return HRegion::empty();
    }

    // 找 y(row) 范围
    let min_y = vertices
        .iter()
        .map(|p| p.y.floor() as i64)
        .min()
        .unwrap();
    let max_y = vertices
        .iter()
        .map(|p| p.y.ceil() as i64)
        .max()
        .unwrap();

    let n = vertices.len();
    let mut runs = Vec::new();

    for row in min_y..=max_y {
        let y = row as f64;
        // 扫描线与多边形的交点
        let mut intersections = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            let (y0, y1) = (vertices[i].y, vertices[j].y);
            let (x0, x1) = (vertices[i].x, vertices[j].x);

            if (y0 <= y && y1 > y) || (y1 <= y && y0 > y) {
                let t = (y - y0) / (y1 - y0);
                intersections.push(x0 + t * (x1 - x0));
            }
        }

        intersections.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // 配对填充
        let mut i = 0;
        while i + 1 < intersections.len() {
            let col_start = intersections[i].ceil().max(0.0) as u32;
            let col_end = intersections[i + 1].floor() as u32;
            if row >= 0 && col_start <= col_end {
                runs.push(Run::new(row as u32, col_start, col_end));
            }
            i += 2;
        }
    }

    HRegion::from_runs(runs)
}

// --- Union-Find 数据结构（用于连通域分析）---

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            self.parent[x] = self.find(self.parent[x]);
        }
        self.parent[x]
    }

    fn union(&mut self, x: usize, y: usize) {
        let rx = self.find(x);
        let ry = self.find(y);
        if rx == ry {
            return;
        }
        match self.rank[rx].cmp(&self.rank[ry]) {
            std::cmp::Ordering::Less => self.parent[rx] = ry,
            std::cmp::Ordering::Greater => self.parent[ry] = rx,
            std::cmp::Ordering::Equal => {
                self.parent[ry] = rx;
                self.rank[rx] += 1;
            }
        }
    }
}

/// 连通域分析（Connected Component Labeling）
///
/// 对 RLE 区域执行连通域分析，返回各个独立连通域。
/// 使用两遍算法 + Union-Find 处理标签等价。
///
/// 两个 run 在相邻行上连通的条件：列范围有交集。
pub fn connection(region: &HRegion) -> Vec<HRegion> {
    let runs = region.runs();
    if runs.is_empty() {
        return Vec::new();
    }

    let n = runs.len();
    let mut uf = UnionFind::new(n);

    // runs 已按 (row, col_start) 排序
    // 按行分组，方便查找相邻行的 runs
    let mut row_ranges: Vec<(u32, usize, usize)> = Vec::new(); // (row, start_idx, end_idx)
    {
        let mut start = 0;
        while start < n {
            let row = runs[start].row;
            let mut end = start + 1;
            while end < n && runs[end].row == row {
                end += 1;
            }
            row_ranges.push((row, start, end));
            start = end;
        }
    }

    // 第一遍：对相邻行的 runs 进行 union
    for w in row_ranges.windows(2) {
        let (row_a, a_start, a_end) = w[0];
        let (row_b, b_start, b_end) = w[1];

        // 只处理真正相邻的行
        if row_b != row_a + 1 {
            continue;
        }

        // 双指针扫描两行的 runs，找列范围有交集的
        let mut bi = b_start;
        for ai in a_start..a_end {
            let a_run = &runs[ai];
            // 推进 b 指针直到列范围可能重叠
            while bi < b_end && runs[bi].col_end < a_run.col_start {
                bi += 1;
            }
            // 检查所有可能重叠的 b runs
            let mut bj = bi;
            while bj < b_end && runs[bj].col_start <= a_run.col_end {
                // runs[bj].col_end >= a_run.col_start (因为 bi 跳过了)
                // runs[bj].col_start <= a_run.col_end (循环条件)
                // 所以列范围有交集 -> 连通
                uf.union(ai, bj);
                bj += 1;
            }
        }
    }

    // 第二遍：按根标签分组
    let mut groups: HashMap<usize, Vec<Run>> = HashMap::new();
    for i in 0..n {
        let root = uf.find(i);
        groups.entry(root).or_default().push(runs[i]);
    }

    // 转换为 HRegion 列表
    let mut result: Vec<HRegion> = groups
        .into_values()
        .map(|runs| HRegion::from_runs(runs))
        .collect();

    // 按第一个 run 的位置排序，保证稳定输出
    result.sort_by(|a, b| {
        let ar = a.runs().first().unwrap();
        let br = b.runs().first().unwrap();
        ar.row
            .cmp(&br.row)
            .then(ar.col_start.cmp(&br.col_start))
    });

    result
}

/// 形状特征枚举
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapeFeature {
    /// 面积（像素数）
    Area,
    /// 紧凑度 = perimeter² / (4π × area)
    Compactness,
    /// 圆度 = 4π × area / perimeter²
    Circularity,
    /// 矩形度 = area / (width × height)
    Rectangularity,
    /// 主轴方向角（弧度）
    Orientation,
    /// 纵横比 = max(w,h) / min(w,h)
    AspectRatio,
}

/// 按形状特征筛选区域
///
/// 返回特征值在 [min, max] 范围内的区域。
pub fn select_shape(regions: &[HRegion], feature: ShapeFeature, min: f64, max: f64) -> Vec<HRegion> {
    regions
        .iter()
        .filter(|r| {
            let val = match feature {
                ShapeFeature::Area => r.area() as f64,
                ShapeFeature::Compactness => r.compactness(),
                ShapeFeature::Circularity => r.circularity(),
                ShapeFeature::Rectangularity => r.rectangularity(),
                ShapeFeature::Orientation => r.orientation(),
                ShapeFeature::AspectRatio => r.aspect_ratio(),
            };
            val >= min && val <= max
        })
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rectangle_area() {
        let r = HRegion::rectangle(0, 0, 9, 9);
        assert_eq!(r.area(), 100);
    }

    #[test]
    fn test_circle() {
        let r = HRegion::circle(50.0, 50.0, 10.0);
        // 圆的面积约 π*r² ≈ 314
        let area = r.area();
        assert!(area > 280 && area < 340, "area = {}", area);
    }

    #[test]
    fn test_union() {
        let a = HRegion::rectangle(0, 0, 4, 4);
        let b = HRegion::rectangle(3, 3, 7, 7);
        let u = a.union(&b);
        // 两个矩形的并集
        assert!(u.contains(0, 0));
        assert!(u.contains(7, 7));
        assert!(u.contains(3, 3));
    }

    #[test]
    fn test_intersection() {
        let a = HRegion::rectangle(0, 0, 4, 4);
        let b = HRegion::rectangle(3, 3, 7, 7);
        let inter = a.intersection(&b);
        // 交集应该是 (3,3)-(4,4)
        assert_eq!(inter.area(), 4); // 2x2 = 4
        assert!(inter.contains(3, 3));
        assert!(inter.contains(4, 4));
        assert!(!inter.contains(2, 2));
        assert!(!inter.contains(5, 5));
    }

    #[test]
    fn test_difference() {
        let a = HRegion::rectangle(0, 0, 4, 4);
        let b = HRegion::rectangle(3, 3, 7, 7);
        let diff = a.difference(&b);
        assert!(diff.contains(0, 0));
        assert!(diff.contains(2, 4));
        assert!(!diff.contains(3, 3));
        assert!(!diff.contains(4, 4));
    }

    #[test]
    fn test_centroid() {
        let r = HRegion::rectangle(0, 0, 9, 9);
        let (cy, cx) = r.centroid().unwrap();
        assert!((cy - 4.5).abs() < 0.01);
        assert!((cx - 4.5).abs() < 0.01);
    }

    #[test]
    fn test_bounding_box() {
        let r = HRegion::circle(50.0, 50.0, 10.0);
        let (r1, c1, r2, c2) = r.bounding_box().unwrap();
        assert_eq!(r1, 40);
        assert_eq!(r2, 60);
        assert!(c1 >= 40 && c1 <= 41);
        assert!(c2 >= 59 && c2 <= 60);
    }

    // --- 连通域分析测试 ---

    #[test]
    fn test_connection_two_separate_rectangles() {
        // 两个不相邻的矩形
        let a = HRegion::rectangle(0, 0, 2, 2);
        let b = HRegion::rectangle(5, 5, 7, 7);
        let combined = a.union(&b);
        let components = connection(&combined);
        assert_eq!(components.len(), 2);
        assert_eq!(components[0].area(), 9); // 3x3
        assert_eq!(components[1].area(), 9); // 3x3
    }

    #[test]
    fn test_connection_single_region() {
        let r = HRegion::rectangle(0, 0, 4, 4);
        let components = connection(&r);
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].area(), 25);
    }

    #[test]
    fn test_connection_l_shape() {
        // L 形区域：垂直部分 + 水平部分，连通
        let vert = HRegion::rectangle(0, 0, 4, 1);
        let horiz = HRegion::rectangle(4, 0, 4, 4);
        let l_shape = vert.union(&horiz);
        let components = connection(&l_shape);
        assert_eq!(components.len(), 1, "L-shape should be one connected component");
    }

    #[test]
    fn test_connection_diagonal_not_connected() {
        // 对角相邻的两个像素不连通（4-connectivity）
        let r = HRegion::from_runs(vec![Run::new(0, 0, 0), Run::new(1, 1, 1)]);
        let components = connection(&r);
        assert_eq!(components.len(), 2, "Diagonal pixels are not 4-connected");
    }

    #[test]
    fn test_connection_empty() {
        let r = HRegion::empty();
        let components = connection(&r);
        assert_eq!(components.len(), 0);
    }

    #[test]
    fn test_connection_three_components() {
        let a = HRegion::rectangle(0, 0, 1, 1);
        let b = HRegion::rectangle(0, 5, 1, 6);
        let c = HRegion::rectangle(5, 0, 6, 1);
        let combined = a.union(&b).union(&c);
        let components = connection(&combined);
        assert_eq!(components.len(), 3);
    }

    // --- 形状特征测试 ---

    #[test]
    fn test_perimeter_rectangle() {
        let r = HRegion::rectangle(0, 0, 3, 4);
        // 4x5 rectangle: perimeter = 2*(4+5) = 18
        // RLE perimeter counts boundary pixels:
        // top/bottom: 5 pixels each exposed on top/bottom = 5+5 = 10
        // left/right: 4 rows * 2 = 8
        // Internal rows top/bottom edges: middle rows have 5 covered top + 5 covered bottom
        // Actual: each of 4 rows contributes 2 for L/R edges = 8
        // Row 0: 5 exposed on top + 0 bottom (row 1 covers all) = 5
        // Row 1: 0 top + 0 bottom = 0
        // Row 2: 0 top + 0 bottom = 0
        // Row 3: 0 top + 5 exposed on bottom = 5
        // Total = 8 (L/R) + 5 + 5 = 18
        let p = r.perimeter();
        assert!((p - 18.0).abs() < 0.01, "perimeter = {}", p);
    }

    #[test]
    fn test_perimeter_single_pixel() {
        let r = HRegion::from_runs(vec![Run::new(5, 5, 5)]);
        // Single pixel: 4 edges
        let p = r.perimeter();
        assert!((p - 4.0).abs() < 0.01, "perimeter = {}", p);
    }

    #[test]
    fn test_rectangularity() {
        let r = HRegion::rectangle(0, 0, 9, 9);
        let rect = r.rectangularity();
        assert!((rect - 1.0).abs() < 0.01, "rectangularity = {}", rect);
    }

    #[test]
    fn test_aspect_ratio_square() {
        let r = HRegion::rectangle(0, 0, 9, 9);
        let ar = r.aspect_ratio();
        assert!((ar - 1.0).abs() < 0.01, "aspect_ratio = {}", ar);
    }

    #[test]
    fn test_aspect_ratio_elongated() {
        let r = HRegion::rectangle(0, 0, 1, 9);
        let ar = r.aspect_ratio();
        assert!((ar - 5.0).abs() < 0.01, "aspect_ratio = {}", ar);
    }

    #[test]
    fn test_circularity_circle() {
        // Large circle for better approximation
        let r = HRegion::circle(100.0, 100.0, 50.0);
        let circ = r.circularity();
        // RLE perimeter is a coarse boundary count, so circularity won't be
        // exactly 1.0 for discrete circles. Should be reasonable (> 0.5).
        // Circle should still be more circular than a long rectangle.
        assert!(circ > 0.5 && circ <= 1.0, "circularity = {}", circ);

        // Verify circle is more circular than elongated rectangle
        let rect = HRegion::rectangle(0, 0, 1, 49);
        assert!(circ > rect.circularity());
    }

    #[test]
    fn test_compactness_circle() {
        let r = HRegion::circle(100.0, 100.0, 50.0);
        let comp = r.compactness();
        // Compactness >= 1.0 always. Circle should be less compact
        // (closer to 1) than elongated shapes.
        assert!(comp >= 1.0 && comp < 2.0, "compactness = {}", comp);

        let rect = HRegion::rectangle(0, 0, 1, 49);
        assert!(comp < rect.compactness());
    }

    #[test]
    fn test_moments_symmetric() {
        // Square centered at origin: μ11 should be ~0
        let r = HRegion::rectangle(0, 0, 9, 9);
        let (mu20, mu02, mu11) = r.moments();
        assert!(mu11.abs() < 0.01, "mu11 = {}", mu11);
        // Symmetric square: μ20 ≈ μ02
        assert!((mu20 - mu02).abs() < 0.01, "mu20={}, mu02={}", mu20, mu02);
    }

    #[test]
    fn test_orientation_horizontal() {
        // Wide rectangle: major axis is horizontal -> orientation ~ 0
        let r = HRegion::rectangle(0, 0, 1, 19);
        let angle = r.orientation();
        assert!(
            angle.abs() < 0.2,
            "orientation of wide rect = {} rad",
            angle
        );
    }

    // --- select_shape 测试 ---

    #[test]
    fn test_select_shape_by_area() {
        let small = HRegion::rectangle(0, 0, 1, 1); // area = 4
        let big = HRegion::rectangle(10, 10, 19, 19); // area = 100
        let regions = vec![small, big];
        let selected = select_shape(&regions, ShapeFeature::Area, 50.0, 200.0);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].area(), 100);
    }

    #[test]
    fn test_convexity_rectangle() {
        // 矩形是凸形，convexity 应该约 1.0
        let r = HRegion::rectangle(0, 0, 9, 9);
        let c = r.convexity();
        assert!(
            (c - 1.0).abs() < 0.1,
            "rectangle convexity = {}",
            c
        );
    }

    #[test]
    fn test_convexity_l_shape() {
        // L 形 < 1.0
        let vert = HRegion::rectangle(0, 0, 9, 2);
        let horiz = HRegion::rectangle(7, 0, 9, 9);
        let l_shape = vert.union(&horiz);
        let c = l_shape.convexity();
        assert!(c < 0.9, "L-shape convexity = {} (should be < 0.9)", c);
        assert!(c > 0.0, "L-shape convexity = {} (should be > 0)", c);
    }

    #[test]
    fn test_convex_hull_contour() {
        let r = HRegion::rectangle(0, 0, 4, 4);
        let hull = r.convex_hull_contour();
        assert!(hull.is_closed());
        // 矩形的凸包应该是 4 个顶点
        assert!(
            hull.len() == 4,
            "rectangle hull should have 4 vertices, got {}",
            hull.len()
        );
    }

    #[test]
    fn test_region_min_enclosing_circle() {
        let r = HRegion::rectangle(0, 0, 9, 9);
        let circle = r.min_enclosing_circle().unwrap();
        // 10x10 矩形, 对角线 = sqrt(81+81) = 9*sqrt(2)
        // 圆心应该大约在 (4.5, 4.5), 半径约 9*sqrt(2)/2
        assert!((circle.center.x - 4.5).abs() < 1.0, "cx = {}", circle.center.x);
        assert!((circle.center.y - 4.5).abs() < 1.0, "cy = {}", circle.center.y);
    }

    #[test]
    fn test_region_min_area_rect() {
        let r = HRegion::rectangle(0, 0, 9, 19);
        let rect = r.min_area_rect().unwrap();
        // 10x20 矩形的最小面积矩形面积应该约 200
        assert!(
            (rect.area() - 200.0).abs() < 20.0,
            "min area rect area = {}",
            rect.area()
        );
    }

    #[test]
    fn test_select_shape_by_rectangularity() {
        let rect = HRegion::rectangle(0, 0, 9, 9); // rectangularity = 1.0
        let circle = HRegion::circle(50.0, 50.0, 20.0); // rectangularity < 1.0
        let regions = vec![rect, circle];
        let selected = select_shape(&regions, ShapeFeature::Rectangularity, 0.95, 1.05);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].area(), 100);
    }
}
