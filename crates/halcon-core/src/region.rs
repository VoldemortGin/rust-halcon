use crate::error::{HResult, HalconError};
use serde::{Deserialize, Serialize};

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
}
