//! halcon-core: rust-halcon 机器视觉库的核心类型
//!
//! 本 crate 定义了所有核心数据结构，不依赖 OpenCV。
//! 算法层（halcon-imgproc 等）依赖此 crate 的类型。

pub mod comm;
pub mod contour;
pub mod error;
pub mod geometry;
pub mod hom_mat2d;
pub mod image;
pub mod object3d;
pub mod profiler;
pub mod region;

// 导出核心类型到 crate 根
pub use contour::{HContour, HContours, Point2D};
pub use error::{HResult, HalconError};
pub use geometry::{
    convex_hull, fit_ellipse_least_squares, min_area_rect, min_enclosing_circle, Circle2D,
    Ellipse2D, Line2D, LineSegment2D, RotatedRect2D,
};
pub use hom_mat2d::HomMat2D;
pub use image::{HImage, HImageView, PixelFormat};
pub use object3d::{BoundingBox3D, HeightMap, Point3D, PointCloud};
pub use profiler::{ProfileStats, Profiler, SystemInfo};
pub use comm::{SerialConfig, TcpClient, TcpServer};
pub use region::{connection, select_shape, HRegion, Run, ShapeFeature};
