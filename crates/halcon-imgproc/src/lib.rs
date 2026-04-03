//! halcon-imgproc: 图像处理算法模块
//!
//! 封装 OpenCV 算法，提供基于 HImage 的 Rust 友好 API。
//! OpenCV 的 Mat 类型被隔离在本 crate 内部，不对外暴露。

mod convert;

pub mod contours;
pub mod edge;
pub mod filter;
pub mod morphology;
pub mod threshold;

// 导出常用函数
pub use contours::{find_contours, equalize_hist, RetrievalMode};
pub use edge::{canny, laplacian, sobel};
pub use filter::{bilateral_filter, gaussian_blur, mean_blur, median_blur};
pub use morphology::{black_hat, closing, dilate, erode, opening, top_hat, KernelShape};
pub use threshold::{adaptive_threshold, otsu_threshold, threshold, threshold_to_region};
