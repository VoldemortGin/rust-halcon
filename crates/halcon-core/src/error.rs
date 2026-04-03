use thiserror::Error;

/// rust-halcon 统一错误类型
#[derive(Debug, Error)]
pub enum HalconError {
    #[error("图像格式不支持: {0}")]
    UnsupportedFormat(String),

    #[error("图像尺寸无效: {width}x{height}")]
    InvalidDimension { width: u32, height: u32 },

    #[error("通道数不匹配: 期望 {expected}, 实际 {actual}")]
    ChannelMismatch { expected: u32, actual: u32 },

    #[error("像素格式不匹配: 期望 {expected:?}, 实际 {actual:?}")]
    PixelFormatMismatch {
        expected: crate::PixelFormat,
        actual: crate::PixelFormat,
    },

    #[error("ROI 超出图像边界: roi=({x},{y},{w},{h}), 图像={img_w}x{img_h}")]
    RoiOutOfBounds {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        img_w: u32,
        img_h: u32,
    },

    #[error("索引越界: {0}")]
    IndexOutOfBounds(String),

    #[error("参数无效: {0}")]
    InvalidParameter(String),

    #[error("OpenCV 错误: {0}")]
    OpenCv(String),

    #[error("I/O 错误: {0}")]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    Other(String),
}

/// 统一 Result 类型
pub type HResult<T> = Result<T, HalconError>;
