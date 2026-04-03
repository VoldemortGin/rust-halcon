use crate::error::{HResult, HalconError};
use serde::{Deserialize, Serialize};

/// 像素格式
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PixelFormat {
    /// 8-bit 灰度
    Mono8,
    /// 16-bit 灰度
    Mono16,
    /// 32-bit 浮点灰度
    Float32,
    /// 3 通道 RGB，每通道 8-bit
    Rgb24,
    /// 3 通道 BGR，每通道 8-bit（OpenCV 默认格式）
    Bgr24,
    /// 4 通道 RGBA，每通道 8-bit
    Rgba32,
    /// 4 通道 BGRA，每通道 8-bit
    Bgra32,
}

impl PixelFormat {
    /// 每个像素的字节数
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Mono8 => 1,
            Self::Mono16 => 2,
            Self::Float32 => 4,
            Self::Rgb24 | Self::Bgr24 => 3,
            Self::Rgba32 | Self::Bgra32 => 4,
        }
    }

    /// 通道数
    pub fn channels(self) -> u32 {
        match self {
            Self::Mono8 | Self::Mono16 | Self::Float32 => 1,
            Self::Rgb24 | Self::Bgr24 => 3,
            Self::Rgba32 | Self::Bgra32 => 4,
        }
    }

    /// 每通道的位深
    pub fn bit_depth(self) -> u32 {
        match self {
            Self::Mono8 | Self::Rgb24 | Self::Bgr24 | Self::Rgba32 | Self::Bgra32 => 8,
            Self::Mono16 => 16,
            Self::Float32 => 32,
        }
    }
}

/// 核心图像类型 —— 拥有数据所有权
///
/// 内部存储为连续的字节数组，行优先排列。
/// stride 可能大于 width * bytes_per_pixel（行尾可能有 padding）。
#[derive(Debug, Clone)]
pub struct HImage {
    data: Vec<u8>,
    width: u32,
    height: u32,
    stride: u32,
    format: PixelFormat,
}

impl HImage {
    /// 从原始字节数据创建图像（拷贝数据）
    pub fn new(
        data: &[u8],
        width: u32,
        height: u32,
        stride: u32,
        format: PixelFormat,
    ) -> HResult<Self> {
        let expected_len = stride as usize * height as usize;
        if data.len() < expected_len {
            return Err(HalconError::InvalidParameter(format!(
                "数据长度不足: 需要 {} 字节, 实际 {} 字节",
                expected_len,
                data.len()
            )));
        }
        if width == 0 || height == 0 {
            return Err(HalconError::InvalidDimension { width, height });
        }
        let min_stride = width * format.bytes_per_pixel() as u32;
        if stride < min_stride {
            return Err(HalconError::InvalidParameter(format!(
                "stride ({}) 小于最小值 ({})",
                stride, min_stride
            )));
        }

        Ok(Self {
            data: data[..expected_len].to_vec(),
            width,
            height,
            stride,
            format,
        })
    }

    /// 创建指定尺寸的空白图像（全黑）
    pub fn zeros(width: u32, height: u32, format: PixelFormat) -> HResult<Self> {
        if width == 0 || height == 0 {
            return Err(HalconError::InvalidDimension { width, height });
        }
        let stride = width * format.bytes_per_pixel() as u32;
        let data = vec![0u8; stride as usize * height as usize];
        Ok(Self {
            data,
            width,
            height,
            stride,
            format,
        })
    }

    /// 创建同尺寸同格式的空白图像
    pub fn clone_layout(&self) -> Self {
        Self {
            data: vec![0u8; self.data.len()],
            width: self.width,
            height: self.height,
            stride: self.stride,
            format: self.format,
        }
    }

    /// 从拥有的 Vec 直接构建（零拷贝，调用者确保数据有效）
    ///
    /// # Safety
    /// 调用者需确保 data 长度 >= stride * height，且数据格式匹配。
    pub unsafe fn from_raw_vec(
        data: Vec<u8>,
        width: u32,
        height: u32,
        stride: u32,
        format: PixelFormat,
    ) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            format,
        }
    }

    // --- 访问器 ---

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn stride(&self) -> u32 {
        self.stride
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    pub fn channels(&self) -> u32 {
        self.format.channels()
    }

    /// 原始字节数据的只读引用
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// 原始字节数据的可变引用
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// 数据指针（用于 FFI 零拷贝传递）
    pub fn as_ptr(&self) -> *const u8 {
        self.data.as_ptr()
    }

    /// 数据总字节数
    pub fn data_len(&self) -> usize {
        self.data.len()
    }

    /// 获取指定行的只读切片
    pub fn row(&self, y: u32) -> HResult<&[u8]> {
        if y >= self.height {
            return Err(HalconError::IndexOutOfBounds(format!(
                "行 {} 超出高度 {}",
                y, self.height
            )));
        }
        let offset = y as usize * self.stride as usize;
        let row_len = self.width as usize * self.format.bytes_per_pixel();
        Ok(&self.data[offset..offset + row_len])
    }

    /// 获取指定行的可变切片
    pub fn row_mut(&mut self, y: u32) -> HResult<&mut [u8]> {
        if y >= self.height {
            return Err(HalconError::IndexOutOfBounds(format!(
                "行 {} 超出高度 {}",
                y, self.height
            )));
        }
        let offset = y as usize * self.stride as usize;
        let row_len = self.width as usize * self.format.bytes_per_pixel();
        Ok(&mut self.data[offset..offset + row_len])
    }

    /// 获取 ROI 区域的借用视图（零拷贝）
    pub fn roi(&self, x: u32, y: u32, w: u32, h: u32) -> HResult<HImageView<'_>> {
        if x + w > self.width || y + h > self.height {
            return Err(HalconError::RoiOutOfBounds {
                x,
                y,
                w,
                h,
                img_w: self.width,
                img_h: self.height,
            });
        }
        let bpp = self.format.bytes_per_pixel();
        let offset = y as usize * self.stride as usize + x as usize * bpp;
        Ok(HImageView {
            data: &self.data[offset..],
            width: w,
            height: h,
            stride: self.stride,
            format: self.format,
        })
    }

    /// 将 ROI 区域裁剪为独立的新图像（拷贝数据）
    pub fn crop(&self, x: u32, y: u32, w: u32, h: u32) -> HResult<HImage> {
        let view = self.roi(x, y, w, h)?;
        let bpp = self.format.bytes_per_pixel();
        let new_stride = w * bpp as u32;
        let mut data = Vec::with_capacity(new_stride as usize * h as usize);
        for row in 0..h {
            let src_offset = row as usize * self.stride as usize;
            let row_bytes = w as usize * bpp;
            data.extend_from_slice(&view.data[src_offset..src_offset + row_bytes]);
        }
        Ok(HImage {
            data,
            width: w,
            height: h,
            stride: new_stride,
            format: self.format,
        })
    }

    /// 消费 self，返回内部 Vec（零拷贝取出数据）
    pub fn into_raw(self) -> (Vec<u8>, u32, u32, u32, PixelFormat) {
        (self.data, self.width, self.height, self.stride, self.format)
    }
}

// HImage 可以安全地跨线程传递（与 opencv::Mat 不同）
unsafe impl Send for HImage {}
unsafe impl Sync for HImage {}

/// 图像的借用视图（零拷贝引用）
///
/// 可以指向 HImage 的子区域，共享底层数据。
#[derive(Debug, Clone, Copy)]
pub struct HImageView<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
    stride: u32,
    format: PixelFormat,
}

impl<'a> HImageView<'a> {
    pub fn new(
        data: &'a [u8],
        width: u32,
        height: u32,
        stride: u32,
        format: PixelFormat,
    ) -> Self {
        Self {
            data,
            width,
            height,
            stride,
            format,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn stride(&self) -> u32 {
        self.stride
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    pub fn data(&self) -> &[u8] {
        self.data
    }

    /// 获取指定行
    pub fn row(&self, y: u32) -> Option<&[u8]> {
        if y >= self.height {
            return None;
        }
        let bpp = self.format.bytes_per_pixel();
        let offset = y as usize * self.stride as usize;
        let row_len = self.width as usize * bpp;
        Some(&self.data[offset..offset + row_len])
    }

    /// 转换为拥有所有权的 HImage（拷贝数据）
    pub fn to_owned_image(&self) -> HImage {
        let bpp = self.format.bytes_per_pixel();
        let new_stride = self.width * bpp as u32;
        let mut data = Vec::with_capacity(new_stride as usize * self.height as usize);
        for y in 0..self.height {
            let offset = y as usize * self.stride as usize;
            let row_len = self.width as usize * bpp;
            data.extend_from_slice(&self.data[offset..offset + row_len]);
        }
        HImage {
            data,
            width: self.width,
            height: self.height,
            stride: new_stride,
            format: self.format,
        }
    }
}
