//! halcon-acquisition: 相机采集模拟模块
//!
//! 提供类相机接口用于图像采集，支持基于文件目录的模拟采集
//! 和测试图案生成器。

mod file_grabber;
mod test_pattern;

pub use file_grabber::FileFrameGrabber;
pub use test_pattern::{TestPattern, TestPatternGrabber};

use halcon_core::{HImage, HResult};
use std::time::Instant;

/// Camera/frame grabber trait
pub trait FrameGrabber: Send {
    /// Open the connection
    fn open(&mut self) -> HResult<()>;

    /// Grab a single image
    fn grab_image(&mut self) -> HResult<HImage>;

    /// Check if the grabber is connected/open
    fn is_open(&self) -> bool;

    /// Close the connection
    fn close(&mut self);

    /// Get a parameter value
    fn get_param(&self, name: &str) -> HResult<String>;

    /// Set a parameter value
    fn set_param(&mut self, name: &str, value: &str) -> HResult<()>;
}

/// Acquisition statistics
#[derive(Debug, Clone, Default)]
pub struct AcquisitionStats {
    pub frames_grabbed: u64,
    pub last_grab_time_ms: f64,
    pub average_grab_time_ms: f64,
}

impl AcquisitionStats {
    /// Record a grab operation timing
    pub(crate) fn record_grab(&mut self, elapsed_ms: f64) {
        self.frames_grabbed += 1;
        self.last_grab_time_ms = elapsed_ms;
        // Running average
        self.average_grab_time_ms = self.average_grab_time_ms
            + (elapsed_ms - self.average_grab_time_ms) / self.frames_grabbed as f64;
    }
}

/// Helper to measure grab time
pub(crate) fn measure_grab<F>(stats: &mut AcquisitionStats, f: F) -> HResult<HImage>
where
    F: FnOnce() -> HResult<HImage>,
{
    let start = Instant::now();
    let result = f();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    if result.is_ok() {
        stats.record_grab(elapsed_ms);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_acquisition_stats_default() {
        let stats = AcquisitionStats::default();
        assert_eq!(stats.frames_grabbed, 0);
        assert_eq!(stats.last_grab_time_ms, 0.0);
        assert_eq!(stats.average_grab_time_ms, 0.0);
    }

    #[test]
    fn test_acquisition_stats_record() {
        let mut stats = AcquisitionStats::default();
        stats.record_grab(10.0);
        assert_eq!(stats.frames_grabbed, 1);
        assert_eq!(stats.last_grab_time_ms, 10.0);
        assert_eq!(stats.average_grab_time_ms, 10.0);

        stats.record_grab(20.0);
        assert_eq!(stats.frames_grabbed, 2);
        assert_eq!(stats.last_grab_time_ms, 20.0);
        assert_eq!(stats.average_grab_time_ms, 15.0);
    }
}
