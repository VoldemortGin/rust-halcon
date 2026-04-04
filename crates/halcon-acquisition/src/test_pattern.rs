//! Test pattern generator — generates synthetic test images

use halcon_core::{HImage, HResult, HalconError, PixelFormat};

use crate::{AcquisitionStats, FrameGrabber};

/// Available test patterns
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestPattern {
    /// Horizontal gradient 0-255
    GrayRamp,
    /// Checkerboard pattern (8x8 grid)
    Checkerboard,
    /// Vertical bars of different widths (1, 2, 4, 8, 16, 32)
    Bars,
    /// White circle in the center
    Circle,
    /// Deterministic pseudo-random pattern based on frame_count
    Noise,
}

/// Test pattern generator — generates synthetic Mono8 test images
pub struct TestPatternGrabber {
    width: u32,
    height: u32,
    frame_count: u64,
    is_open: bool,
    pattern: TestPattern,
    stats: AcquisitionStats,
}

impl TestPatternGrabber {
    /// Create a new test pattern grabber
    pub fn new(width: u32, height: u32, pattern: TestPattern) -> Self {
        Self {
            width,
            height,
            frame_count: 0,
            is_open: false,
            pattern,
            stats: AcquisitionStats::default(),
        }
    }

    /// Get acquisition statistics
    pub fn stats(&self) -> &AcquisitionStats {
        &self.stats
    }

    /// Generate the current test pattern image
    fn generate_image(&self) -> HResult<HImage> {
        let w = self.width;
        let h = self.height;
        let mut img = HImage::zeros(w, h, PixelFormat::Mono8)?;

        match self.pattern {
            TestPattern::GrayRamp => {
                for y in 0..h {
                    let row = img.row_mut(y)?;
                    for x in 0..w as usize {
                        row[x] = (x * 255 / (w as usize).max(1)) as u8;
                    }
                }
            }
            TestPattern::Checkerboard => {
                let cell_w = w / 8;
                let cell_h = h / 8;
                if cell_w == 0 || cell_h == 0 {
                    return Ok(img); // too small for checkerboard, return black
                }
                for y in 0..h {
                    let row = img.row_mut(y)?;
                    let row_cell = y / cell_h;
                    for x in 0..w as usize {
                        let col_cell = x as u32 / cell_w;
                        row[x] = if (row_cell + col_cell) % 2 == 0 {
                            255
                        } else {
                            0
                        };
                    }
                }
            }
            TestPattern::Bars => {
                // Vertical bars of widths: 1, 2, 4, 8, 16, 32 repeating
                let bar_widths = [1u32, 2, 4, 8, 16, 32];
                // Build a lookup of which bar group each column belongs to
                for y in 0..h {
                    let row = img.row_mut(y)?;
                    let mut x = 0usize;
                    let mut bar_idx = 0usize;
                    let mut is_white = true;
                    while x < w as usize {
                        let bw = bar_widths[bar_idx % bar_widths.len()] as usize;
                        let end = (x + bw).min(w as usize);
                        let val = if is_white { 255u8 } else { 0u8 };
                        for px in x..end {
                            row[px] = val;
                        }
                        x = end;
                        is_white = !is_white;
                        if !is_white {
                            // After a white+black pair, advance to next bar width
                        } else {
                            bar_idx += 1;
                        }
                    }
                }
            }
            TestPattern::Circle => {
                let cx = w as f64 / 2.0;
                let cy = h as f64 / 2.0;
                let r = (w.min(h) as f64) / 4.0;
                let r2 = r * r;
                for y in 0..h {
                    let row = img.row_mut(y)?;
                    let dy = y as f64 - cy;
                    for x in 0..w as usize {
                        let dx = x as f64 - cx;
                        row[x] = if dx * dx + dy * dy <= r2 { 255 } else { 0 };
                    }
                }
            }
            TestPattern::Noise => {
                let fc = self.frame_count;
                for y in 0..h {
                    let row = img.row_mut(y)?;
                    for x in 0..w as usize {
                        let val = (y as u64)
                            .wrapping_mul(65537)
                            .wrapping_add((x as u64).wrapping_mul(257))
                            .wrapping_add(fc);
                        // Simple hash to spread bits
                        let val = val ^ (val >> 13);
                        let val = val.wrapping_mul(0x5bd1e995);
                        let val = val ^ (val >> 15);
                        row[x] = (val & 0xFF) as u8;
                    }
                }
            }
        }

        Ok(img)
    }
}

impl FrameGrabber for TestPatternGrabber {
    fn open(&mut self) -> HResult<()> {
        if self.width == 0 || self.height == 0 {
            return Err(HalconError::InvalidDimension {
                width: self.width,
                height: self.height,
            });
        }
        self.is_open = true;
        self.frame_count = 0;
        self.stats = AcquisitionStats::default();
        Ok(())
    }

    fn grab_image(&mut self) -> HResult<HImage> {
        if !self.is_open {
            return Err(HalconError::Other("采集器未打开".into()));
        }
        let start = std::time::Instant::now();
        let result = self.generate_image();
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        if result.is_ok() {
            self.stats.record_grab(elapsed_ms);
            self.frame_count += 1;
        }
        result
    }

    fn is_open(&self) -> bool {
        self.is_open
    }

    fn close(&mut self) {
        self.is_open = false;
    }

    fn get_param(&self, name: &str) -> HResult<String> {
        match name {
            "width" => Ok(self.width.to_string()),
            "height" => Ok(self.height.to_string()),
            "frame_count" => Ok(self.frame_count.to_string()),
            "pattern" => Ok(format!("{:?}", self.pattern)),
            _ => Err(HalconError::InvalidParameter(format!(
                "未知参数: {}",
                name
            ))),
        }
    }

    fn set_param(&mut self, name: &str, value: &str) -> HResult<()> {
        match name {
            "width" => {
                self.width = value.parse().map_err(|_| {
                    HalconError::InvalidParameter(format!("无效的宽度: {}", value))
                })?;
                Ok(())
            }
            "height" => {
                self.height = value.parse().map_err(|_| {
                    HalconError::InvalidParameter(format!("无效的高度: {}", value))
                })?;
                Ok(())
            }
            "pattern" => {
                self.pattern = match value {
                    "GrayRamp" => TestPattern::GrayRamp,
                    "Checkerboard" => TestPattern::Checkerboard,
                    "Bars" => TestPattern::Bars,
                    "Circle" => TestPattern::Circle,
                    "Noise" => TestPattern::Noise,
                    _ => {
                        return Err(HalconError::InvalidParameter(format!(
                            "未知图案: {}",
                            value
                        )));
                    }
                };
                Ok(())
            }
            _ => Err(HalconError::InvalidParameter(format!(
                "未知参数: {}",
                name
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lifecycle() {
        let mut grabber = TestPatternGrabber::new(64, 64, TestPattern::GrayRamp);
        assert!(!grabber.is_open());

        grabber.open().unwrap();
        assert!(grabber.is_open());

        grabber.close();
        assert!(!grabber.is_open());
    }

    #[test]
    fn test_grab_not_open() {
        let mut grabber = TestPatternGrabber::new(64, 64, TestPattern::GrayRamp);
        assert!(grabber.grab_image().is_err());
    }

    #[test]
    fn test_gray_ramp() {
        let mut grabber = TestPatternGrabber::new(256, 64, TestPattern::GrayRamp);
        grabber.open().unwrap();
        let img = grabber.grab_image().unwrap();

        assert_eq!(img.width(), 256);
        assert_eq!(img.height(), 64);
        assert_eq!(img.format(), PixelFormat::Mono8);

        // First column should be 0, last column should be ~255
        let row = img.row(0).unwrap();
        assert_eq!(row[0], 0);
        // 255 * 255 / 256 = 254 (integer division)
        assert!(row[255] >= 254);
    }

    #[test]
    fn test_checkerboard() {
        let mut grabber = TestPatternGrabber::new(64, 64, TestPattern::Checkerboard);
        grabber.open().unwrap();
        let img = grabber.grab_image().unwrap();

        assert_eq!(img.width(), 64);
        assert_eq!(img.height(), 64);
        assert_eq!(img.format(), PixelFormat::Mono8);

        // Top-left cell should be white (255)
        let row = img.row(0).unwrap();
        assert_eq!(row[0], 255);

        // Next cell should be black (0)
        assert_eq!(row[8], 0);
    }

    #[test]
    fn test_bars() {
        let mut grabber = TestPatternGrabber::new(128, 32, TestPattern::Bars);
        grabber.open().unwrap();
        let img = grabber.grab_image().unwrap();

        assert_eq!(img.width(), 128);
        assert_eq!(img.height(), 32);
        assert_eq!(img.format(), PixelFormat::Mono8);

        // First pixel should be white (first bar width=1)
        let row = img.row(0).unwrap();
        assert_eq!(row[0], 255);
    }

    #[test]
    fn test_circle() {
        let mut grabber = TestPatternGrabber::new(100, 100, TestPattern::Circle);
        grabber.open().unwrap();
        let img = grabber.grab_image().unwrap();

        assert_eq!(img.width(), 100);
        assert_eq!(img.height(), 100);
        assert_eq!(img.format(), PixelFormat::Mono8);

        // Center should be white
        let row = img.row(50).unwrap();
        assert_eq!(row[50], 255);

        // Corner should be black
        let row = img.row(0).unwrap();
        assert_eq!(row[0], 0);
    }

    #[test]
    fn test_noise_deterministic() {
        let mut grabber = TestPatternGrabber::new(32, 32, TestPattern::Noise);
        grabber.open().unwrap();

        let img1 = grabber.grab_image().unwrap();
        // Reset
        grabber.close();
        grabber.open().unwrap();
        let img2 = grabber.grab_image().unwrap();

        // Same frame_count should produce same image
        assert_eq!(img1.data(), img2.data());
    }

    #[test]
    fn test_noise_changes_per_frame() {
        let mut grabber = TestPatternGrabber::new(32, 32, TestPattern::Noise);
        grabber.open().unwrap();

        let img1 = grabber.grab_image().unwrap();
        let img2 = grabber.grab_image().unwrap();

        // Different frames should produce different images
        assert_ne!(img1.data(), img2.data());
    }

    #[test]
    fn test_frame_count_increments() {
        let mut grabber = TestPatternGrabber::new(16, 16, TestPattern::GrayRamp);
        grabber.open().unwrap();

        assert_eq!(grabber.get_param("frame_count").unwrap(), "0");
        grabber.grab_image().unwrap();
        assert_eq!(grabber.get_param("frame_count").unwrap(), "1");
        grabber.grab_image().unwrap();
        assert_eq!(grabber.get_param("frame_count").unwrap(), "2");
    }

    #[test]
    fn test_params() {
        let mut grabber = TestPatternGrabber::new(64, 48, TestPattern::Circle);
        assert_eq!(grabber.get_param("width").unwrap(), "64");
        assert_eq!(grabber.get_param("height").unwrap(), "48");
        assert_eq!(grabber.get_param("pattern").unwrap(), "Circle");

        grabber.set_param("width", "128").unwrap();
        assert_eq!(grabber.get_param("width").unwrap(), "128");

        grabber.set_param("pattern", "Noise").unwrap();
        assert_eq!(grabber.get_param("pattern").unwrap(), "Noise");

        assert!(grabber.get_param("nonexistent").is_err());
        assert!(grabber.set_param("nonexistent", "val").is_err());
    }

    #[test]
    fn test_all_patterns_generate_valid_images() {
        let patterns = [
            TestPattern::GrayRamp,
            TestPattern::Checkerboard,
            TestPattern::Bars,
            TestPattern::Circle,
            TestPattern::Noise,
        ];

        for pattern in patterns {
            let mut grabber = TestPatternGrabber::new(64, 64, pattern);
            grabber.open().unwrap();
            let img = grabber.grab_image().unwrap();
            assert_eq!(img.width(), 64);
            assert_eq!(img.height(), 64);
            assert_eq!(img.format(), PixelFormat::Mono8);
        }
    }
}
