//! File-based frame grabber — reads images from a directory in sequence

use std::path::PathBuf;

use halcon_core::{HImage, HResult, HalconError};

use crate::{AcquisitionStats, FrameGrabber, measure_grab};

/// Supported image file extensions
const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "bmp", "tiff", "tif"];

/// File-based frame grabber — reads images from a directory in sequence
pub struct FileFrameGrabber {
    directory: PathBuf,
    files: Vec<PathBuf>,
    current_index: usize,
    is_open: bool,
    loop_mode: bool,
    fps: f64,
    stats: AcquisitionStats,
}

impl FileFrameGrabber {
    /// Create a new FileFrameGrabber for the given directory.
    ///
    /// The directory is not scanned until `open()` is called.
    pub fn new(directory: &str) -> HResult<Self> {
        let path = PathBuf::from(directory);
        if !path.exists() {
            return Err(HalconError::InvalidParameter(format!(
                "目录不存在: {}",
                directory
            )));
        }
        if !path.is_dir() {
            return Err(HalconError::InvalidParameter(format!(
                "路径不是目录: {}",
                directory
            )));
        }
        Ok(Self {
            directory: path,
            files: Vec::new(),
            current_index: 0,
            is_open: false,
            loop_mode: true,
            fps: 30.0,
            stats: AcquisitionStats::default(),
        })
    }

    /// Get acquisition statistics
    pub fn stats(&self) -> &AcquisitionStats {
        &self.stats
    }

    /// Scan the directory for image files, sorted alphabetically
    fn scan_directory(&mut self) -> HResult<()> {
        let entries = std::fs::read_dir(&self.directory)?;
        let mut files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| {
                            IMAGE_EXTENSIONS.contains(&ext.to_lowercase().as_str())
                        })
            })
            .collect();
        files.sort();
        self.files = files;
        Ok(())
    }
}

impl FrameGrabber for FileFrameGrabber {
    fn open(&mut self) -> HResult<()> {
        if self.is_open {
            return Ok(());
        }
        self.scan_directory()?;
        if self.files.is_empty() {
            return Err(HalconError::InvalidParameter(format!(
                "目录中没有图像文件: {}",
                self.directory.display()
            )));
        }
        self.current_index = 0;
        self.is_open = true;
        self.stats = AcquisitionStats::default();
        Ok(())
    }

    fn grab_image(&mut self) -> HResult<HImage> {
        if !self.is_open {
            return Err(HalconError::Other("采集器未打开".into()));
        }
        if self.current_index >= self.files.len() {
            if self.loop_mode {
                self.current_index = 0;
            } else {
                return Err(HalconError::Other("已到达最后一张图像".into()));
            }
        }
        let path = self.files[self.current_index].clone();
        self.current_index += 1;

        measure_grab(&mut self.stats, || halcon_io::read_image(&path))
    }

    fn is_open(&self) -> bool {
        self.is_open
    }

    fn close(&mut self) {
        self.is_open = false;
    }

    fn get_param(&self, name: &str) -> HResult<String> {
        match name {
            "loop" => Ok(self.loop_mode.to_string()),
            "fps" => Ok(self.fps.to_string()),
            "frame_count" => Ok(self.stats.frames_grabbed.to_string()),
            "current_index" => Ok(self.current_index.to_string()),
            "num_files" => Ok(self.files.len().to_string()),
            "directory" => Ok(self.directory.to_string_lossy().to_string()),
            _ => Err(HalconError::InvalidParameter(format!(
                "未知参数: {}",
                name
            ))),
        }
    }

    fn set_param(&mut self, name: &str, value: &str) -> HResult<()> {
        match name {
            "loop" => {
                self.loop_mode = value.parse().map_err(|_| {
                    HalconError::InvalidParameter(format!("无效的布尔值: {}", value))
                })?;
                Ok(())
            }
            "fps" => {
                self.fps = value.parse().map_err(|_| {
                    HalconError::InvalidParameter(format!("无效的浮点数: {}", value))
                })?;
                Ok(())
            }
            _ => Err(HalconError::InvalidParameter(format!(
                "未知参数或只读参数: {}",
                name
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a minimal valid PNG file in the given directory
    fn create_test_png(dir: &std::path::Path, name: &str) {
        let path = dir.join(name);
        // Use the `image` crate to create a small test image
        let img = image::GrayImage::from_fn(8, 8, |x, _y| image::Luma([(x * 32) as u8]));
        img.save(&path).expect("Failed to save test image");
    }

    #[test]
    fn test_new_invalid_directory() {
        let result = FileFrameGrabber::new("/nonexistent/path/12345");
        assert!(result.is_err());
    }

    #[test]
    fn test_open_empty_directory() {
        let dir = tempfile::tempdir().unwrap();
        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        let result = grabber.open();
        assert!(result.is_err());
    }

    #[test]
    fn test_lifecycle_open_close() {
        let dir = tempfile::tempdir().unwrap();
        create_test_png(dir.path(), "img_001.png");

        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        assert!(!grabber.is_open());

        grabber.open().unwrap();
        assert!(grabber.is_open());

        grabber.close();
        assert!(!grabber.is_open());
    }

    #[test]
    fn test_grab_not_open() {
        let dir = tempfile::tempdir().unwrap();
        create_test_png(dir.path(), "img_001.png");
        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        let result = grabber.grab_image();
        assert!(result.is_err());
    }

    #[test]
    fn test_sequential_grab() {
        let dir = tempfile::tempdir().unwrap();
        create_test_png(dir.path(), "img_001.png");
        create_test_png(dir.path(), "img_002.png");
        create_test_png(dir.path(), "img_003.png");

        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        grabber.open().unwrap();

        // Grab all three images
        for _ in 0..3 {
            let img = grabber.grab_image().unwrap();
            assert_eq!(img.width(), 8);
            assert_eq!(img.height(), 8);
        }

        assert_eq!(grabber.get_param("frame_count").unwrap(), "3");
    }

    #[test]
    fn test_loop_mode() {
        let dir = tempfile::tempdir().unwrap();
        create_test_png(dir.path(), "img_001.png");
        create_test_png(dir.path(), "img_002.png");

        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        grabber.open().unwrap();

        // Grab 2 images (all files), then loop
        grabber.grab_image().unwrap();
        grabber.grab_image().unwrap();
        // Should loop back
        let img = grabber.grab_image().unwrap();
        assert_eq!(img.width(), 8);
        assert_eq!(grabber.get_param("frame_count").unwrap(), "3");
    }

    #[test]
    fn test_no_loop_mode() {
        let dir = tempfile::tempdir().unwrap();
        create_test_png(dir.path(), "img_001.png");

        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        grabber.set_param("loop", "false").unwrap();
        grabber.open().unwrap();

        grabber.grab_image().unwrap();
        let result = grabber.grab_image();
        assert!(result.is_err());
    }

    #[test]
    fn test_params() {
        let dir = tempfile::tempdir().unwrap();
        create_test_png(dir.path(), "img_001.png");

        let mut grabber = FileFrameGrabber::new(dir.path().to_str().unwrap()).unwrap();
        grabber.open().unwrap();

        assert_eq!(grabber.get_param("loop").unwrap(), "true");
        assert_eq!(grabber.get_param("fps").unwrap(), "30");

        grabber.set_param("fps", "60.0").unwrap();
        assert_eq!(grabber.get_param("fps").unwrap(), "60");

        grabber.set_param("loop", "false").unwrap();
        assert_eq!(grabber.get_param("loop").unwrap(), "false");

        assert_eq!(grabber.get_param("num_files").unwrap(), "1");

        assert!(grabber.get_param("nonexistent").is_err());
        assert!(grabber.set_param("nonexistent", "value").is_err());
    }
}
