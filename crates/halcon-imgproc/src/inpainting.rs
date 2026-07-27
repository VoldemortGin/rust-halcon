//! Image inpainting using OpenCV

use crate::convert::{himage_to_mat, mat_to_himage};
use halcon_core::{HImage, HResult, HalconError, PixelFormat};

/// Inpainting method
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InpaintMethod {
    /// Navier-Stokes based method
    NavierStokes,
    /// Alexandru Telea's method (fast marching)
    Telea,
}

impl InpaintMethod {
    fn to_opencv_flag(self) -> i32 {
        match self {
            Self::NavierStokes => opencv::photo::INPAINT_NS,
            Self::Telea => opencv::photo::INPAINT_TELEA,
        }
    }
}

/// Inpaint an image using the specified method.
///
/// * `image` — Input image (Mono8, Rgb24 or Bgr24).
/// * `mask` — Inpainting mask (Mono8), non-zero pixels indicate the area to inpaint.
/// * `radius` — Radius of a circular neighborhood of each point inpainted.
/// * `method` — Inpainting algorithm to use.
pub fn inpaint(
    image: &HImage,
    mask: &HImage,
    radius: f64,
    method: InpaintMethod,
) -> HResult<HImage> {
    if mask.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "inpaint mask must be Mono8".into(),
        ));
    }
    if image.width() != mask.width() || image.height() != mask.height() {
        return Err(HalconError::InvalidParameter(format!(
            "image size ({}x{}) != mask size ({}x{})",
            image.width(),
            image.height(),
            mask.width(),
            mask.height()
        )));
    }

    let src = himage_to_mat(image)?;
    let mask_mat = himage_to_mat(mask)?;
    let mut dst = opencv::core::Mat::default();

    opencv::photo::inpaint(
        &src,
        &mask_mat,
        &mut dst,
        radius,
        method.to_opencv_flag(),
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inpaint_output_dimensions() {
        // Create a 64x64 image filled with value 128
        let img_data = vec![128u8; 64 * 64];

        // Create a damaged version with a 10x10 black hole in the center
        let mut damaged_data = img_data.clone();
        for r in 27..37 {
            for c in 27..37 {
                damaged_data[r * 64 + c] = 0;
            }
        }
        let damaged_img = HImage::new(&damaged_data, 64, 64, 64, PixelFormat::Mono8).unwrap();

        // Create a mask marking the damaged region
        let mut mask_data = vec![0u8; 64 * 64];
        for r in 27..37 {
            for c in 27..37 {
                mask_data[r * 64 + c] = 255;
            }
        }
        let mask = HImage::new(&mask_data, 64, 64, 64, PixelFormat::Mono8).unwrap();

        let result = inpaint(&damaged_img, &mask, 3.0, InpaintMethod::Telea).unwrap();
        assert_eq!(result.width(), 64);
        assert_eq!(result.height(), 64);

        // Verify that inpainted center pixels have been restored to reasonable values
        let result_data = result.data();
        let center_pixel = result_data[32 * 64 + 32];
        assert!(
            center_pixel > 50,
            "Inpainted center pixel should be close to 128, got {}",
            center_pixel
        );
    }

    #[test]
    fn test_inpaint_navier_stokes() {
        // Create a 64x64 image filled with value 128
        let img_data = vec![128u8; 64 * 64];

        // Create a damaged version with a 10x10 black hole in the center
        let mut damaged_data = img_data.clone();
        for r in 27..37 {
            for c in 27..37 {
                damaged_data[r * 64 + c] = 0;
            }
        }
        let damaged_img = HImage::new(&damaged_data, 64, 64, 64, PixelFormat::Mono8).unwrap();

        // Create a mask marking the damaged region
        let mut mask_data = vec![0u8; 64 * 64];
        for r in 27..37 {
            for c in 27..37 {
                mask_data[r * 64 + c] = 255;
            }
        }
        let mask = HImage::new(&mask_data, 64, 64, 64, PixelFormat::Mono8).unwrap();

        let result = inpaint(&damaged_img, &mask, 5.0, InpaintMethod::NavierStokes).unwrap();
        assert_eq!(result.width(), 64);
        assert_eq!(result.height(), 64);

        // Verify that center pixels are no longer 0 (should be close to 128)
        let result_data = result.data();
        let center_pixel = result_data[32 * 64 + 32];
        assert!(
            center_pixel > 50,
            "Inpainted center pixel should be close to 128, got {}",
            center_pixel
        );
    }

    #[test]
    fn test_inpaint_size_mismatch() {
        let img = HImage::zeros(64, 64, PixelFormat::Mono8).unwrap();
        let mask = HImage::zeros(32, 32, PixelFormat::Mono8).unwrap();
        assert!(inpaint(&img, &mask, 3.0, InpaintMethod::Telea).is_err());
    }
}
