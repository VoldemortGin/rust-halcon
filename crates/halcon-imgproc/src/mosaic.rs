//! Image mosaic / stitching
//!
//! Stitches images by detecting ORB features, matching, computing homographies,
//! and blending.

use crate::convert::{himage_to_mat, mat_to_himage};
use crate::descriptor_match::{
    detect_keypoints, find_homography, match_descriptors, DescriptorType,
};
use halcon_core::{HImage, HResult, HalconError, PixelFormat};
use opencv::core::{Mat, MatTraitConst, Size};

/// Alpha-blend two images using a mask as weight.
///
/// * `image1`, `image2` — Input images (same size, same format).
/// * `mask` — Mono8 mask where 0 = use image2, 255 = use image1.
pub fn blend_images(image1: &HImage, image2: &HImage, mask: &HImage) -> HResult<HImage> {
    if image1.width() != image2.width()
        || image1.height() != image2.height()
        || image1.format() != image2.format()
    {
        return Err(HalconError::InvalidParameter(
            "blend_images: images must have same size and format".into(),
        ));
    }
    if mask.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "blend_images mask must be Mono8".into(),
        ));
    }
    if mask.width() != image1.width() || mask.height() != image1.height() {
        return Err(HalconError::InvalidParameter(
            "blend_images: mask must have same size as images".into(),
        ));
    }

    let w = image1.width();
    let h = image1.height();
    let bpp = image1.format().bytes_per_pixel();
    let stride = w * bpp as u32;
    let mask_stride = mask.stride() as usize;
    let s1 = image1.stride() as usize;
    let s2 = image2.stride() as usize;

    let mut out = vec![0u8; (stride * h) as usize];
    let d1 = image1.data();
    let d2 = image2.data();
    let dm = mask.data();

    for r in 0..h as usize {
        for c in 0..w as usize {
            let alpha = dm[r * mask_stride + c] as f64 / 255.0;
            for ch in 0..bpp {
                let v1 = d1[r * s1 + c * bpp + ch] as f64;
                let v2 = d2[r * s2 + c * bpp + ch] as f64;
                let blended = (alpha * v1 + (1.0 - alpha) * v2).round().clamp(0.0, 255.0) as u8;
                out[r * stride as usize + c * bpp + ch] = blended;
            }
        }
    }

    HImage::new(&out, w, h, stride, image1.format())
}

/// Stitch multiple images into a mosaic.
///
/// Images are stitched pairwise left-to-right using ORB features,
/// BF matching, and homography estimation.
///
/// All images should be the same format.
pub fn stitch_images(images: &[HImage]) -> HResult<HImage> {
    if images.is_empty() {
        return Err(HalconError::InvalidParameter(
            "stitch_images: no images provided".into(),
        ));
    }
    if images.len() == 1 {
        return Ok(images[0].clone());
    }

    let mut result = images[0].clone();

    for i in 1..images.len() {
        result = stitch_pair(&result, &images[i])?;
    }

    Ok(result)
}

/// Stitch two images together.
fn stitch_pair(left: &HImage, right: &HImage) -> HResult<HImage> {
    // Match descriptors
    let matches = match_descriptors(left, right, DescriptorType::ORB, 500, 0.75)?;
    if matches.len() < 4 {
        return Err(HalconError::Other(
            "stitch_pair: insufficient matches to compute homography".into(),
        ));
    }

    let kp1 = detect_keypoints(left, DescriptorType::ORB, 500)?;
    let kp2 = detect_keypoints(right, DescriptorType::ORB, 500)?;

    // Find homography: maps right image into left image's coordinate system
    let h = find_homography(&matches, &kp2, &kp1)?;

    // Warp the right image into left image space using OpenCV
    let right_mat = himage_to_mat(right)?;

    // Build 3x3 homography Mat
    let hm = h.as_matrix();
    let h_data: [[f64; 3]; 3] = [
        [hm[(0, 0)], hm[(0, 1)], hm[(0, 2)]],
        [hm[(1, 0)], hm[(1, 1)], hm[(1, 2)]],
        [hm[(2, 0)], hm[(2, 1)], hm[(2, 2)]],
    ];
    let h_mat = Mat::from_slice_2d(&h_data).map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Output size: union of both images (simplified: extend to accommodate warp)
    let out_w = (left.width() + right.width()) as i32;
    let out_h = left.height().max(right.height()) as i32;

    let mut warped = Mat::default();
    opencv::imgproc::warp_perspective(
        &right_mat,
        &mut warped,
        &h_mat,
        Size::new(out_w, out_h),
        opencv::imgproc::INTER_LINEAR,
        opencv::core::BORDER_CONSTANT,
        opencv::core::Scalar::all(0.0),
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Convert warped mat to HImage, overlay left image data
    let mut result = mat_to_himage(&warped)?;
    let bpp = left.format().bytes_per_pixel();
    let left_h = left.height() as usize;
    let left_w = left.width() as usize;
    let left_stride = left.stride() as usize;
    let result_stride = result.stride() as usize;

    // Overlay left image: where left is non-zero, copy left pixels
    let result_data = result.data_mut();
    let left_data = left.data();

    for r in 0..left_h {
        for c in 0..left_w {
            let left_offset = r * left_stride + c * bpp;
            let result_offset = r * result_stride + c * bpp;

            // Check if left pixel is non-zero
            let nonzero = (0..bpp).any(|ch| left_data[left_offset + ch] != 0);
            if nonzero {
                for ch in 0..bpp {
                    result_data[result_offset + ch] = left_data[left_offset + ch];
                }
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blend_half_half() {
        let w = 64u32;
        let h = 64u32;
        let white = vec![255u8; (w * h) as usize];
        let black = vec![0u8; (w * h) as usize];
        let img1 = HImage::new(&white, w, h, w, PixelFormat::Mono8).unwrap();
        let img2 = HImage::new(&black, w, h, w, PixelFormat::Mono8).unwrap();

        // Half-half mask: left half = 255 (use img1), right half = 0 (use img2)
        let mut mask_data = vec![0u8; (w * h) as usize];
        for r in 0..h {
            for c in 0..w / 2 {
                mask_data[(r * w + c) as usize] = 255;
            }
        }
        let mask = HImage::new(&mask_data, w, h, w, PixelFormat::Mono8).unwrap();

        let result = blend_images(&img1, &img2, &mask).unwrap();
        assert_eq!(result.width(), w);
        assert_eq!(result.height(), h);

        // Left half should be white, right half should be black
        for r in 0..h {
            let row = result.row(r).unwrap();
            for c in 0..w / 2 {
                assert_eq!(row[c as usize], 255, "left half should be white");
            }
            for c in w / 2..w {
                assert_eq!(row[c as usize], 0, "right half should be black");
            }
        }
    }

    #[test]
    fn test_blend_50_percent() {
        let w = 32u32;
        let h = 32u32;
        let white = vec![200u8; (w * h) as usize];
        let black = vec![100u8; (w * h) as usize];
        let img1 = HImage::new(&white, w, h, w, PixelFormat::Mono8).unwrap();
        let img2 = HImage::new(&black, w, h, w, PixelFormat::Mono8).unwrap();

        // 50% mask
        let mask_data = vec![128u8; (w * h) as usize];
        let mask = HImage::new(&mask_data, w, h, w, PixelFormat::Mono8).unwrap();

        let result = blend_images(&img1, &img2, &mask).unwrap();
        let val = result.data()[0];
        // 128/255 * 200 + 127/255 * 100 ≈ 150
        assert!((val as i32 - 150).unsigned_abs() < 5, "blended value should be ~150, got {}", val);
    }
}
