//! Morphological skeleton (thinning)
//!
//! Implements Zhang-Suen thinning in pure Rust.

use halcon_core::{HImage, HRegion, HResult, HalconError, PixelFormat};

/// Compute the morphological skeleton (thinning) of a binary Mono8 image.
///
/// The input should be a binary image where foreground pixels are non-zero.
/// Returns a Mono8 image where skeleton pixels are 255 and background is 0.
pub fn skeleton(image: &HImage) -> HResult<HImage> {
    if image.format() != PixelFormat::Mono8 {
        return Err(HalconError::UnsupportedFormat(
            "skeleton requires Mono8 image".into(),
        ));
    }

    let w = image.width() as usize;
    let h = image.height() as usize;
    let stride = image.stride() as usize;

    // Copy to a working buffer (1 = foreground, 0 = background)
    let mut img = vec![0u8; w * h];
    for r in 0..h {
        for c in 0..w {
            img[r * w + c] = if image.data()[r * stride + c] != 0 { 1 } else { 0 };
        }
    }

    // Zhang-Suen thinning
    loop {
        let mut changed = false;

        // Sub-iteration 1
        let markers = zhang_suen_pass(&img, w, h, true);
        for &(r, c) in &markers {
            img[r * w + c] = 0;
            changed = true;
        }

        // Sub-iteration 2
        let markers = zhang_suen_pass(&img, w, h, false);
        for &(r, c) in &markers {
            img[r * w + c] = 0;
            changed = true;
        }

        if !changed {
            break;
        }
    }

    // Convert back to HImage (255 for skeleton pixels)
    let out_stride = w as u32;
    let mut out_data = vec![0u8; w * h];
    for i in 0..w * h {
        out_data[i] = if img[i] != 0 { 255 } else { 0 };
    }

    HImage::new(&out_data, w as u32, h as u32, out_stride, PixelFormat::Mono8)
}

/// One pass of Zhang-Suen thinning.
///
/// `first` = true for sub-iteration 1, false for sub-iteration 2.
/// Returns list of pixels to delete.
fn zhang_suen_pass(img: &[u8], w: usize, h: usize, first: bool) -> Vec<(usize, usize)> {
    let mut to_delete = Vec::new();

    for r in 1..h - 1 {
        for c in 1..w - 1 {
            if img[r * w + c] == 0 {
                continue;
            }

            // 8-neighbors in order: P2, P3, P4, P5, P6, P7, P8, P9
            let p2 = img[(r - 1) * w + c] as i32;
            let p3 = img[(r - 1) * w + (c + 1)] as i32;
            let p4 = img[r * w + (c + 1)] as i32;
            let p5 = img[(r + 1) * w + (c + 1)] as i32;
            let p6 = img[(r + 1) * w + c] as i32;
            let p7 = img[(r + 1) * w + (c - 1)] as i32;
            let p8 = img[r * w + (c - 1)] as i32;
            let p9 = img[(r - 1) * w + (c - 1)] as i32;

            let neighbors = [p2, p3, p4, p5, p6, p7, p8, p9];

            // B(P1) = number of non-zero neighbors
            let b: i32 = neighbors.iter().sum();
            if b < 2 || b > 6 {
                continue;
            }

            // A(P1) = number of 0→1 transitions in the ordered sequence
            let a = transitions(&neighbors);
            if a != 1 {
                continue;
            }

            if first {
                // Condition 3: P2 * P4 * P6 == 0
                // Condition 4: P4 * P6 * P8 == 0
                if p2 * p4 * p6 != 0 {
                    continue;
                }
                if p4 * p6 * p8 != 0 {
                    continue;
                }
            } else {
                // Condition 3': P2 * P4 * P8 == 0
                // Condition 4': P2 * P6 * P8 == 0
                if p2 * p4 * p8 != 0 {
                    continue;
                }
                if p2 * p6 * p8 != 0 {
                    continue;
                }
            }

            to_delete.push((r, c));
        }
    }

    to_delete
}

/// Count 0→1 transitions in the circular sequence of 8-neighbors.
fn transitions(neighbors: &[i32; 8]) -> i32 {
    let mut count = 0;
    for i in 0..8 {
        if neighbors[i] == 0 && neighbors[(i + 1) % 8] == 1 {
            count += 1;
        }
    }
    count
}

/// Compute the skeleton of an HRegion.
///
/// Converts the region to a binary image, computes the skeleton,
/// then converts back to HRegion.
///
/// * `region` — Input region.
/// * `width` / `height` — Image dimensions for the binary representation.
pub fn skeleton_region(region: &HRegion, width: u32, height: u32) -> HResult<HRegion> {
    // Convert region to binary image
    let binary = region.to_image(width, height);
    let binary_image = HImage::new(&binary, width, height, width, PixelFormat::Mono8)?;

    // Compute skeleton
    let skel = skeleton(&binary_image)?;

    // Convert back to region
    Ok(HRegion::from_binary_image(
        skel.data(),
        skel.width(),
        skel.height(),
        skel.stride(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_skeleton_rectangle() {
        // Create a 40x40 image with a filled rectangle in the center
        let mut data = vec![0u8; 40 * 40];
        for r in 10..30 {
            for c in 5..35 {
                data[r * 40 + c] = 255;
            }
        }
        let img = HImage::new(&data, 40, 40, 40, PixelFormat::Mono8).unwrap();
        let skel = skeleton(&img).unwrap();

        assert_eq!(skel.width(), 40);
        assert_eq!(skel.height(), 40);

        // The skeleton should have fewer foreground pixels than the rectangle
        let orig_fg: usize = data.iter().filter(|&&v| v != 0).count();
        let skel_fg: usize = skel.data().iter().filter(|&&v| v != 0).count();
        assert!(
            skel_fg < orig_fg,
            "skeleton should have fewer pixels: {} vs {}",
            skel_fg,
            orig_fg
        );
        assert!(skel_fg > 0, "skeleton should not be empty");
    }

    #[test]
    fn test_skeleton_single_pixel_line() {
        // A horizontal line should remain mostly unchanged
        let mut data = vec![0u8; 20 * 20];
        for c in 2..18 {
            data[10 * 20 + c] = 255;
        }
        let img = HImage::new(&data, 20, 20, 20, PixelFormat::Mono8).unwrap();
        let skel = skeleton(&img).unwrap();
        // Should still have foreground pixels
        let fg: usize = skel.data().iter().filter(|&&v| v != 0).count();
        assert!(fg > 0, "skeleton of line should not be empty");
    }

    #[test]
    fn test_skeleton_region_roundtrip() {
        let region = HRegion::rectangle(5, 5, 15, 25);
        let skel_region = skeleton_region(&region, 30, 20).unwrap();
        assert!(skel_region.area() > 0);
        assert!(skel_region.area() < region.area());
    }
}
