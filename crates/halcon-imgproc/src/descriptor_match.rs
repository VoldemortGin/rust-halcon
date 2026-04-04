//! Descriptor-based feature matching (ORB / BRISK)

use crate::convert::himage_to_mat;
use halcon_core::{HImage, HResult, HalconError, HomMat2D};
use nalgebra::Matrix3;
use opencv::core::{DMatch, KeyPoint as CvKeyPoint, KeyPointTraitConst, Mat, MatTraitConst, Vector};
use opencv::features2d::{BFMatcher, DescriptorMatcherTraitConst, Feature2DTrait};
use serde::{Deserialize, Serialize};

/// Descriptor type for feature detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DescriptorType {
    ORB,
    BRISK,
}

/// A detected keypoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyPoint {
    /// X coordinate (column).
    pub x: f32,
    /// Y coordinate (row).
    pub y: f32,
    /// Keypoint diameter.
    pub size: f32,
    /// Keypoint orientation in degrees.
    pub angle: f32,
    /// Detector response strength.
    pub response: f32,
}

/// A descriptor match between two images.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DescriptorMatch {
    /// Index in the query (first) image keypoints.
    pub query_idx: usize,
    /// Index in the train (second) image keypoints.
    pub train_idx: usize,
    /// Match distance.
    pub distance: f32,
}

fn to_gray_mat(image: &HImage) -> HResult<Mat> {
    let mat = himage_to_mat(image)?;
    let channels = mat.channels();
    if channels == 1 {
        return Ok(mat);
    }
    let mut gray = Mat::default();
    let code = match channels {
        3 => opencv::imgproc::COLOR_BGR2GRAY,
        4 => opencv::imgproc::COLOR_BGRA2GRAY,
        _ => {
            return Err(HalconError::UnsupportedFormat(format!(
                "Cannot convert {} channel image to grayscale for feature detection",
                channels
            )));
        }
    };
    opencv::imgproc::cvt_color(
        &mat,
        &mut gray,
        code,
        0,
        opencv::core::AlgorithmHint::ALGO_HINT_DEFAULT,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    Ok(gray)
}

fn convert_keypoints(kps: &Vector<CvKeyPoint>) -> HResult<Vec<KeyPoint>> {
    let mut result = Vec::with_capacity(kps.len());
    for i in 0..kps.len() {
        let kp = kps.get(i).map_err(|e| HalconError::OpenCv(e.to_string()))?;
        result.push(KeyPoint {
            x: kp.pt().x,
            y: kp.pt().y,
            size: kp.size(),
            angle: kp.angle(),
            response: kp.response(),
        });
    }
    Ok(result)
}

/// Detect and compute descriptors using ORB.
fn detect_and_compute_orb(
    gray: &Mat,
    max_features: u32,
) -> HResult<(Vector<CvKeyPoint>, Mat)> {
    let mut detector = opencv::features2d::ORB::create(
        max_features as i32,
        1.2,
        8,
        31,
        0,
        2,
        opencv::features2d::ORB_ScoreType::HARRIS_SCORE,
        31,
        20,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut kps = Vector::<CvKeyPoint>::new();
    let mut desc = Mat::default();
    let mask = Mat::default();
    detector
        .detect_and_compute(gray, &mask, &mut kps, &mut desc, false)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    Ok((kps, desc))
}

/// Detect and compute descriptors using BRISK.
fn detect_and_compute_brisk(
    gray: &Mat,
    _max_features: u32,
) -> HResult<(Vector<CvKeyPoint>, Mat)> {
    let mut detector = opencv::features2d::BRISK::create(30, 3, 1.0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut kps = Vector::<CvKeyPoint>::new();
    let mut desc = Mat::default();
    let mask = Mat::default();
    detector
        .detect_and_compute(gray, &mask, &mut kps, &mut desc, false)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    Ok((kps, desc))
}

fn detect_and_compute(
    gray: &Mat,
    descriptor_type: DescriptorType,
    max_features: u32,
) -> HResult<(Vector<CvKeyPoint>, Mat)> {
    match descriptor_type {
        DescriptorType::ORB => detect_and_compute_orb(gray, max_features),
        DescriptorType::BRISK => detect_and_compute_brisk(gray, max_features),
    }
}

/// Detect keypoints in an image using the specified descriptor type.
pub fn detect_keypoints(
    image: &HImage,
    descriptor_type: DescriptorType,
    max_features: u32,
) -> HResult<Vec<KeyPoint>> {
    let gray = to_gray_mat(image)?;
    let (kps, _desc) = detect_and_compute(&gray, descriptor_type, max_features)?;
    convert_keypoints(&kps)
}

/// Match descriptors between two images using BFMatcher + Lowe's ratio test.
///
/// * `ratio_threshold` — Lowe's ratio test threshold (typically 0.7-0.8).
pub fn match_descriptors(
    image1: &HImage,
    image2: &HImage,
    descriptor_type: DescriptorType,
    max_features: u32,
    ratio_threshold: f32,
) -> HResult<Vec<DescriptorMatch>> {
    let gray1 = to_gray_mat(image1)?;
    let gray2 = to_gray_mat(image2)?;

    let (_kps1, desc1) = detect_and_compute(&gray1, descriptor_type, max_features)?;
    let (_kps2, desc2) = detect_and_compute(&gray2, descriptor_type, max_features)?;

    if desc1.empty() || desc2.empty() {
        return Ok(Vec::new());
    }

    // BFMatcher with Hamming distance (for binary descriptors)
    let bf = BFMatcher::create(opencv::core::NORM_HAMMING, false)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mask = Mat::default();
    let mut knn_matches: Vector<Vector<DMatch>> = Vector::new();
    bf.knn_train_match(&desc1, &desc2, &mut knn_matches, 2, &mask, false)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Lowe's ratio test
    let mut good_matches = Vec::new();
    for i in 0..knn_matches.len() {
        let pair = knn_matches
            .get(i)
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        if pair.len() >= 2 {
            let m = pair.get(0).map_err(|e| HalconError::OpenCv(e.to_string()))?;
            let n = pair.get(1).map_err(|e| HalconError::OpenCv(e.to_string()))?;
            if m.distance < ratio_threshold * n.distance {
                good_matches.push(DescriptorMatch {
                    query_idx: m.query_idx as usize,
                    train_idx: m.train_idx as usize,
                    distance: m.distance,
                });
            }
        }
    }

    Ok(good_matches)
}

/// Compute a homography from matched keypoints using RANSAC.
pub fn find_homography(
    matches: &[DescriptorMatch],
    kp1: &[KeyPoint],
    kp2: &[KeyPoint],
) -> HResult<HomMat2D> {
    if matches.len() < 4 {
        return Err(HalconError::InvalidParameter(
            "find_homography requires at least 4 matches".into(),
        ));
    }

    let mut src_pts = Vector::<opencv::core::Point2f>::new();
    let mut dst_pts = Vector::<opencv::core::Point2f>::new();

    for m in matches {
        let p1 = &kp1[m.query_idx];
        let p2 = &kp2[m.train_idx];
        src_pts.push(opencv::core::Point2f::new(p1.x, p1.y));
        dst_pts.push(opencv::core::Point2f::new(p2.x, p2.y));
    }

    let h_mat = opencv::calib3d::find_homography(
        &src_pts,
        &dst_pts,
        &mut Mat::default(),
        opencv::calib3d::RANSAC,
        3.0,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Convert 3x3 Mat to HomMat2D
    if h_mat.rows() != 3 || h_mat.cols() != 3 {
        return Err(HalconError::Other(
            "findHomography returned invalid matrix".into(),
        ));
    }

    let mut vals = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            vals[r * 3 + c] = *h_mat
                .at_2d::<f64>(r as i32, c as i32)
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        }
    }

    let mat = Matrix3::new(
        vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8],
    );

    Ok(HomMat2D::from_matrix(mat))
}

#[cfg(test)]
mod tests {
    use super::*;
    use halcon_core::PixelFormat;

    fn make_test_image() -> HImage {
        let w = 128u32;
        let h = 128u32;
        let mut data = vec![0u8; (w * h) as usize];
        for r in 0..h {
            for c in 0..w {
                data[(r * w + c) as usize] = ((r * 7 + c * 13) % 256) as u8;
            }
        }
        HImage::new(&data, w, h, w, PixelFormat::Mono8).unwrap()
    }

    #[test]
    fn test_detect_keypoints() {
        let img = make_test_image();
        let kps = detect_keypoints(&img, DescriptorType::ORB, 100).unwrap();
        assert!(!kps.is_empty(), "should detect keypoints");
    }

    #[test]
    fn test_match_self_identity() {
        let img = make_test_image();
        let matches = match_descriptors(&img, &img, DescriptorType::ORB, 200, 0.8).unwrap();
        assert!(!matches.is_empty(), "self-match should find matches");
        for m in &matches {
            assert_eq!(m.distance, 0.0, "self-match distance should be 0");
        }
    }

    #[test]
    fn test_find_homography_self() {
        let img = make_test_image();
        let kps = detect_keypoints(&img, DescriptorType::ORB, 200).unwrap();
        let matches = match_descriptors(&img, &img, DescriptorType::ORB, 200, 0.8).unwrap();

        if matches.len() >= 4 {
            let h = find_homography(&matches, &kps, &kps).unwrap();
            let m = h.as_matrix();
            assert!((m[(0, 0)] - 1.0).abs() < 0.1, "h[0,0] = {}", m[(0, 0)]);
            assert!((m[(1, 1)] - 1.0).abs() < 0.1, "h[1,1] = {}", m[(1, 1)]);
            assert!((m[(2, 2)] - 1.0).abs() < 0.1, "h[2,2] = {}", m[(2, 2)]);
        }
    }
}
