//! halcon-imgproc: 图像处理算法模块
//!
//! 封装 OpenCV 算法，提供基于 HImage 的 Rust 友好 API。
//! OpenCV 的 Mat 类型被隔离在本 crate 内部，不对外暴露。

mod convert;

pub mod bead;
pub mod color;
pub mod arithmetic;
pub mod classify;
pub mod calibration;
pub mod code_reader;
pub mod contours;
pub mod descriptor_match;
pub mod edge;
pub mod fft;
pub mod filter;
pub mod hough;
pub mod inpainting;
pub mod mosaic;
pub mod mser;
pub mod optical_flow;
pub mod polar;
pub mod region_growing;
pub mod skeleton;
pub mod subpix_edge;
pub mod histogram;
pub mod matching;
pub mod measure;
pub mod morphology;
pub mod ocr;
pub mod region_ops;
pub mod texture;
pub mod threshold;
pub mod transform;
pub mod vision3d;

// 导出常用函数
pub use bead::{inspect_bead, BeadResult};
pub use code_reader::{detect_codes, find_bar_code, find_data_matrix, find_qr_code, CodeResult, CodeType};
pub use calibration::{
    calibrate_camera, compose_poses, find_checkerboard, find_circle_grid, hand_eye_calibration,
    image_to_world, invert_pose, pose_to_hom_mat, stereo_calibrate, stereo_rectify,
    undistort_image, world_to_image, CalibrationResult, CameraParameters, CameraPose,
    HandEyeMethod, HandEyeResult, HandEyeSetup, StereoCalibrationResult,
};
pub use descriptor_match::{
    detect_keypoints, find_homography as find_descriptor_homography, match_descriptors,
    DescriptorMatch, DescriptorType, KeyPoint,
};
pub use inpainting::{inpaint, InpaintMethod};
pub use mosaic::{blend_images, stitch_images};
pub use mser::{detect_mser, MserRegion};
pub use optical_flow::{flow_to_image, optical_flow_farneback, FlowField};
pub use polar::{polar_trans_image, polar_trans_image_inv};
pub use region_growing::{region_growing, region_growing_multi};
pub use skeleton::{skeleton, skeleton_region};
pub use arithmetic::{
    abs_diff_image, add_image, and_image, invert_image, max_image, min_image, mult_image,
    or_image, scale_image, sub_image, xor_image,
};
pub use contours::{find_contours, equalize_hist, RetrievalMode};
pub use histogram::{gray_histo, gray_histo_full, gray_histo_range, intensity, mean_gray, min_max_gray};
pub use edge::{canny, laplacian, sobel};
pub use hough::{hough_circles, hough_line_accumulator, hough_line_segments, hough_lines, HoughCircleMethod};
pub use fft::{
    fft_band_pass, fft_high_pass, fft_image, fft_low_pass, fft_magnitude, fft_phase,
    frequency_filter, ifft_image, FrequencyFilter, FrequencyImage,
};
pub use filter::{bilateral_filter, gaussian_blur, mean_blur, median_blur};
pub use subpix_edge::{edges_sub_pix, edges_sub_pix_canny, threshold_sub_pix};
pub use morphology::{black_hat, closing, dilate, erode, opening, top_hat, KernelShape};
pub use matching::{
    build_gradient_map, non_max_suppression, MatchResult, NccModel, ShapeModel,
};
pub use measure::{
    extract_profile, measure_pairs, measure_pos, sample_bilinear, smooth_profile, EdgePairResult,
    EdgeResult, EdgeTransition, MeasureHandle,
};
pub use ocr::{extract_char_features, segment_characters, CharResult, OcrModel, OcrResult};
pub use region_ops::reduce_domain;
pub use threshold::{adaptive_threshold, otsu_threshold, threshold, threshold_to_region};
pub use transform::{
    affine_trans_contour, affine_trans_contours, affine_trans_image, affine_trans_image_size,
    affine_trans_region, projective_trans_image, Interpolation,
};
pub use classify::{ClassificationResult, ClassifierKnn, ClassifierMlp};
pub use vision3d::{fit_plane, height_threshold, subtract_plane, stereo_disparity};
pub use color::{
    bgr_to_rgb, compose3, count_channels, decompose3, gray_to_rgb, hsl_to_rgb, hsv_to_rgb,
    lab_to_rgb, rgb_to_bgr, rgb_to_gray, rgb_to_hsl, rgb_to_hsv, rgb_to_lab, rgb_to_ycrcb,
    rgb_to_yuv, ycrcb_to_rgb, yuv_to_rgb,
};
pub use texture::{
    gabor_filter, glcm_features, laws_texture_energy, lbp, GlcmFeatures, LawsKernel,
    VariationModel,
};
