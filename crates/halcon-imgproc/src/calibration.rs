//! Camera calibration module
//!
//! Provides camera calibration using checkerboard or circle grid patterns,
//! lens distortion correction, and coordinate transformations between
//! image and world coordinate systems.

use halcon_core::{HImage, HResult, HalconError, HomMat2D, Point2D};
use nalgebra::Matrix3;
use opencv::calib3d;
use opencv::core::{
    self as cv_core, Mat, MatTraitConst, Point2f, Point3f, Size, TermCriteria, Vector,
    AlgorithmHint,
};
use opencv::imgproc;
use serde::{Deserialize, Serialize};

use crate::convert::{himage_to_mat, mat_to_himage};

/// Intrinsic camera parameters (pinhole model + distortion coefficients).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraParameters {
    /// Focal length x (pixels)
    pub fx: f64,
    /// Focal length y (pixels)
    pub fy: f64,
    /// Principal point x
    pub cx: f64,
    /// Principal point y
    pub cy: f64,
    /// Radial distortion coefficient 1
    pub k1: f64,
    /// Radial distortion coefficient 2
    pub k2: f64,
    /// Tangential distortion 1
    pub p1: f64,
    /// Tangential distortion 2
    pub p2: f64,
    /// Radial distortion coefficient 3
    pub k3: f64,
    /// Image width
    pub image_width: u32,
    /// Image height
    pub image_height: u32,
}

impl CameraParameters {
    /// Build the 3x3 camera intrinsic matrix as a flat row-major array.
    ///
    /// ```text
    /// | fx  0  cx |
    /// |  0  fy cy |
    /// |  0  0   1 |
    /// ```
    pub fn camera_matrix_flat(&self) -> [f64; 9] {
        [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]
    }

    /// Build an OpenCV camera matrix (Mat 3x3 CV_64F).
    fn to_cv_camera_matrix(&self) -> Result<Mat, opencv::Error> {
        let data: [[f64; 3]; 3] = [
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ];
        let mat = Mat::from_slice_2d(&data)?;
        let mut owned = Mat::default();
        mat.copy_to(&mut owned)?;
        Ok(owned)
    }

    /// Build an OpenCV distortion coefficient vector [k1, k2, p1, p2, k3].
    fn to_cv_dist_coeffs(&self) -> Result<Mat, opencv::Error> {
        let data = [[self.k1, self.k2, self.p1, self.p2, self.k3]];
        let mat = Mat::from_slice_2d(&data)?;
        let mut owned = Mat::default();
        mat.copy_to(&mut owned)?;
        Ok(owned)
    }
}

/// Calibration result containing camera parameters and per-image extrinsics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationResult {
    /// Calibrated camera intrinsic parameters
    pub camera_params: CameraParameters,
    /// Overall reprojection error (RMS pixels)
    pub reprojection_error: f64,
    /// One pose per calibration image
    pub extrinsics: Vec<CameraPose>,
}

/// Camera pose (extrinsics) — rotation and translation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraPose {
    /// 3x3 rotation matrix (row-major)
    pub rotation: [f64; 9],
    /// Translation vector
    pub translation: [f64; 3],
}

// ---------------------------------------------------------------------------
// Helper: convert HImage to a grayscale OpenCV Mat
// ---------------------------------------------------------------------------

fn to_gray_mat(image: &HImage) -> HResult<Mat> {
    let mat = himage_to_mat(image)?;
    let channels = mat.channels();
    if channels == 1 {
        return Ok(mat);
    }
    let mut gray = Mat::default();
    let code = match channels {
        3 => imgproc::COLOR_BGR2GRAY,
        4 => imgproc::COLOR_BGRA2GRAY,
        _ => {
            return Err(HalconError::UnsupportedFormat(format!(
                "Cannot convert {} channel image to grayscale",
                channels
            )));
        }
    };
    imgproc::cvt_color(&mat, &mut gray, code, 0, AlgorithmHint::ALGO_HINT_DEFAULT)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    Ok(gray)
}

// ---------------------------------------------------------------------------
// Helper: build object points for a planar calibration pattern
// ---------------------------------------------------------------------------

fn build_object_points(rows: u32, cols: u32, square_size: f64) -> Vector<Point3f> {
    let mut pts = Vector::new();
    for r in 0..rows {
        for c in 0..cols {
            pts.push(Point3f::new(
                c as f32 * square_size as f32,
                r as f32 * square_size as f32,
                0.0,
            ));
        }
    }
    pts
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Find checkerboard corners in an image.
///
/// `rows` and `cols` are the number of **inner** corners (not squares).
/// Returns corner points in row-major order with sub-pixel refinement.
pub fn find_checkerboard(image: &HImage, rows: u32, cols: u32) -> HResult<Vec<Point2D>> {
    let gray = to_gray_mat(image)?;
    let pattern_size = Size::new(cols as i32, rows as i32);

    let mut corners = Vector::<Point2f>::new();
    let found = calib3d::find_chessboard_corners(
        &gray,
        pattern_size,
        &mut corners,
        calib3d::CALIB_CB_ADAPTIVE_THRESH | calib3d::CALIB_CB_NORMALIZE_IMAGE,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    if !found {
        return Err(HalconError::Other(
            "Checkerboard corners not found".into(),
        ));
    }

    // Sub-pixel refinement
    let criteria = TermCriteria::new(
        cv_core::TermCriteria_COUNT + cv_core::TermCriteria_EPS,
        30,
        0.001,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    imgproc::corner_sub_pix(
        &gray,
        &mut corners,
        Size::new(11, 11),
        Size::new(-1, -1),
        criteria,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let result = corners
        .iter()
        .map(|p| Point2D::new(p.x as f64, p.y as f64))
        .collect();
    Ok(result)
}

/// Find circle grid centers in an image.
///
/// `rows` and `cols` define the grid dimensions.
pub fn find_circle_grid(image: &HImage, rows: u32, cols: u32) -> HResult<Vec<Point2D>> {
    let gray = to_gray_mat(image)?;
    let pattern_size = Size::new(cols as i32, rows as i32);

    let mut centers = Vector::<Point2f>::new();
    let finder_params = calib3d::CirclesGridFinderParameters::default()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let found = calib3d::find_circles_grid(
        &gray,
        pattern_size,
        &mut centers,
        calib3d::CALIB_CB_SYMMETRIC_GRID,
        None::<&opencv::core::Ptr<opencv::features2d::Feature2D>>,
        finder_params,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    if !found {
        return Err(HalconError::Other("Circle grid not found".into()));
    }

    let result = centers
        .iter()
        .map(|p| Point2D::new(p.x as f64, p.y as f64))
        .collect();
    Ok(result)
}

/// Calibrate camera from multiple views of a planar calibration pattern.
///
/// * `image_points` — detected corners from each calibration image.
/// * `board_size` — (rows, cols) of the inner corners / circle centres.
/// * `square_size` — physical size of one square/circle spacing (e.g. mm).
/// * `image_width`, `image_height` — resolution of the calibration images.
pub fn calibrate_camera(
    image_points: &[Vec<Point2D>],
    board_size: (u32, u32),
    square_size: f64,
    image_width: u32,
    image_height: u32,
) -> HResult<CalibrationResult> {
    if image_points.is_empty() {
        return Err(HalconError::InvalidParameter(
            "image_points must contain at least one view".into(),
        ));
    }

    let (rows, cols) = board_size;
    let obj_pts = build_object_points(rows, cols, square_size);

    // Build OpenCV vectors
    let mut all_obj: Vector<Vector<Point3f>> = Vector::new();
    let mut all_img: Vector<Vector<Point2f>> = Vector::new();

    for pts in image_points {
        let expected = (rows * cols) as usize;
        if pts.len() != expected {
            return Err(HalconError::InvalidParameter(format!(
                "Expected {} points per view, got {}",
                expected,
                pts.len()
            )));
        }
        all_obj.push(obj_pts.clone());

        let mut img_vec = Vector::<Point2f>::new();
        for p in pts {
            img_vec.push(Point2f::new(p.x as f32, p.y as f32));
        }
        all_img.push(img_vec);
    }

    let image_size = Size::new(image_width as i32, image_height as i32);
    let mut camera_matrix = Mat::default();
    let mut dist_coeffs = Mat::default();
    let mut rvecs = Vector::<Mat>::new();
    let mut tvecs = Vector::<Mat>::new();

    let rms = calib3d::calibrate_camera(
        &all_obj,
        &all_img,
        image_size,
        &mut camera_matrix,
        &mut dist_coeffs,
        &mut rvecs,
        &mut tvecs,
        0, // flags
        TermCriteria::new(
            cv_core::TermCriteria_COUNT + cv_core::TermCriteria_EPS,
            30,
            f64::EPSILON,
        )
        .map_err(|e| HalconError::OpenCv(e.to_string()))?,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    // Extract camera parameters
    let fx = *camera_matrix
        .at_2d::<f64>(0, 0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let fy = *camera_matrix
        .at_2d::<f64>(1, 1)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let cx = *camera_matrix
        .at_2d::<f64>(0, 2)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let cy = *camera_matrix
        .at_2d::<f64>(1, 2)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let k1 = *dist_coeffs
        .at::<f64>(0)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let k2 = *dist_coeffs
        .at::<f64>(1)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let p1 = *dist_coeffs
        .at::<f64>(2)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let p2 = *dist_coeffs
        .at::<f64>(3)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let k3 = *dist_coeffs
        .at::<f64>(4)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let camera_params = CameraParameters {
        fx,
        fy,
        cx,
        cy,
        k1,
        k2,
        p1,
        p2,
        k3,
        image_width,
        image_height,
    };

    // Extract per-image extrinsics
    let mut extrinsics = Vec::with_capacity(rvecs.len());
    for i in 0..rvecs.len() {
        let rvec = rvecs.get(i).map_err(|e| HalconError::OpenCv(e.to_string()))?;
        let tvec = tvecs.get(i).map_err(|e| HalconError::OpenCv(e.to_string()))?;

        // Convert Rodrigues vector to rotation matrix
        let mut rmat = Mat::default();
        calib3d::rodrigues(&rvec, &mut rmat, &mut Mat::default())
            .map_err(|e| HalconError::OpenCv(e.to_string()))?;

        let mut rotation = [0.0f64; 9];
        for r in 0..3 {
            for c in 0..3 {
                rotation[r * 3 + c] = *rmat
                    .at_2d::<f64>(r as i32, c as i32)
                    .map_err(|e| HalconError::OpenCv(e.to_string()))?;
            }
        }

        let mut translation = [0.0f64; 3];
        for j in 0..3 {
            translation[j] = *tvec
                .at::<f64>(j as i32)
                .map_err(|e| HalconError::OpenCv(e.to_string()))?;
        }

        extrinsics.push(CameraPose {
            rotation,
            translation,
        });
    }

    Ok(CalibrationResult {
        camera_params,
        reprojection_error: rms,
        extrinsics,
    })
}

/// Remove lens distortion from an image using calibrated camera parameters.
pub fn undistort_image(image: &HImage, params: &CameraParameters) -> HResult<HImage> {
    let src = himage_to_mat(image)?;
    let camera_matrix = params
        .to_cv_camera_matrix()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let dist_coeffs = params
        .to_cv_dist_coeffs()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut dst = Mat::default();
    calib3d::undistort(&src, &mut dst, &camera_matrix, &dist_coeffs, &camera_matrix)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    mat_to_himage(&dst)
}

/// Convert an image-space pixel coordinate to world coordinates (Z=0 plane).
///
/// Uses the camera intrinsics and a specific pose (extrinsics) to back-project
/// the point onto the world Z=0 plane.
pub fn image_to_world(
    point: &Point2D,
    params: &CameraParameters,
    pose: &CameraPose,
) -> HResult<Point2D> {
    // Undistort the image point first
    let cam = params
        .to_cv_camera_matrix()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;
    let dist = params
        .to_cv_dist_coeffs()
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let mut src_pts = Vector::<Point2f>::new();
    src_pts.push(Point2f::new(point.x as f32, point.y as f32));
    let mut undistorted = Vector::<Point2f>::new();

    calib3d::undistort_points(&src_pts, &mut undistorted, &cam, &dist, &Mat::default(), &cam)
        .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let uv = undistorted.get(0).map_err(|e: opencv::Error| HalconError::OpenCv(e.to_string()))?;

    // Build normalized camera coordinates
    let u = (uv.x as f64 - params.cx) / params.fx;
    let v = (uv.y as f64 - params.cy) / params.fy;

    // R and t
    let r = &pose.rotation;
    let t = &pose.translation;

    // We want the world point P = (X, Y, 0) such that:
    //   s * [u, v, 1]^T = R * [X, Y, 0]^T + t
    // This gives us:
    //   s*u = r00*X + r01*Y + tx
    //   s*v = r10*X + r11*Y + ty
    //   s   = r20*X + r21*Y + tz
    //
    // From the third equation: s = r20*X + r21*Y + tz
    // Substituting into first two:
    //   (r20*X + r21*Y + tz)*u = r00*X + r01*Y + tx
    //   (r20*X + r21*Y + tz)*v = r10*X + r11*Y + ty
    //
    //   X*(r00 - u*r20) + Y*(r01 - u*r21) = u*tz - tx
    //   X*(r10 - v*r20) + Y*(r11 - v*r21) = v*tz - ty

    let a00 = r[0] - u * r[6];
    let a01 = r[1] - u * r[7];
    let a10 = r[3] - v * r[6];
    let a11 = r[4] - v * r[7];

    let b0 = u * t[2] - t[0];
    let b1 = v * t[2] - t[1];

    let det = a00 * a11 - a01 * a10;
    if det.abs() < 1e-12 {
        return Err(HalconError::Other(
            "Degenerate configuration: cannot solve image-to-world mapping".into(),
        ));
    }

    let world_x = (b0 * a11 - b1 * a01) / det;
    let world_y = (a00 * b1 - a10 * b0) / det;

    Ok(Point2D::new(world_x, world_y))
}

/// Convert a world coordinate (on the Z=0 plane) to image pixel coordinates.
///
/// Uses the camera intrinsics and a specific pose to project the 3D point
/// into the image.
pub fn world_to_image(
    point: &Point2D,
    params: &CameraParameters,
    pose: &CameraPose,
) -> HResult<Point2D> {
    let r = &pose.rotation;
    let t = &pose.translation;

    // World point on Z=0 plane
    let wx = point.x;
    let wy = point.y;

    // Camera coordinates: Pc = R * Pw + t  (with Pw.z = 0)
    let cam_x = r[0] * wx + r[1] * wy + t[0];
    let cam_y = r[3] * wx + r[4] * wy + t[1];
    let cam_z = r[6] * wx + r[7] * wy + t[2];

    if cam_z.abs() < 1e-12 {
        return Err(HalconError::Other(
            "Point is at or behind the camera (Z ≈ 0)".into(),
        ));
    }

    // Normalized image coordinates
    let xn = cam_x / cam_z;
    let yn = cam_y / cam_z;

    // Apply distortion
    let r2 = xn * xn + yn * yn;
    let r4 = r2 * r2;
    let r6 = r4 * r2;

    let radial = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6;
    let xd = xn * radial + 2.0 * params.p1 * xn * yn + params.p2 * (r2 + 2.0 * xn * xn);
    let yd = yn * radial + params.p1 * (r2 + 2.0 * yn * yn) + 2.0 * params.p2 * xn * yn;

    // Pixel coordinates
    let px = params.fx * xd + params.cx;
    let py = params.fy * yd + params.cy;

    Ok(Point2D::new(px, py))
}

// ---------------------------------------------------------------------------
// Hand-eye calibration
// ---------------------------------------------------------------------------

/// Method for solving the AX = XB hand-eye calibration equation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum HandEyeMethod {
    /// Tsai-Lenz (1989) — classic, rotation then translation
    Tsai,
    /// Park-Martin (1994)
    Park,
    /// Horaud et al. (1995)
    Horaud,
    /// Daniilidis (1999) — dual quaternion
    Daniilidis,
}

/// Physical setup of the hand-eye system.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum HandEyeSetup {
    /// Camera mounted on robot end-effector
    EyeInHand,
    /// Camera fixed, looking at the robot
    EyeToHand,
}

/// Result of hand-eye calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandEyeResult {
    /// The hand-eye transform X
    pub transform: CameraPose,
    /// Rotation error in radians (mean angular residual across AX=XB pairs)
    pub residual_rotation: f64,
    /// Translation error in mm (mean Euclidean residual across AX=XB pairs)
    pub residual_translation: f64,
}

/// Helper: convert a CameraPose rotation (3x3 row-major) to an OpenCV 3x3 Mat (CV_64F).
fn rotation_to_mat(rotation: &[f64; 9]) -> Result<Mat, opencv::Error> {
    let data: [[f64; 3]; 3] = [
        [rotation[0], rotation[1], rotation[2]],
        [rotation[3], rotation[4], rotation[5]],
        [rotation[6], rotation[7], rotation[8]],
    ];
    let mat = Mat::from_slice_2d(&data)?;
    let mut owned = Mat::default();
    mat.copy_to(&mut owned)?;
    Ok(owned)
}

/// Helper: convert a translation [f64; 3] to an OpenCV 3x1 Mat (CV_64F).
fn translation_to_mat(translation: &[f64; 3]) -> Result<Mat, opencv::Error> {
    let data: [[f64; 1]; 3] = [[translation[0]], [translation[1]], [translation[2]]];
    let mat = Mat::from_slice_2d(&data)?;
    let mut owned = Mat::default();
    mat.copy_to(&mut owned)?;
    Ok(owned)
}

/// Helper: read a 3x3 OpenCV Mat (CV_64F) into a [f64; 9] row-major array.
fn mat_to_rotation(mat: &Mat) -> Result<[f64; 9], opencv::Error> {
    let mut rotation = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            rotation[r * 3 + c] = *mat.at_2d::<f64>(r as i32, c as i32)?;
        }
    }
    Ok(rotation)
}

/// Helper: read a 3x1 or 1x3 OpenCV Mat (CV_64F) into a [f64; 3] array.
fn mat_to_translation(mat: &Mat) -> Result<[f64; 3], opencv::Error> {
    let mut translation = [0.0f64; 3];
    let rows = mat.rows();
    let cols = mat.cols();
    if rows == 3 && cols == 1 {
        for i in 0..3 {
            translation[i] = *mat.at_2d::<f64>(i as i32, 0)?;
        }
    } else if rows == 1 && cols == 3 {
        for i in 0..3 {
            translation[i] = *mat.at_2d::<f64>(0, i as i32)?;
        }
    } else {
        // Fallback: try linear access
        for i in 0..3 {
            translation[i] = *mat.at::<f64>(i as i32)?;
        }
    }
    Ok(translation)
}

/// Map our `HandEyeMethod` to OpenCV's `HandEyeCalibrationMethod`.
fn to_cv_hand_eye_method(
    method: HandEyeMethod,
) -> calib3d::HandEyeCalibrationMethod {
    match method {
        HandEyeMethod::Tsai => calib3d::HandEyeCalibrationMethod::CALIB_HAND_EYE_TSAI,
        HandEyeMethod::Park => calib3d::HandEyeCalibrationMethod::CALIB_HAND_EYE_PARK,
        HandEyeMethod::Horaud => calib3d::HandEyeCalibrationMethod::CALIB_HAND_EYE_HORAUD,
        HandEyeMethod::Daniilidis => {
            calib3d::HandEyeCalibrationMethod::CALIB_HAND_EYE_DANIILIDIS
        }
    }
}

/// Compose two rigid transforms: result = A * B.
///
/// - `R_result = R_a * R_b`
/// - `t_result = R_a * t_b + t_a`
pub fn compose_poses(pose_a: &CameraPose, pose_b: &CameraPose) -> CameraPose {
    let ra = &pose_a.rotation;
    let rb = &pose_b.rotation;
    let ta = &pose_a.translation;
    let tb = &pose_b.translation;

    // R_result = R_a * R_b (3x3 row-major multiplication)
    let mut r_out = [0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            r_out[i * 3 + j] =
                ra[i * 3] * rb[j] + ra[i * 3 + 1] * rb[3 + j] + ra[i * 3 + 2] * rb[6 + j];
        }
    }

    // t_result = R_a * t_b + t_a
    let t_out = [
        ra[0] * tb[0] + ra[1] * tb[1] + ra[2] * tb[2] + ta[0],
        ra[3] * tb[0] + ra[4] * tb[1] + ra[5] * tb[2] + ta[1],
        ra[6] * tb[0] + ra[7] * tb[1] + ra[8] * tb[2] + ta[2],
    ];

    CameraPose {
        rotation: r_out,
        translation: t_out,
    }
}

/// Compute the inverse rigid transform.
///
/// - `R_inv = R^T`
/// - `t_inv = -R^T * t`
pub fn invert_pose(pose: &CameraPose) -> CameraPose {
    let r = &pose.rotation;
    let t = &pose.translation;

    // R_inv = R^T (transpose of 3x3 row-major)
    let r_inv = [
        r[0], r[3], r[6], // row 0 of R^T = column 0 of R
        r[1], r[4], r[7], // row 1 of R^T = column 1 of R
        r[2], r[5], r[8], // row 2 of R^T = column 2 of R
    ];

    // t_inv = -R^T * t
    let t_inv = [
        -(r_inv[0] * t[0] + r_inv[1] * t[1] + r_inv[2] * t[2]),
        -(r_inv[3] * t[0] + r_inv[4] * t[1] + r_inv[5] * t[2]),
        -(r_inv[6] * t[0] + r_inv[7] * t[1] + r_inv[8] * t[2]),
    ];

    CameraPose {
        rotation: r_inv,
        translation: t_inv,
    }
}

/// Convert a 3D camera pose to a 2D homogeneous matrix (project to XY plane).
///
/// Extracts the 2D rotation (from the Z-axis rotation component) and the
/// X/Y translation to form a 2D affine transform.
pub fn pose_to_hom_mat(pose: &CameraPose) -> HomMat2D {
    let r = &pose.rotation;
    let t = &pose.translation;

    // Extract the 2D affine submatrix from the 3D pose:
    // The 2D transform uses the top-left 2x2 of the rotation and X/Y translation.
    //
    // | r00 r01 tx |
    // | r10 r11 ty |
    // |  0   0   1 |
    let mat = Matrix3::new(
        r[0], r[1], t[0], r[3], r[4], t[1], 0.0, 0.0, 1.0,
    );
    HomMat2D::from_matrix(mat)
}

/// Perform hand-eye calibration.
///
/// Solves the equation **AX = XB** (eye-in-hand) or **AX = ZB** (eye-to-hand) where:
/// - A = relative robot motion (from robot joint encoders)
/// - B = relative camera motion (from calibration board poses)
/// - X = the unknown hand-eye transform
///
/// # Arguments
/// * `robot_poses` — robot end-effector poses for each calibration position
/// * `camera_poses` — camera extrinsic poses for each position (from camera calibration)
/// * `setup` — whether the camera is mounted on the end-effector or fixed
/// * `method` — the solving method to use
///
/// # Errors
/// Returns an error if the arrays have different lengths or fewer than 3 positions.
pub fn hand_eye_calibration(
    robot_poses: &[CameraPose],
    camera_poses: &[CameraPose],
    setup: HandEyeSetup,
    method: HandEyeMethod,
) -> HResult<HandEyeResult> {
    let n = robot_poses.len();
    if n != camera_poses.len() {
        return Err(HalconError::InvalidParameter(format!(
            "robot_poses length ({}) must equal camera_poses length ({})",
            n,
            camera_poses.len()
        )));
    }
    if n < 3 {
        return Err(HalconError::InvalidParameter(
            "At least 3 calibration positions are required".into(),
        ));
    }

    let map_err = |e: opencv::Error| HalconError::OpenCv(e.to_string());

    match setup {
        HandEyeSetup::EyeInHand => {
            // OpenCV calibrateHandEye expects:
            //   R_gripper2base, t_gripper2base  (robot poses: end-effector in base frame)
            //   R_target2cam, t_target2cam       (calibration board in camera frame)
            // Output: R_cam2gripper, t_cam2gripper

            let mut r_gripper2base = Vector::<Mat>::new();
            let mut t_gripper2base = Vector::<Mat>::new();
            let mut r_target2cam = Vector::<Mat>::new();
            let mut t_target2cam = Vector::<Mat>::new();

            for i in 0..n {
                r_gripper2base
                    .push(rotation_to_mat(&robot_poses[i].rotation).map_err(map_err)?);
                t_gripper2base
                    .push(translation_to_mat(&robot_poses[i].translation).map_err(map_err)?);
                r_target2cam
                    .push(rotation_to_mat(&camera_poses[i].rotation).map_err(map_err)?);
                t_target2cam
                    .push(translation_to_mat(&camera_poses[i].translation).map_err(map_err)?);
            }

            let mut r_cam2gripper = Mat::default();
            let mut t_cam2gripper = Mat::default();

            calib3d::calibrate_hand_eye(
                &r_gripper2base,
                &t_gripper2base,
                &r_target2cam,
                &t_target2cam,
                &mut r_cam2gripper,
                &mut t_cam2gripper,
                to_cv_hand_eye_method(method),
            )
            .map_err(map_err)?;

            let rotation = mat_to_rotation(&r_cam2gripper).map_err(map_err)?;
            let translation = mat_to_translation(&t_cam2gripper).map_err(map_err)?;
            let transform = CameraPose {
                rotation,
                translation,
            };

            // Compute residuals: for each consecutive pair (i, i+1),
            // A_i * X should equal X * B_i where:
            //   A_i = inv(robot[i+1]) * robot[i]   (relative robot motion)
            //   B_i = camera[i+1] * inv(camera[i])  (relative camera motion)
            let (res_rot, res_trans) =
                compute_ax_xb_residuals(robot_poses, camera_poses, &transform);

            Ok(HandEyeResult {
                transform,
                residual_rotation: res_rot,
                residual_translation: res_trans,
            })
        }
        HandEyeSetup::EyeToHand => {
            // OpenCV calibrateRobotWorldHandEye expects:
            //   R_world2cam, t_world2cam     (calibration board in camera frame)
            //   R_base2gripper, t_base2gripper (inverse robot poses)
            // Output: R_base2world, t_base2world, R_gripper2cam, t_gripper2cam

            let mut r_world2cam = Vector::<Mat>::new();
            let mut t_world2cam = Vector::<Mat>::new();
            let mut r_base2gripper = Vector::<Mat>::new();
            let mut t_base2gripper = Vector::<Mat>::new();

            for i in 0..n {
                r_world2cam
                    .push(rotation_to_mat(&camera_poses[i].rotation).map_err(map_err)?);
                t_world2cam
                    .push(translation_to_mat(&camera_poses[i].translation).map_err(map_err)?);

                // base2gripper = inverse of gripper2base (robot pose)
                let inv = invert_pose(&robot_poses[i]);
                r_base2gripper
                    .push(rotation_to_mat(&inv.rotation).map_err(map_err)?);
                t_base2gripper
                    .push(translation_to_mat(&inv.translation).map_err(map_err)?);
            }

            let mut r_base2world = Mat::default();
            let mut t_base2world = Mat::default();
            let mut r_gripper2cam = Mat::default();
            let mut t_gripper2cam = Mat::default();

            // Use Shah method by default for eye-to-hand (limited methods available)
            let robot_method = calib3d::RobotWorldHandEyeCalibrationMethod::CALIB_ROBOT_WORLD_HAND_EYE_SHAH;

            calib3d::calibrate_robot_world_hand_eye(
                &r_world2cam,
                &t_world2cam,
                &r_base2gripper,
                &t_base2gripper,
                &mut r_base2world,
                &mut t_base2world,
                &mut r_gripper2cam,
                &mut t_gripper2cam,
                robot_method,
            )
            .map_err(map_err)?;

            // The primary transform of interest for eye-to-hand is base2world
            // (camera-to-world transform), but we return gripper2cam as the
            // hand-eye transform X since that's the camera-robot relationship.
            let rotation = mat_to_rotation(&r_gripper2cam).map_err(map_err)?;
            let translation = mat_to_translation(&t_gripper2cam).map_err(map_err)?;
            let transform = CameraPose {
                rotation,
                translation,
            };

            let (res_rot, res_trans) =
                compute_ax_xb_residuals(robot_poses, camera_poses, &transform);

            Ok(HandEyeResult {
                transform,
                residual_rotation: res_rot,
                residual_translation: res_trans,
            })
        }
    }
}

/// Compute mean AX=XB residuals over consecutive pose pairs.
///
/// For each pair (i, i+1):
///   A_i = inv(robot[i]) * robot[i+1]
///   B_i = inv(camera[i]) * camera[i+1]
/// Check: A_i * X ≈ X * B_i
fn compute_ax_xb_residuals(
    robot_poses: &[CameraPose],
    camera_poses: &[CameraPose],
    x: &CameraPose,
) -> (f64, f64) {
    let n = robot_poses.len();
    if n < 2 {
        return (0.0, 0.0);
    }

    let mut total_rot = 0.0;
    let mut total_trans = 0.0;
    let pairs = n - 1;

    for i in 0..pairs {
        // A_i = inv(robot[i]) * robot[i+1]
        let a_i = compose_poses(&invert_pose(&robot_poses[i]), &robot_poses[i + 1]);
        // B_i = inv(camera[i]) * camera[i+1]
        let b_i = compose_poses(&invert_pose(&camera_poses[i]), &camera_poses[i + 1]);

        // left = A_i * X
        let left = compose_poses(&a_i, x);
        // right = X * B_i
        let right = compose_poses(x, &b_i);

        // Rotation residual: angle of R_left^T * R_right
        let diff = compose_poses(&invert_pose(&left), &right);
        // Angle from rotation matrix: cos(theta) = (trace(R) - 1) / 2
        let trace = diff.rotation[0] + diff.rotation[4] + diff.rotation[8];
        let cos_angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0);
        total_rot += cos_angle.acos();

        // Translation residual: Euclidean distance
        let dt = [
            left.translation[0] - right.translation[0],
            left.translation[1] - right.translation[1],
            left.translation[2] - right.translation[2],
        ];
        total_trans += (dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]).sqrt();
    }

    (total_rot / pairs as f64, total_trans / pairs as f64)
}

// ---------------------------------------------------------------------------
// Stereo Calibration
// ---------------------------------------------------------------------------

/// Result of stereo camera calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StereoCalibrationResult {
    /// Calibrated intrinsics of camera 1.
    pub camera1: CameraParameters,
    /// Calibrated intrinsics of camera 2.
    pub camera2: CameraParameters,
    /// 3x3 rotation matrix from camera 1 to camera 2 (row-major).
    pub rotation: [f64; 9],
    /// Translation vector from camera 1 to camera 2.
    pub translation: [f64; 3],
    /// 3x3 essential matrix (row-major).
    pub essential_matrix: [f64; 9],
    /// 3x3 fundamental matrix (row-major).
    pub fundamental_matrix: [f64; 9],
    /// Overall RMS reprojection error.
    pub reprojection_error: f64,
}

/// Perform stereo camera calibration from corresponding image points.
///
/// * `image_points1` / `image_points2` — Detected corners in each view from camera 1 and 2.
/// * `board_size` — (rows, cols) of inner corners.
/// * `square_size` — Physical size of one square.
/// * `image_width` / `image_height` — Image resolution.
pub fn stereo_calibrate(
    image_points1: &[Vec<Point2D>],
    image_points2: &[Vec<Point2D>],
    board_size: (u32, u32),
    square_size: f64,
    image_width: u32,
    image_height: u32,
) -> HResult<StereoCalibrationResult> {
    if image_points1.len() != image_points2.len() {
        return Err(HalconError::InvalidParameter(
            "image_points1 and image_points2 must have equal length".into(),
        ));
    }
    if image_points1.is_empty() {
        return Err(HalconError::InvalidParameter(
            "At least one view required for stereo calibration".into(),
        ));
    }

    let (rows, cols) = board_size;
    let obj_pts = build_object_points(rows, cols, square_size);
    let expected = (rows * cols) as usize;

    let mut all_obj: Vector<Vector<Point3f>> = Vector::new();
    let mut all_img1: Vector<Vector<Point2f>> = Vector::new();
    let mut all_img2: Vector<Vector<Point2f>> = Vector::new();

    for (pts1, pts2) in image_points1.iter().zip(image_points2.iter()) {
        if pts1.len() != expected || pts2.len() != expected {
            return Err(HalconError::InvalidParameter(format!(
                "Expected {} points per view, got {} and {}",
                expected,
                pts1.len(),
                pts2.len()
            )));
        }
        all_obj.push(obj_pts.clone());

        let mut v1 = Vector::<Point2f>::new();
        let mut v2 = Vector::<Point2f>::new();
        for p in pts1 {
            v1.push(Point2f::new(p.x as f32, p.y as f32));
        }
        for p in pts2 {
            v2.push(Point2f::new(p.x as f32, p.y as f32));
        }
        all_img1.push(v1);
        all_img2.push(v2);
    }

    let image_size = Size::new(image_width as i32, image_height as i32);
    let mut camera_matrix1 = Mat::default();
    let mut dist_coeffs1 = Mat::default();
    let mut camera_matrix2 = Mat::default();
    let mut dist_coeffs2 = Mat::default();
    let mut r_mat = Mat::default();
    let mut t_vec = Mat::default();
    let mut e_mat = Mat::default();
    let mut f_mat = Mat::default();

    let criteria = TermCriteria::new(
        cv_core::TermCriteria_COUNT + cv_core::TermCriteria_EPS,
        100,
        1e-6,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let rms = calib3d::stereo_calibrate(
        &all_obj,
        &all_img1,
        &all_img2,
        &mut camera_matrix1,
        &mut dist_coeffs1,
        &mut camera_matrix2,
        &mut dist_coeffs2,
        image_size,
        &mut r_mat,
        &mut t_vec,
        &mut e_mat,
        &mut f_mat,
        calib3d::CALIB_FIX_INTRINSIC,
        criteria,
    )
    .map_err(|e| HalconError::OpenCv(e.to_string()))?;

    let map_err = |e: opencv::Error| HalconError::OpenCv(e.to_string());

    // Extract camera parameters
    let extract_cam = |cm: &Mat, dc: &Mat| -> HResult<CameraParameters> {
        Ok(CameraParameters {
            fx: *cm.at_2d::<f64>(0, 0).map_err(map_err)?,
            fy: *cm.at_2d::<f64>(1, 1).map_err(map_err)?,
            cx: *cm.at_2d::<f64>(0, 2).map_err(map_err)?,
            cy: *cm.at_2d::<f64>(1, 2).map_err(map_err)?,
            k1: if dc.total() > 0 { *dc.at::<f64>(0).map_err(map_err)? } else { 0.0 },
            k2: if dc.total() > 1 { *dc.at::<f64>(1).map_err(map_err)? } else { 0.0 },
            p1: if dc.total() > 2 { *dc.at::<f64>(2).map_err(map_err)? } else { 0.0 },
            p2: if dc.total() > 3 { *dc.at::<f64>(3).map_err(map_err)? } else { 0.0 },
            k3: if dc.total() > 4 { *dc.at::<f64>(4).map_err(map_err)? } else { 0.0 },
            image_width,
            image_height,
        })
    };

    let camera1 = extract_cam(&camera_matrix1, &dist_coeffs1)?;
    let camera2 = extract_cam(&camera_matrix2, &dist_coeffs2)?;
    let rotation = mat_to_rotation(&r_mat).map_err(map_err)?;
    let translation = mat_to_translation(&t_vec).map_err(map_err)?;

    let mut essential_matrix = [0.0f64; 9];
    let mut fundamental_matrix = [0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            essential_matrix[i * 3 + j] = *e_mat.at_2d::<f64>(i as i32, j as i32).map_err(map_err)?;
            fundamental_matrix[i * 3 + j] = *f_mat.at_2d::<f64>(i as i32, j as i32).map_err(map_err)?;
        }
    }

    Ok(StereoCalibrationResult {
        camera1,
        camera2,
        rotation,
        translation,
        essential_matrix,
        fundamental_matrix,
        reprojection_error: rms,
    })
}

/// Rectify a stereo image pair using stereo calibration results.
///
/// Returns the rectified versions of both images.
pub fn stereo_rectify(
    image1: &HImage,
    image2: &HImage,
    result: &StereoCalibrationResult,
) -> HResult<(HImage, HImage)> {
    let map_err = |e: opencv::Error| HalconError::OpenCv(e.to_string());

    let cm1 = result.camera1.to_cv_camera_matrix().map_err(map_err)?;
    let dc1 = result.camera1.to_cv_dist_coeffs().map_err(map_err)?;
    let cm2 = result.camera2.to_cv_camera_matrix().map_err(map_err)?;
    let dc2 = result.camera2.to_cv_dist_coeffs().map_err(map_err)?;
    let r = rotation_to_mat(&result.rotation).map_err(map_err)?;
    let t = translation_to_mat(&result.translation).map_err(map_err)?;

    let image_size = Size::new(image1.width() as i32, image1.height() as i32);

    let mut r1 = Mat::default();
    let mut r2 = Mat::default();
    let mut p1 = Mat::default();
    let mut p2 = Mat::default();
    let mut q = Mat::default();

    calib3d::stereo_rectify(
        &cm1,
        &dc1,
        &cm2,
        &dc2,
        image_size,
        &r,
        &t,
        &mut r1,
        &mut r2,
        &mut p1,
        &mut p2,
        &mut q,
        0,  // flags
        -1.0, // alpha
        Size::default(),
        &mut opencv::core::Rect::default(),
        &mut opencv::core::Rect::default(),
    )
    .map_err(map_err)?;

    // Compute rectification maps
    let mut map1x = Mat::default();
    let mut map1y = Mat::default();
    let mut map2x = Mat::default();
    let mut map2y = Mat::default();

    calib3d::init_undistort_rectify_map(
        &cm1,
        &dc1,
        &r1,
        &p1,
        image_size,
        opencv::core::CV_32FC1,
        &mut map1x,
        &mut map1y,
    )
    .map_err(map_err)?;

    calib3d::init_undistort_rectify_map(
        &cm2,
        &dc2,
        &r2,
        &p2,
        image_size,
        opencv::core::CV_32FC1,
        &mut map2x,
        &mut map2y,
    )
    .map_err(map_err)?;

    // Remap
    let src1 = himage_to_mat(image1)?;
    let src2 = himage_to_mat(image2)?;
    let mut dst1 = Mat::default();
    let mut dst2 = Mat::default();

    opencv::imgproc::remap(
        &src1,
        &mut dst1,
        &map1x,
        &map1y,
        opencv::imgproc::INTER_LINEAR,
        opencv::core::BORDER_CONSTANT,
        opencv::core::Scalar::all(0.0),
    )
    .map_err(map_err)?;

    opencv::imgproc::remap(
        &src2,
        &mut dst2,
        &map2x,
        &map2y,
        opencv::imgproc::INTER_LINEAR,
        opencv::core::BORDER_CONSTANT,
        opencv::core::Scalar::all(0.0),
    )
    .map_err(map_err)?;

    Ok((mat_to_himage(&dst1)?, mat_to_himage(&dst2)?))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_camera_parameters_construction() {
        let params = CameraParameters {
            fx: 1000.0,
            fy: 1000.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
            image_width: 640,
            image_height: 480,
        };
        assert_eq!(params.fx, 1000.0);
        assert_eq!(params.image_width, 640);

        let flat = params.camera_matrix_flat();
        assert_eq!(flat[0], 1000.0); // fx
        assert_eq!(flat[4], 1000.0); // fy
        assert_eq!(flat[2], 320.0); // cx
        assert_eq!(flat[5], 240.0); // cy
        assert_eq!(flat[8], 1.0);
    }

    #[test]
    fn test_camera_pose_identity() {
        let pose = CameraPose {
            // Identity rotation
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 10.0], // 10 units in front of camera
        };
        assert_eq!(pose.rotation[0], 1.0);
        assert_eq!(pose.translation[2], 10.0);
    }

    #[test]
    fn test_coordinate_roundtrip_no_distortion() {
        let params = CameraParameters {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
            image_width: 640,
            image_height: 480,
        };

        let pose = CameraPose {
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 100.0],
        };

        // Project a world point to image, then back-project to world
        let world_pt = Point2D::new(5.0, 3.0);
        let img_pt = world_to_image(&world_pt, &params, &pose).unwrap();

        // Verify projection: pixel = f * (X/Z) + c
        let expected_px = 800.0 * (5.0 / 100.0) + 320.0;
        let expected_py = 800.0 * (3.0 / 100.0) + 240.0;
        assert!(
            (img_pt.x - expected_px).abs() < 1e-6,
            "img x: {} vs {}",
            img_pt.x,
            expected_px
        );
        assert!(
            (img_pt.y - expected_py).abs() < 1e-6,
            "img y: {} vs {}",
            img_pt.y,
            expected_py
        );

        // Back-project
        let recovered = image_to_world(&img_pt, &params, &pose).unwrap();
        assert!(
            (recovered.x - world_pt.x).abs() < 1e-4,
            "world x: {} vs {}",
            recovered.x,
            world_pt.x
        );
        assert!(
            (recovered.y - world_pt.y).abs() < 1e-4,
            "world y: {} vs {}",
            recovered.y,
            world_pt.y
        );
    }

    #[test]
    fn test_coordinate_roundtrip_with_rotation() {
        let params = CameraParameters {
            fx: 1000.0,
            fy: 1000.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
            image_width: 640,
            image_height: 480,
        };

        // Small rotation around X axis (tilt)
        let angle = 0.1_f64; // ~5.7 degrees
        let cos = angle.cos();
        let sin = angle.sin();
        let pose = CameraPose {
            rotation: [1.0, 0.0, 0.0, 0.0, cos, -sin, 0.0, sin, cos],
            translation: [0.0, 0.0, 50.0],
        };

        let world_pt = Point2D::new(2.0, 1.5);
        let img_pt = world_to_image(&world_pt, &params, &pose).unwrap();
        let recovered = image_to_world(&img_pt, &params, &pose).unwrap();

        assert!(
            (recovered.x - world_pt.x).abs() < 1e-4,
            "world x: {} vs {}",
            recovered.x,
            world_pt.x
        );
        assert!(
            (recovered.y - world_pt.y).abs() < 1e-4,
            "world y: {} vs {}",
            recovered.y,
            world_pt.y
        );
    }

    #[test]
    fn test_world_to_image_behind_camera() {
        let params = CameraParameters {
            fx: 800.0,
            fy: 800.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
            image_width: 640,
            image_height: 480,
        };

        // Camera at Z=0 looking into the pattern plane — degenerate
        let pose = CameraPose {
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 0.0],
        };

        let result = world_to_image(&Point2D::new(0.0, 0.0), &params, &pose);
        assert!(result.is_err());
    }

    #[test]
    fn test_calibration_result_serde() {
        let result = CalibrationResult {
            camera_params: CameraParameters {
                fx: 1000.0,
                fy: 1000.0,
                cx: 320.0,
                cy: 240.0,
                k1: -0.1,
                k2: 0.01,
                p1: 0.001,
                p2: -0.001,
                k3: 0.0,
                image_width: 640,
                image_height: 480,
            },
            reprojection_error: 0.25,
            extrinsics: vec![CameraPose {
                rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                translation: [0.0, 0.0, 10.0],
            }],
        };

        let json = serde_json::to_string(&result).unwrap();
        let deserialized: CalibrationResult = serde_json::from_str(&json).unwrap();
        assert!((deserialized.reprojection_error - 0.25).abs() < 1e-10);
        assert_eq!(deserialized.extrinsics.len(), 1);
        assert!((deserialized.camera_params.k1 - (-0.1)).abs() < 1e-10);
    }

    // -----------------------------------------------------------------------
    // Hand-eye calibration tests
    // -----------------------------------------------------------------------

    const EPS: f64 = 1e-10;

    fn identity_pose() -> CameraPose {
        CameraPose {
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0, 0.0, 0.0],
        }
    }

    /// Build a rotation matrix around the Z axis (row-major).
    fn rot_z(angle: f64) -> [f64; 9] {
        let c = angle.cos();
        let s = angle.sin();
        [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]
    }

    /// Build a rotation matrix around the X axis (row-major).
    fn rot_x(angle: f64) -> [f64; 9] {
        let c = angle.cos();
        let s = angle.sin();
        [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c]
    }

    /// Build a rotation matrix around the Y axis (row-major).
    fn rot_y(angle: f64) -> [f64; 9] {
        let c = angle.cos();
        let s = angle.sin();
        [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
    }

    #[test]
    fn test_compose_with_identity() {
        let pose = CameraPose {
            rotation: rot_z(0.5),
            translation: [10.0, 20.0, 30.0],
        };
        let id = identity_pose();

        // identity * pose == pose
        let result = compose_poses(&id, &pose);
        for i in 0..9 {
            assert!(
                (result.rotation[i] - pose.rotation[i]).abs() < EPS,
                "rotation[{}]: {} vs {}",
                i,
                result.rotation[i],
                pose.rotation[i]
            );
        }
        for i in 0..3 {
            assert!(
                (result.translation[i] - pose.translation[i]).abs() < EPS,
                "translation[{}]: {} vs {}",
                i,
                result.translation[i],
                pose.translation[i]
            );
        }

        // pose * identity == pose
        let result2 = compose_poses(&pose, &id);
        for i in 0..9 {
            assert!(
                (result2.rotation[i] - pose.rotation[i]).abs() < EPS,
                "rotation[{}]: {} vs {}",
                i,
                result2.rotation[i],
                pose.rotation[i]
            );
        }
        for i in 0..3 {
            assert!(
                (result2.translation[i] - pose.translation[i]).abs() < EPS,
                "translation[{}]: {} vs {}",
                i,
                result2.translation[i],
                pose.translation[i]
            );
        }
    }

    #[test]
    fn test_invert_pose_gives_identity() {
        let pose = CameraPose {
            rotation: rot_z(0.7),
            translation: [5.0, -3.0, 12.0],
        };
        let inv = invert_pose(&pose);
        let composed = compose_poses(&pose, &inv);

        // Should be identity rotation
        let expected_r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for i in 0..9 {
            assert!(
                (composed.rotation[i] - expected_r[i]).abs() < 1e-12,
                "rotation[{}]: {} vs {}",
                i,
                composed.rotation[i],
                expected_r[i]
            );
        }
        // Should be zero translation
        for i in 0..3 {
            assert!(
                composed.translation[i].abs() < 1e-12,
                "translation[{}]: {}",
                i,
                composed.translation[i]
            );
        }
    }

    #[test]
    fn test_invert_pose_reverse_composition() {
        // Also test inv * pose = identity
        let pose = CameraPose {
            rotation: rot_x(1.2),
            translation: [-7.0, 4.0, 0.5],
        };
        let inv = invert_pose(&pose);
        let composed = compose_poses(&inv, &pose);

        let expected_r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for i in 0..9 {
            assert!(
                (composed.rotation[i] - expected_r[i]).abs() < 1e-12,
                "rotation[{}]: {} vs {}",
                i,
                composed.rotation[i],
                expected_r[i]
            );
        }
        for i in 0..3 {
            assert!(
                composed.translation[i].abs() < 1e-12,
                "translation[{}]: {}",
                i,
                composed.translation[i]
            );
        }
    }

    #[test]
    fn test_pose_to_hom_mat() {
        let angle = std::f64::consts::FRAC_PI_4; // 45 degrees
        let pose = CameraPose {
            rotation: rot_z(angle),
            translation: [10.0, 20.0, 30.0],
        };
        let hom = pose_to_hom_mat(&pose);

        // The 2D transform should use the top-left 2x2 of R and (tx, ty)
        let p = Point2D::new(1.0, 0.0);
        let q = hom.transform_point(&p);

        let c = angle.cos();
        let s = angle.sin();
        let expected_x = c * 1.0 + 10.0;
        let expected_y = s * 1.0 + 20.0;
        assert!(
            (q.x - expected_x).abs() < EPS,
            "x: {} vs {}",
            q.x,
            expected_x
        );
        assert!(
            (q.y - expected_y).abs() < EPS,
            "y: {} vs {}",
            q.y,
            expected_y
        );
    }

    #[test]
    fn test_hand_eye_enum_serde() {
        // HandEyeMethod
        let methods = [
            HandEyeMethod::Tsai,
            HandEyeMethod::Park,
            HandEyeMethod::Horaud,
            HandEyeMethod::Daniilidis,
        ];
        for m in &methods {
            let json = serde_json::to_string(m).unwrap();
            let deser: HandEyeMethod = serde_json::from_str(&json).unwrap();
            // Check round-trip by re-serializing
            assert_eq!(json, serde_json::to_string(&deser).unwrap());
        }

        // HandEyeSetup
        let setups = [HandEyeSetup::EyeInHand, HandEyeSetup::EyeToHand];
        for s in &setups {
            let json = serde_json::to_string(s).unwrap();
            let deser: HandEyeSetup = serde_json::from_str(&json).unwrap();
            assert_eq!(json, serde_json::to_string(&deser).unwrap());
        }
    }

    #[test]
    fn test_hand_eye_result_serde() {
        let result = HandEyeResult {
            transform: CameraPose {
                rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                translation: [10.0, 20.0, 30.0],
            },
            residual_rotation: 0.001,
            residual_translation: 0.5,
        };
        let json = serde_json::to_string(&result).unwrap();
        let deser: HandEyeResult = serde_json::from_str(&json).unwrap();
        assert!((deser.residual_rotation - 0.001).abs() < 1e-10);
        assert!((deser.residual_translation - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_hand_eye_input_validation() {
        let poses_2 = vec![identity_pose(), identity_pose()];
        let poses_3 = vec![identity_pose(), identity_pose(), identity_pose()];

        // Mismatched lengths
        let err = hand_eye_calibration(
            &poses_2,
            &poses_3,
            HandEyeSetup::EyeInHand,
            HandEyeMethod::Tsai,
        );
        assert!(err.is_err());

        // Fewer than 3
        let err = hand_eye_calibration(
            &poses_2,
            &poses_2,
            HandEyeSetup::EyeInHand,
            HandEyeMethod::Tsai,
        );
        assert!(err.is_err());
    }

    #[test]
    fn test_hand_eye_synthetic_eye_in_hand() {
        // Create a synthetic scenario where we know the ground truth X.
        // For eye-in-hand: camera_pose[i] = X^{-1} * robot_pose[i]^{-1} * robot_pose[0] * X * camera_pose[0]
        // More simply: we generate robot poses and derive camera poses from AX = XB.

        // Known hand-eye transform X (cam2gripper)
        let x_true = CameraPose {
            rotation: rot_z(0.3),
            translation: [50.0, 30.0, 10.0],
        };

        // Generate several distinct robot poses (gripper2base)
        let robot_poses: Vec<CameraPose> = vec![
            CameraPose {
                rotation: rot_z(0.0),
                translation: [100.0, 0.0, 500.0],
            },
            CameraPose {
                rotation: rot_z(0.3),
                translation: [150.0, 50.0, 480.0],
            },
            CameraPose {
                rotation: rot_z(-0.2),
                translation: [80.0, -30.0, 520.0],
            },
            CameraPose {
                rotation: rot_x(0.15),
                translation: [120.0, 20.0, 490.0],
            },
            CameraPose {
                rotation: rot_y(0.25),
                translation: [90.0, 40.0, 510.0],
            },
        ];

        // For eye-in-hand, the calibration board is fixed in the world.
        // board_pose_in_world is constant.
        // camera_pose[i] = target2cam = inv(cam2world) where cam2world = robot_poses[i] * X
        // So target2cam[i] = inv(robot_poses[i] * X) * board_in_world
        //
        // For the AX=XB formulation, we need target2cam poses that are consistent.
        // Let's define a fixed board pose in world:
        let board_in_world = CameraPose {
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [200.0, 100.0, 0.0],
        };

        // camera_poses[i] = inv(robot_poses[i] * X) * board_in_world
        let camera_poses: Vec<CameraPose> = robot_poses
            .iter()
            .map(|rp| {
                let cam_in_world = compose_poses(rp, &x_true);
                compose_poses(&invert_pose(&cam_in_world), &board_in_world)
            })
            .collect();

        let result = hand_eye_calibration(
            &robot_poses,
            &camera_poses,
            HandEyeSetup::EyeInHand,
            HandEyeMethod::Tsai,
        )
        .expect("hand_eye_calibration should succeed");

        // The recovered transform should be close to x_true.
        // Allow tolerance since numerical methods have some error.
        let tol_rot = 0.05; // radians (~3 degrees)
        let tol_trans = 5.0; // mm

        // Check rotation similarity via angle between x_true and result
        let diff = compose_poses(&invert_pose(&x_true), &result.transform);
        let trace = diff.rotation[0] + diff.rotation[4] + diff.rotation[8];
        let angle = (((trace - 1.0) / 2.0).clamp(-1.0, 1.0)).acos();
        assert!(
            angle < tol_rot,
            "Rotation error {} rad exceeds tolerance {} rad",
            angle,
            tol_rot
        );

        // Check translation
        let dt = [
            result.transform.translation[0] - x_true.translation[0],
            result.transform.translation[1] - x_true.translation[1],
            result.transform.translation[2] - x_true.translation[2],
        ];
        let trans_err = (dt[0] * dt[0] + dt[1] * dt[1] + dt[2] * dt[2]).sqrt();
        assert!(
            trans_err < tol_trans,
            "Translation error {} mm exceeds tolerance {} mm",
            trans_err,
            tol_trans
        );
    }

    #[test]
    fn test_stereo_calibration_result_construction() {
        let cam = CameraParameters {
            fx: 1000.0,
            fy: 1000.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
            image_width: 640,
            image_height: 480,
        };

        let result = StereoCalibrationResult {
            camera1: cam.clone(),
            camera2: cam.clone(),
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [100.0, 0.0, 0.0],
            essential_matrix: [0.0; 9],
            fundamental_matrix: [0.0; 9],
            reprojection_error: 0.5,
        };

        assert_eq!(result.camera1.fx, 1000.0);
        assert_eq!(result.translation[0], 100.0);
        assert!(result.reprojection_error < 1.0);
    }

    #[test]
    fn test_stereo_calibration_result_serialization() {
        let cam = CameraParameters {
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.1,
            k2: -0.05,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
            image_width: 640,
            image_height: 480,
        };

        let result = StereoCalibrationResult {
            camera1: cam.clone(),
            camera2: cam,
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [120.0, 0.0, 0.0],
            essential_matrix: [0.0; 9],
            fundamental_matrix: [0.0; 9],
            reprojection_error: 0.3,
        };

        let json = serde_json::to_string(&result).unwrap();
        let deserialized: StereoCalibrationResult = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.camera1.fx, 500.0);
        assert_eq!(deserialized.translation[0], 120.0);
    }
}
