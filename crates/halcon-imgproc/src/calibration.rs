//! Camera calibration module
//!
//! Provides camera calibration using checkerboard or circle grid patterns,
//! lens distortion correction, and coordinate transformations between
//! image and world coordinate systems.

use halcon_core::{HImage, HResult, HalconError, Point2D};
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
}
