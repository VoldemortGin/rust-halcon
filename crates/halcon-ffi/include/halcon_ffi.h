/* 自动生成的 C 头文件 — 请勿手动修改 */
/* 由 cbindgen 从 halcon-ffi/src/ 生成 */

#ifndef HALCON_FFI_H
#define HALCON_FFI_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/**
 * 获取最近一次错误信息。返回 null 表示无错误。
 * 返回的字符串指针在下次调用任何 halcon_ 函数前有效。
 */
const char *halcon_last_error(void);

/**
 * 从文件路径读取图像
 */
HImage *halcon_image_read(const char *path);

/**
 * 将图像写入文件
 */
int32_t halcon_image_write(const HImage *image, const char *path);

/**
 * 从原始像素数据创建图像（拷贝数据）
 */
HImage *halcon_image_create(const uint8_t *data,
                            uint32_t width,
                            uint32_t height,
                            uint32_t stride,
                            uint32_t format);

/**
 * 创建空白图像
 */
HImage *halcon_image_zeros(uint32_t width, uint32_t height, uint32_t format);

/**
 * 释放图像
 */
void halcon_image_free(HImage *image);

/**
 * 获取图像数据指针（零拷贝读取）
 */
const uint8_t *halcon_image_data_ptr(const HImage *image);

/**
 * 获取图像数据长度
 */
uintptr_t halcon_image_data_len(const HImage *image);

uint32_t halcon_image_width(const HImage *image);

uint32_t halcon_image_height(const HImage *image);

uint32_t halcon_image_stride(const HImage *image);

uint32_t halcon_image_format(const HImage *image);

/**
 * 裁剪图像
 */
HImage *halcon_image_crop(const HImage *image, uint32_t x, uint32_t y, uint32_t w, uint32_t h);

/**
 * 高斯模糊
 */
HImage *halcon_gaussian_blur(const HImage *image, int32_t ksize, double sigma);

/**
 * 中值滤波
 */
HImage *halcon_median_blur(const HImage *image, int32_t ksize);

/**
 * 均值滤波
 */
HImage *halcon_mean_blur(const HImage *image, int32_t ksize);

/**
 * 双边滤波
 */
HImage *halcon_bilateral_filter(const HImage *image,
                                int32_t d,
                                double sigma_color,
                                double sigma_space);

/**
 * 全局阈值二值化
 */
HImage *halcon_threshold(const HImage *image, uint8_t low, uint8_t high);

/**
 * Otsu 自动阈值二值化
 *
 * 自动计算最佳阈值，返回二值图像。
 * 如果 `out_threshold` 非空，将计算得到的阈值写入该指针。
 */
HImage *halcon_otsu_threshold(const HImage *image, double *out_threshold);

/**
 * 自适应阈值二值化
 *
 * - `use_gaussian`: 非零使用高斯加权均值，0 使用简单均值
 */
HImage *halcon_adaptive_threshold(const HImage *image,
                                  int32_t block_size,
                                  double constant,
                                  int32_t use_gaussian);

/**
 * Canny 边缘检测
 */
HImage *halcon_canny(const HImage *image,
                     double threshold1,
                     double threshold2,
                     int32_t aperture_size);

/**
 * Sobel 边缘检测
 */
HImage *halcon_sobel(const HImage *image, int32_t dx, int32_t dy, int32_t ksize);

/**
 * Laplacian 边缘检测
 */
HImage *halcon_laplacian(const HImage *image, int32_t ksize);

/**
 * 膨胀
 */
HImage *halcon_dilate(const HImage *image, int32_t ksize, int32_t iterations);

/**
 * 腐蚀
 */
HImage *halcon_erode(const HImage *image, int32_t ksize, int32_t iterations);

/**
 * 开运算（先腐蚀后膨胀，去除小亮点）
 */
HImage *halcon_opening(const HImage *image, int32_t ksize, uint32_t shape);

/**
 * 闭运算（先膨胀后腐蚀，填充小暗洞）
 */
HImage *halcon_closing(const HImage *image, int32_t ksize, uint32_t shape);

/**
 * 顶帽变换（提取比邻域亮的区域）
 */
HImage *halcon_top_hat(const HImage *image, int32_t ksize, uint32_t shape);

/**
 * 黑帽变换（提取比邻域暗的区域）
 */
HImage *halcon_black_hat(const HImage *image, int32_t ksize, uint32_t shape);

/**
 * RGB 转灰度
 */
HImage *halcon_rgb_to_gray(const HImage *image);

/**
 * 灰度转 RGB
 */
HImage *halcon_gray_to_rgb(const HImage *image);

/**
 * 直方图均衡化
 */
HImage *halcon_equalize_hist(const HImage *image);

/**
 * 从二值图像中查找轮廓
 *
 * mode: 0=External, 1=List, 2=CComp, 3=Tree
 */
HContours *halcon_find_contours(const HImage *image, uint32_t mode);

/**
 * 释放轮廓集合
 */
void halcon_contours_free(HContours *contours);

/**
 * 获取轮廓数量
 */
uint32_t halcon_contours_count(const HContours *contours);

/**
 * 获取指定索引的轮廓（借用指针，不需要释放）
 */
const HContour *halcon_contours_get(const HContours *contours, uint32_t index);

/**
 * 获取轮廓的点数
 */
uint32_t halcon_contour_points_count(const HContour *contour);

/**
 * 计算轮廓面积
 */
double halcon_contour_area(const HContour *contour);

/**
 * 计算轮廓周长
 */
double halcon_contour_perimeter(const HContour *contour);

/**
 * 计算轮廓圆度
 */
double halcon_contour_circularity(const HContour *contour);

/**
 * 获取轮廓外接矩形
 *
 * 成功返回 0，失败（空轮廓或空指针）返回 -1。
 */
int32_t halcon_contour_bounding_box(const HContour *contour,
                                    double *x,
                                    double *y,
                                    double *w,
                                    double *h);

/**
 * 获取轮廓质心
 *
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_contour_centroid(const HContour *contour, double *cx, double *cy);

/**
 * 通过阈值直接生成区域（不经过中间二值图像）
 */
HRegion *halcon_threshold_to_region(const HImage *image, uint8_t low, uint8_t high);

/**
 * 释放区域
 */
void halcon_region_free(HRegion *region);

/**
 * 获取区域面积（像素数）
 */
uint64_t halcon_region_area(const HRegion *region);

/**
 * 获取区域外接矩形
 *
 * 成功返回 0，失败（空区域或空指针）返回 -1。
 */
int32_t halcon_region_bounding_box(const HRegion *region,
                                   uint32_t *row1,
                                   uint32_t *col1,
                                   uint32_t *row2,
                                   uint32_t *col2);

/**
 * 获取区域质心
 *
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_region_centroid(const HRegion *region, double *row, double *col);

/**
 * 连通域分析
 *
 * 返回一个指向 HRegion* 数组的指针，`count` 被写入元素个数。
 * 调用方必须用 `halcon_regions_free` 释放返回的数组。
 */
HRegion **halcon_connection(const HRegion *region, uint32_t *count);

/**
 * 释放由 halcon_connection / halcon_select_shape 返回的区域数组
 */
void halcon_regions_free(HRegion **regions, uint32_t count);

/**
 * 区域周长
 */
double halcon_region_perimeter(const HRegion *region);

/**
 * 区域紧凑度
 */
double halcon_region_compactness(const HRegion *region);

/**
 * 区域圆度
 */
double halcon_region_circularity(const HRegion *region);

/**
 * 区域矩形度
 */
double halcon_region_rectangularity(const HRegion *region);

/**
 * 区域主轴方向角（弧度）
 */
double halcon_region_orientation(const HRegion *region);

/**
 * 区域纵横比
 */
double halcon_region_aspect_ratio(const HRegion *region);

/**
 * 按形状特征筛选区域
 *
 * `regions` 是 HRegion* 指针数组，`count` 为输入元素数。
 * 返回新的 HRegion* 数组，`out_count` 被写入结果数。
 * 用 `halcon_regions_free` 释放结果。
 */
HRegion **halcon_select_shape(const HRegion *const *regions,
                              uint32_t count,
                              uint32_t feature,
                              double min,
                              double max,
                              uint32_t *out_count);

/**
 * 将图像限制在区域内（区域外像素设为 0）
 */
HImage *halcon_reduce_domain(const HImage *image, const HRegion *region);

/**
 * 逐像素饱和加法
 */
HImage *halcon_add_image(const HImage *a, const HImage *b);

/**
 * 逐像素饱和减法
 */
HImage *halcon_sub_image(const HImage *a, const HImage *b);

/**
 * 逐像素乘法
 */
HImage *halcon_mult_image(const HImage *a, const HImage *b, double scale);

/**
 * 逐像素绝对差
 */
HImage *halcon_abs_diff_image(const HImage *a, const HImage *b);

/**
 * 逐像素取最大值
 */
HImage *halcon_max_image(const HImage *a, const HImage *b);

/**
 * 逐像素取最小值
 */
HImage *halcon_min_image(const HImage *a, const HImage *b);

/**
 * 线性缩放
 */
HImage *halcon_scale_image(const HImage *image, double factor, double offset);

/**
 * 像素反转
 */
HImage *halcon_invert_image(const HImage *image);

/**
 * 逐像素按位与 (仅 Mono8)
 */
HImage *halcon_and_image(const HImage *a, const HImage *b);

/**
 * 逐像素按位或 (仅 Mono8)
 */
HImage *halcon_or_image(const HImage *a, const HImage *b);

/**
 * 逐像素按位异或 (仅 Mono8)
 */
HImage *halcon_xor_image(const HImage *a, const HImage *b);

/**
 * 计算区域内的灰度直方图（256 bins，仅 Mono8）
 *
 * 返回指向 u32[count] 数组的指针。`count` 被写入元素个数（通常 256）。
 * 调用方必须用 `halcon_histo_free` 释放返回的数组。
 * `region` 可以为 null，此时计算全图直方图。
 */
uint32_t *halcon_gray_histo(const HImage *image, const HRegion *region, uint32_t *count);

/**
 * 释放由 halcon_gray_histo 返回的直方图数组
 */
void halcon_histo_free(uint32_t *histo);

/**
 * 计算区域内灰度值的最值
 *
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_min_max_gray(const HImage *image,
                            const HRegion *region,
                            double *min_out,
                            double *max_out);

/**
 * 计算区域内灰度均值
 *
 * 失败时返回 NaN。
 */
double halcon_mean_gray(const HImage *image, const HRegion *region);

/**
 * 计算区域内灰度均值和标准差
 *
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_intensity(const HImage *image,
                         const HRegion *region,
                         double *mean_out,
                         double *dev_out);

/**
 * 创建单位变换矩阵
 */
HomMat2D *halcon_hom_mat2d_identity(void);

/**
 * 创建平移变换矩阵
 */
HomMat2D *halcon_hom_mat2d_translate(double tx, double ty);

/**
 * 创建旋转变换矩阵
 */
HomMat2D *halcon_hom_mat2d_rotate(double angle, double cx, double cy);

/**
 * 创建缩放变换矩阵
 */
HomMat2D *halcon_hom_mat2d_scale(double sx, double sy, double cx, double cy);

/**
 * 矩阵复合：返回 a * b
 */
HomMat2D *halcon_hom_mat2d_compose(const HomMat2D *a, const HomMat2D *b);

/**
 * 释放 HomMat2D
 */
void halcon_hom_mat2d_free(HomMat2D *mat);

/**
 * 仿射变换图像（输出尺寸与输入相同）
 */
HImage *halcon_affine_trans_image(const HImage *image, const HomMat2D *mat, uint32_t interpolation);

/**
 * 投影变换图像（指定输出尺寸）
 */
HImage *halcon_projective_trans_image(const HImage *image,
                                      const HomMat2D *mat,
                                      uint32_t interpolation,
                                      uint32_t width,
                                      uint32_t height);

/**
 * 创建测量句柄
 */
MeasureHandle *halcon_measure_create(double center_row,
                                     double center_col,
                                     double length1,
                                     double length2,
                                     double angle);

/**
 * 释放测量句柄
 */
void halcon_measure_free(MeasureHandle *handle);

/**
 * 在图像上沿测量方向查找边缘
 *
 * 结果写入预分配的数组中：rows, cols, amplitudes。
 * `max_edges` 为预分配数组的容量。
 * `num_edges` 被写入实际找到的边缘数。
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_measure_pos(const HImage *image,
                           const MeasureHandle *handle,
                           double sigma,
                           double threshold,
                           uint32_t transition,
                           double *rows,
                           double *cols,
                           double *amplitudes,
                           uint32_t max_edges,
                           uint32_t *num_edges);

/**
 * 创建 NCC 模板匹配模型
 */
NccModel *halcon_create_ncc_model(const HImage *template_img,
                                  uint32_t num_levels,
                                  double angle_start,
                                  double angle_extent,
                                  double angle_step);

/**
 * 释放 NCC 模型
 */
void halcon_ncc_model_free(NccModel *model);

/**
 * 在图像中查找 NCC 模板匹配
 *
 * 结果写入预分配的数组中：rows, cols, angles, scores。
 * `max_matches` 为预分配数组的容量。
 * `num_matches` 被写入实际匹配数。
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_find_ncc_model(const NccModel *model,
                              const HImage *image,
                              double min_score,
                              uint32_t max_matches,
                              double *rows,
                              double *cols,
                              double *angles,
                              double *scores,
                              uint32_t *num_matches);

/**
 * 创建形状匹配模型
 */
ShapeModel *halcon_create_shape_model(const HImage *template_img,
                                      uint32_t num_levels,
                                      double angle_start,
                                      double angle_extent,
                                      double angle_step,
                                      double scale_min,
                                      double scale_max,
                                      double scale_step,
                                      double min_contrast);

/**
 * 释放形状模型
 */
void halcon_shape_model_free(ShapeModel *model);

/**
 * 在图像中查找形状匹配
 *
 * 结果写入预分配的数组中：rows, cols, angles, scales, scores。
 * `max_matches` 为预分配数组的容量。
 * `num_matches` 被写入实际匹配数。
 * 成功返回 0，失败返回 -1。
 */
int32_t halcon_find_shape_model(const ShapeModel *model,
                                const HImage *image,
                                double min_score,
                                uint32_t max_matches,
                                double *rows,
                                double *cols,
                                double *angles,
                                double *scales,
                                double *scores,
                                uint32_t *num_matches);

/**
 * 从 JSON 字符串创建 Pipeline
 */
Pipeline *halcon_pipeline_from_json(const char *json);

/**
 * 释放 Pipeline
 */
void halcon_pipeline_free(Pipeline *pipeline);

/**
 * 将 Pipeline 序列化为 JSON 字符串
 *
 * 返回的字符串必须用 `halcon_string_free` 释放。
 */
char *halcon_pipeline_to_json(const Pipeline *pipeline);

/**
 * 释放由 FFI 函数返回的字符串
 */
void halcon_string_free(char *s);

/**
 * 执行 Pipeline，返回 JSON 格式的结果
 *
 * 输入图像作为 Pipeline 的初始输入。
 * 返回 JSON 字符串，包含每个步骤的输出和执行时间。
 * 返回的字符串必须用 `halcon_string_free` 释放。
 */
char *halcon_pipeline_execute(const Pipeline *pipeline, const HImage *input);

/**
 * Load a deep learning model from the given path.
 *
 * `model_type`: 0=Classification, 1=ObjectDetection, 2=SemanticSegmentation,
 *               3=InstanceSegmentation, 4=AnomalyDetection, 5=OCRDetection, 6=OCRRecognition
 *
 * `execution_provider`: 0=CPU, 1=CUDA(device 0), 2=CoreML(Neural Engine), 3=Auto
 *
 * Returns an opaque `DLModel` pointer. Must be freed with `halcon_dl_model_free`.
 */
DLModel *halcon_dl_model_load(const char *path,
                              uint32_t model_type,
                              uint32_t execution_provider,
                              uint32_t input_width,
                              uint32_t input_height);

/**
 * Free a `DLModel`.
 */
void halcon_dl_model_free(DLModel *model);

/**
 * Set class names on a loaded model.
 *
 * `names` is an array of `count` C strings.
 */
void halcon_dl_model_set_class_names(DLModel *model, const char *const *names, uint32_t count);

/**
 * Classify an image. Returns a JSON string with results.
 *
 * The caller must free the returned string with `halcon_string_free`.
 */
char *halcon_dl_classify(const DLModel *model, const HImage *image, uint32_t top_k);

/**
 * Detect objects in an image. Returns a JSON string with detections.
 *
 * The caller must free the returned string with `halcon_string_free`.
 */
char *halcon_dl_detect(const DLModel *model,
                       const HImage *image,
                       float conf_threshold,
                       float nms_threshold);

/**
 * Run semantic segmentation. Returns a Mono8 label image.
 *
 * Each pixel value is the class ID (0..num_classes-1).
 * The caller must free the returned image with `halcon_image_free`.
 */
HImage *halcon_dl_segment(const DLModel *model, const HImage *image);

/**
 * Detect anomaly in an image. Returns a JSON string with score and is_anomalous.
 *
 * The caller must free the returned string with `halcon_string_free`.
 */
char *halcon_dl_detect_anomaly(const DLModel *model, const HImage *image, float threshold);

/**
 * Generate an anomaly heatmap image (Rgb24).
 *
 * The caller must free the returned image with `halcon_image_free`.
 */
HImage *halcon_dl_anomaly_heatmap(const DLModel *model, const HImage *image, float threshold);

/**
 * Query available inference backends. Returns a JSON array string.
 *
 * The caller must free the returned string with `halcon_string_free`.
 */
char *halcon_dl_available_backends(void);

#endif  /* HALCON_FFI_H */
