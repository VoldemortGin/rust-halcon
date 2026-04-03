/* 自动生成的 C 头文件 — 请勿手动修改 */
/* 由 cbindgen 从 halcon-ffi/src/lib.rs 生成 */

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
 * 高斯模糊
 */
HImage *halcon_gaussian_blur(const HImage *image, int32_t ksize, double sigma);

/**
 * 中值滤波
 */
HImage *halcon_median_blur(const HImage *image, int32_t ksize);

/**
 * 全局阈值二值化
 */
HImage *halcon_threshold(const HImage *image, uint8_t low, uint8_t high);

/**
 * Canny 边缘检测
 */
HImage *halcon_canny(const HImage *image,
                     double threshold1,
                     double threshold2,
                     int32_t aperture_size);

/**
 * 膨胀
 */
HImage *halcon_dilate(const HImage *image, int32_t ksize, int32_t iterations);

/**
 * 腐蚀
 */
HImage *halcon_erode(const HImage *image, int32_t ksize, int32_t iterations);

/**
 * RGB 转灰度
 */
HImage *halcon_rgb_to_gray(const HImage *image);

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
 * Sobel 边缘检测
 */
HImage *halcon_sobel(const HImage *image, int32_t dx, int32_t dy, int32_t ksize);

/**
 * Laplacian 边缘检测
 */
HImage *halcon_laplacian(const HImage *image, int32_t ksize);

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
 * 灰度转 RGB
 */
HImage *halcon_gray_to_rgb(const HImage *image);

/**
 * 直方图均衡化
 */
HImage *halcon_equalize_hist(const HImage *image);

/**
 * 裁剪图像
 */
HImage *halcon_image_crop(const HImage *image, uint32_t x, uint32_t y, uint32_t w, uint32_t h);

#endif  /* HALCON_FFI_H */
