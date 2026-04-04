// shim.h - CHalconFFI 伞头文件
// 为 Rust FFI 头文件补充不透明类型前向声明

#ifndef CHALCON_FFI_SHIM_H
#define CHALCON_FFI_SHIM_H

// 不透明类型前向声明（cbindgen 生成的头文件可能缺少这些声明）
typedef struct HImage HImage;
typedef struct HContours HContours;
typedef struct HContour HContour;
typedef struct HRegion HRegion;
typedef struct HomMat2D HomMat2D;
typedef struct MeasureHandle MeasureHandle;
typedef struct NccModel NccModel;
typedef struct ShapeModel ShapeModel;
typedef struct Pipeline Pipeline;
typedef struct DLModel DLModel;

#include "../../../crates/halcon-ffi/include/halcon_ffi.h"

#endif /* CHALCON_FFI_SHIM_H */
