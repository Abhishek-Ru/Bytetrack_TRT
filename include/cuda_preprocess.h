#ifndef CUDA_PREPROCESS_H
#define CUDA_PREPROCESS_H

#include <cuda_runtime.h>
#include <cstdint>

namespace yolo_trt {

// GPU preprocessing kernel
// Performs: BGR->RGB, HWC->CHW, resize, normalize in a single kernel
// Input: raw BGR image (uint8_t)
// Output: normalized CHW tensor (float)
void launchPreprocessKernel(
    const uint8_t* input,      // Device pointer to input image (BGR, HWC)
    float* output,              // Device pointer to output tensor (RGB, CHW)
    int src_width,              // Source image width
    int src_height,             // Source image height
    int dst_width,              // Destination width (model input)
    int dst_height,             // Destination height (model input)
    cudaStream_t stream         // CUDA stream for async execution
);

} // namespace yolo_trt

#endif // CUDA_PREPROCESS_H
