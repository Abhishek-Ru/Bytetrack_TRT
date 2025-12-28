#include "cuda_preprocess.h"
#include <cuda_runtime.h>

// CUDA kernel for preprocessing
// Simple resize + BGR->RGB + normalize + HWC->CHW
__global__ void preprocessKernel(
    const uint8_t* __restrict__ input,
    float* __restrict__ output,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height
) {
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (dst_x >= dst_width || dst_y >= dst_height) {
        return;
    }
    
    // Simple bilinear resize (no letterboxing)
    const float scale_x = static_cast<float>(src_width) / dst_width;
    const float scale_y = static_cast<float>(src_height) / dst_height;
    
    const float src_x_f = (dst_x + 0.5f) * scale_x - 0.5f;
    const float src_y_f = (dst_y + 0.5f) * scale_y - 0.5f;
    
    const int src_x = static_cast<int>(src_x_f);
    const int src_y = static_cast<int>(src_y_f);
    
    const int x = max(0, min(src_x, src_width - 1));
    const int y = max(0, min(src_y, src_height - 1));
    
    // Read BGR pixel
    const int input_idx = (y * src_width + x) * 3;
    const uint8_t b = input[input_idx + 0];
    const uint8_t g = input[input_idx + 1];
    const uint8_t r = input[input_idx + 2];
    
    // Normalize
    const float r_norm = r / 255.0f;
    const float g_norm = g / 255.0f;
    const float b_norm = b / 255.0f;
    
    // Write to CHW format
    const int channel_size = dst_width * dst_height;
    const int dst_idx = dst_y * dst_width + dst_x;
    
    output[0 * channel_size + dst_idx] = r_norm;
    output[1 * channel_size + dst_idx] = g_norm;
    output[2 * channel_size + dst_idx] = b_norm;
}

void launchPreprocessKernel(
    const uint8_t* input,
    float* output,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid(
        (dst_width + block.x - 1) / block.x,
        (dst_height + block.y - 1) / block.y
    );
    
    preprocessKernel<<<grid, block, 0, stream>>>(
        input, output,
        src_width, src_height,
        dst_width, dst_height
    );
}
