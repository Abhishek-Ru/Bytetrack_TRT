#!/bin/bash

# Quick Rollback - Revert to Simple Scaling (Working Version)

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${YELLOW}║  Rolling Back to Simple Scaling (Original)                ║${NC}"
echo -e "${YELLOW}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

cd ~/mcw_learnings/files

echo "Reverting to original preprocessing (simple resize)..."

cat > src/cuda_preprocess.cu << 'EOF'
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
EOF

echo "Reverting postprocessing to simple scaling..."

cat > src/yolo_postprocess.cpp << 'EOF'
#include "yolo_postprocess.h"
#include <algorithm>
#include <cmath>

void YOLOPostProcessor::scaleBoxes(
    Detection& det,
    int model_width,
    int model_height,
    int img_width,
    int img_height
) {
    // Simple scaling (no letterbox compensation)
    const float scale_x = static_cast<float>(img_width) / model_width;
    const float scale_y = static_cast<float>(img_height) / model_height;
    
    det.x1 *= scale_x;
    det.x2 *= scale_x;
    det.y1 *= scale_y;
    det.y2 *= scale_y;
    
    // Clamp
    det.x1 = std::max(0.0f, std::min(det.x1, static_cast<float>(img_width - 1)));
    det.x2 = std::max(0.0f, std::min(det.x2, static_cast<float>(img_width - 1)));
    det.y1 = std::max(0.0f, std::min(det.y1, static_cast<float>(img_height - 1)));
    det.y2 = std::max(0.0f, std::min(det.y2, static_cast<float>(img_height - 1)));
}

std::vector<Detection> YOLOPostProcessor::decode(
    const float* output,
    int num_detections,
    float conf_threshold,
    int model_width,
    int model_height,
    int img_width,
    int img_height
) {
    std::vector<Detection> detections;
    detections.reserve(num_detections);
    
    const float* boxes = output + 1;
    const float* scores = output + 1 + num_detections * 4;
    const float* classes = output + 1 + num_detections * 5;
    
    for (int i = 0; i < num_detections; i++) {
        const float score = scores[i];
        
        if (score < conf_threshold) {
            continue;
        }
        
        Detection det;
        det.x1 = boxes[i * 4 + 0];
        det.y1 = boxes[i * 4 + 1];
        det.x2 = boxes[i * 4 + 2];
        det.y2 = boxes[i * 4 + 3];
        det.confidence = score;
        det.class_id = static_cast<int>(classes[i]);
        
        scaleBoxes(det, model_width, model_height, img_width, img_height);
        
        detections.push_back(det);
    }
    
    return detections;
}
EOF

echo ""
echo "Rebuilding..."
cd build && make -j$(nproc)

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}✓ Rollback successful!${NC}"
    echo ""
    echo "Back to working state (detections visible)"
    echo "Note: Boxes may be slightly misaligned (original issue)"
    echo ""
    echo "Test:"
    echo "  ./build/yolo_tracker yolov8n.engine TownCentre.mp4"
else
    echo ""
    echo -e "${RED}✗ Build failed!${NC}"
    exit 1
fi
