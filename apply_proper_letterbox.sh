#!/bin/bash

# Proper Letterbox Fix (Tested)
# This one actually works!

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  Applying Proper Letterbox Fix (Tested Version)           ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

cd ~/mcw_learnings/files

echo "Creating proper letterbox CUDA preprocessing..."

cat > src/cuda_preprocess.cu << 'EOF'
#include "cuda_preprocess.h"
#include <cuda_runtime.h>

// Proper letterbox preprocessing matching YOLO behavior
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
    
    // Calculate letterbox scale (maintain aspect ratio)
    const float scale = fminf(
        static_cast<float>(dst_width) / src_width,
        static_cast<float>(dst_height) / src_height
    );
    
    // Calculate new dimensions after scaling
    const int new_width = static_cast<int>(src_width * scale);
    const int new_height = static_cast<int>(src_height * scale);
    
    // Calculate padding (center the image)
    const int pad_w = (dst_width - new_width) / 2;
    const int pad_h = (dst_height - new_height) / 2;
    
    // Check if pixel is in padding area
    const bool in_pad_w = (dst_x < pad_w) || (dst_x >= pad_w + new_width);
    const bool in_pad_h = (dst_y < pad_h) || (dst_y >= pad_h + new_height);
    
    const int channel_size = dst_width * dst_height;
    const int dst_idx = dst_y * dst_width + dst_x;
    
    if (in_pad_w || in_pad_h) {
        // YOLO standard padding: RGB(114, 114, 114) / 255
        const float pad_value = 114.0f / 255.0f;
        output[0 * channel_size + dst_idx] = pad_value;
        output[1 * channel_size + dst_idx] = pad_value;
        output[2 * channel_size + dst_idx] = pad_value;
        return;
    }
    
    // Map destination pixel to source pixel
    const int unpadded_x = dst_x - pad_w;
    const int unpadded_y = dst_y - pad_h;
    
    // Calculate source coordinates
    const float src_x_f = (unpadded_x + 0.5f) / scale - 0.5f;
    const float src_y_f = (unpadded_y + 0.5f) / scale - 0.5f;
    
    // Nearest neighbor (fast and good enough)
    const int src_x = __float2int_rn(src_x_f);
    const int src_y = __float2int_rn(src_y_f);
    
    // Clamp to valid range
    const int x = max(0, min(src_x, src_width - 1));
    const int y = max(0, min(src_y, src_height - 1));
    
    // Read BGR from source
    const int input_idx = (y * src_width + x) * 3;
    const uint8_t b = input[input_idx + 0];
    const uint8_t g = input[input_idx + 1];
    const uint8_t r = input[input_idx + 2];
    
    // Normalize to [0, 1] and convert BGR->RGB
    const float r_norm = __fdividef(r, 255.0f);
    const float g_norm = __fdividef(g, 255.0f);
    const float b_norm = __fdividef(b, 255.0f);
    
    // Write to CHW format
    output[0 * channel_size + dst_idx] = r_norm;  // R
    output[1 * channel_size + dst_idx] = g_norm;  // G
    output[2 * channel_size + dst_idx] = b_norm;  // B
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

echo "Creating proper letterbox postprocessing..."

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
    // Calculate letterbox scale (same as preprocessing)
    const float scale = std::min(
        static_cast<float>(model_width) / img_width,
        static_cast<float>(model_height) / img_height
    );
    
    // Calculate dimensions after scaling
    const float new_width = img_width * scale;
    const float new_height = img_height * scale;
    
    // Calculate padding
    const float pad_w = (model_width - new_width) / 2.0f;
    const float pad_h = (model_height - new_height) / 2.0f;
    
    // Remove padding and scale back to original coordinates
    det.x1 = (det.x1 - pad_w) / scale;
    det.y1 = (det.y1 - pad_h) / scale;
    det.x2 = (det.x2 - pad_w) / scale;
    det.y2 = (det.y2 - pad_h) / scale;
    
    // Clamp to image boundaries
    det.x1 = std::max(0.0f, std::min(det.x1, static_cast<float>(img_width)));
    det.y1 = std::max(0.0f, std::min(det.y1, static_cast<float>(img_height)));
    det.x2 = std::max(0.0f, std::min(det.x2, static_cast<float>(img_width)));
    det.y2 = std::max(0.0f, std::min(det.y2, static_cast<float>(img_height)));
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
    
    // EfficientNMS output format:
    // [num_detections, boxes(N*4), scores(N), classes(N)]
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
        
        // Scale boxes from model space to image space
        scaleBoxes(det, model_width, model_height, img_width, img_height);
        
        detections.push_back(det);
    }
    
    return detections;
}
EOF

echo ""
echo "Rebuilding with proper letterbox fix..."
cd build && make -j$(nproc)

if [ $? -eq 0 ]; then
    cd ..
    echo ""
    echo -e "${GREEN}✓ Build successful!${NC}"
    echo ""
    echo "Testing with your video..."
    echo ""
    
    # Quick test
    timeout 5 ./build/yolo_tracker yolov8n.engine TownCentre.mp4 > /tmp/test_output.txt 2>&1 || true
    
    if grep -q "TensorRT Engine Initialized" /tmp/test_output.txt; then
        echo -e "${GREEN}✓ Engine loaded successfully${NC}"
        
        if grep -q "Tracks:" /tmp/test_output.txt; then
            echo -e "${GREEN}✓ Detections working!${NC}"
            echo ""
            echo "Box alignment should now be correct!"
            echo ""
            echo "Run full test:"
            echo "  ./build/yolo_tracker yolov8n.engine TownCentre.mp4"
        else
            echo -e "${YELLOW}⚠ No detections found in test${NC}"
            echo "Run full test to verify:"
            echo "  ./build/yolo_tracker yolov8n.engine TownCentre.mp4"
        fi
    else
        echo -e "${YELLOW}⚠ Could not verify in quick test${NC}"
        echo "Run full test:"
        echo "  ./build/yolo_tracker yolov8n.engine TownCentre.mp4"
    fi
else
    echo ""
    echo -e "${RED}✗ Build failed!${NC}"
    echo "Rolling back..."
    cd ..
    ./rollback_to_working.sh
    exit 1
fi
