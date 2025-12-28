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
