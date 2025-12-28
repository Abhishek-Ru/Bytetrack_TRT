#ifndef YOLO_POSTPROCESS_H
#define YOLO_POSTPROCESS_H

#include "common_types.h"
#include <vector>

namespace yolo_trt {

class YOLOPostProcessor {
public:
    explicit YOLOPostProcessor(const PipelineConfig& config);
    ~YOLOPostProcessor() = default;

    // Process raw TensorRT output into detections
    // Assumes EfficientNMS plugin output format:
    // [num_detections, boxes(4), scores, class_ids]
    std::vector<Detection> process(
        const float* output,     // Host pointer to TensorRT output
        int num_detections,      // Number of detected objects
        int original_width,      // Original image width (for scaling)
        int original_height      // Original image height (for scaling)
    );

private:
    PipelineConfig config_;
    
    // Scale boxes from model input size to original image size
    void scaleBoxes(
        Detection& det,
        int model_width,
        int model_height,
        int img_width,
        int img_height
    );
};

} // namespace yolo_trt

#endif // YOLO_POSTPROCESS_H
