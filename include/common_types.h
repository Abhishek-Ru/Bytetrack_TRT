#ifndef COMMON_TYPES_H
#define COMMON_TYPES_H

#include <vector>
#include <cstdint>

namespace yolo_trt {

// Detection structure for YOLO output
struct Detection {
    float x1, y1, x2, y2;  // Bounding box coordinates
    float confidence;       // Detection confidence
    int class_id;          // Class ID
};

// Tracked object structure
struct TrackedObject {
    int track_id;          // Persistent track ID
    float x1, y1, x2, y2;  // Bounding box coordinates
    float confidence;       // Detection confidence
    int class_id;          // Class ID
    int age;               // Track age in frames
};

// Pipeline configuration
struct PipelineConfig {
    int input_width = 640;
    int input_height = 640;
    float conf_threshold = 0.25f;
    float iou_threshold = 0.45f;
    int max_detections = 300;
    
    // ByteTrack parameters
    float track_high_thresh = 0.6f;
    float track_low_thresh = 0.1f;
    float match_thresh = 0.8f;
    int track_buffer = 30;
};

} // namespace yolo_trt

#endif // COMMON_TYPES_H
