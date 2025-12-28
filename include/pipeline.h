#ifndef PIPELINE_H
#define PIPELINE_H

#include "common_types.h"
#include "trt_engine.h"
#include "yolo_postprocess.h"
#include "bytetrack.h"
#include <cuda_runtime.h>
#include <memory>
#include <opencv2/opencv.hpp>

namespace yolo_trt {

class TrackingPipeline {
public:
    TrackingPipeline(const std::string& engine_path, const PipelineConfig& config);
    ~TrackingPipeline();

    // Delete copy semantics
    TrackingPipeline(const TrackingPipeline&) = delete;
    TrackingPipeline& operator=(const TrackingPipeline&) = delete;

    // Initialize pipeline (allocate GPU resources)
    bool initialize();

    // Process a single frame
    std::vector<TrackedObject> processFrame(const cv::Mat& frame);

    // Get performance metrics
    double getLastInferenceTime() const { return last_inference_time_ms_; }
    double getLastTrackingTime() const { return last_tracking_time_ms_; }

private:
    PipelineConfig config_;
    
    // Components
    std::unique_ptr<TRTEngine> engine_;
    std::unique_ptr<YOLOPostProcessor> postprocessor_;
    std::unique_ptr<ByteTracker> tracker_;
    
    // CUDA resources
    cudaStream_t stream_;
    
    // GPU memory (persistent, reused across frames)
    uint8_t* input_image_device_;      // Raw input image (BGR)
    float* preprocessed_device_;       // Preprocessed tensor (RGB, normalized)
    float* inference_output_device_;   // Raw TensorRT output
    
    // Host memory (pinned for fast transfer)
    float* inference_output_host_;     // Pinned host buffer for results
    
    // Memory sizes
    size_t input_image_size_;
    size_t preprocessed_size_;
    size_t output_size_;
    
    // Frame dimensions
    int frame_width_;
    int frame_height_;
    
    // Performance tracking
    double last_inference_time_ms_;
    double last_tracking_time_ms_;
    
    // Cleanup resources
    void cleanup();
    
    // Upload frame to GPU
    void uploadFrame(const cv::Mat& frame);
};

} // namespace yolo_trt

#endif // PIPELINE_H
