#include "pipeline.h"
#include "cuda_preprocess.h"
#include <chrono>
#include <iostream>

namespace yolo_trt {

TrackingPipeline::TrackingPipeline(const std::string& engine_path, const PipelineConfig& config)
    : config_(config)
    , stream_(nullptr)
    , input_image_device_(nullptr)
    , preprocessed_device_(nullptr)
    , inference_output_device_(nullptr)
    , inference_output_host_(nullptr)
    , input_image_size_(0)
    , preprocessed_size_(0)
    , output_size_(0)
    , frame_width_(0)
    , frame_height_(0)
    , last_inference_time_ms_(0.0)
    , last_tracking_time_ms_(0.0) {
    
    engine_ = std::make_unique<TRTEngine>(engine_path);
    postprocessor_ = std::make_unique<YOLOPostProcessor>(config);
    tracker_ = std::make_unique<ByteTracker>(config);
}

TrackingPipeline::~TrackingPipeline() {
    cleanup();
}

void TrackingPipeline::cleanup() {
    // Free GPU memory
    if (input_image_device_) cudaFree(input_image_device_);
    if (preprocessed_device_) cudaFree(preprocessed_device_);
    if (inference_output_device_) cudaFree(inference_output_device_);
    
    // Free pinned host memory
    if (inference_output_host_) cudaFreeHost(inference_output_host_);
    
    // Destroy CUDA stream
    if (stream_) cudaStreamDestroy(stream_);
}

bool TrackingPipeline::initialize() {
    // Initialize TensorRT engine
    if (!engine_->initialize()) {
        std::cerr << "Failed to initialize TensorRT engine" << std::endl;
        return false;
    }
    
    // Create CUDA stream for async operations
    cudaError_t err = cudaStreamCreate(&stream_);
    if (err != cudaSuccess) {
        std::cerr << "Failed to create CUDA stream: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Calculate memory sizes
    preprocessed_size_ = engine_->getInputSize();
    output_size_ = engine_->getOutputSize();
    
    // Allocate preprocessed tensor (model input)
    err = cudaMalloc(&preprocessed_device_, preprocessed_size_);
    if (err != cudaSuccess) {
        std::cerr << "Failed to allocate preprocessed buffer: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Allocate inference output buffer
    err = cudaMalloc(&inference_output_device_, output_size_);
    if (err != cudaSuccess) {
        std::cerr << "Failed to allocate output buffer: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // Allocate pinned host memory for fast D2H transfer
    err = cudaMallocHost(&inference_output_host_, output_size_);
    if (err != cudaSuccess) {
        std::cerr << "Failed to allocate pinned host memory: " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    std::cout << "Pipeline initialized successfully" << std::endl;
    std::cout << "  Model input: " << engine_->getInputWidth() << "x" 
              << engine_->getInputHeight() << std::endl;
    std::cout << "  Preprocessed size: " << preprocessed_size_ << " bytes" << std::endl;
    std::cout << "  Output size: " << output_size_ << " bytes" << std::endl;
    
    return true;
}

void TrackingPipeline::uploadFrame(const cv::Mat& frame) {
    // Check if we need to reallocate input buffer
    const size_t required_size = frame.total() * frame.elemSize();
    
    if (frame_width_ != frame.cols || frame_height_ != frame.rows) {
        // Reallocate if frame size changed
        if (input_image_device_) {
            cudaFree(input_image_device_);
        }
        
        cudaError_t err = cudaMalloc(&input_image_device_, required_size);
        if (err != cudaSuccess) {
            std::cerr << "Failed to allocate input buffer: " << cudaGetErrorString(err) << std::endl;
            return;
        }
        
        frame_width_ = frame.cols;
        frame_height_ = frame.rows;
        input_image_size_ = required_size;
    }
    
    // Upload frame to GPU (async)
    cudaMemcpyAsync(input_image_device_, frame.data, required_size,
                    cudaMemcpyHostToDevice, stream_);
}

std::vector<TrackedObject> TrackingPipeline::processFrame(const cv::Mat& frame) {
    // Ensure frame is in BGR format (OpenCV default)
    if (frame.channels() != 3) {
        std::cerr << "Frame must have 3 channels (BGR)" << std::endl;
        return {};
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // ========== PERFORMANCE-CRITICAL PATH START ==========
    
    // Step 1: Upload frame to GPU
    uploadFrame(frame);
    
    // Step 2: Preprocess on GPU (resize, normalize, BGR->RGB, HWC->CHW)
    launchPreprocessKernel(
        input_image_device_,
        preprocessed_device_,
        frame.cols,
        frame.rows,
        engine_->getInputWidth(),
        engine_->getInputHeight(),
        stream_
    );
    
    // Step 3: TensorRT inference (async)
    if (!engine_->infer(preprocessed_device_, inference_output_device_, stream_)) {
        std::cerr << "Inference failed" << std::endl;
        return {};
    }
    
    // Step 4: Copy results back to host (only filtered boxes, not raw features)
    // This is the minimal CPU transfer point
    cudaMemcpyAsync(inference_output_host_, inference_output_device_, output_size_,
                    cudaMemcpyDeviceToHost, stream_);
    
    // Synchronize stream (wait for all GPU operations to complete)
    cudaStreamSynchronize(stream_);
    
    auto inference_end = std::chrono::high_resolution_clock::now();
    last_inference_time_ms_ = std::chrono::duration<double, std::milli>(
        inference_end - start_time).count();
    
    // ========== PERFORMANCE-CRITICAL PATH END ==========
    
    // Step 5: Postprocess (decode boxes, filter by confidence)
    // Extract number of detections from output
    const int num_detections = static_cast<int>(inference_output_host_[0]);
    
    std::vector<Detection> detections = postprocessor_->process(
        inference_output_host_,
        num_detections,
        frame.cols,
        frame.rows
    );
    
    auto tracking_start = std::chrono::high_resolution_clock::now();
    
    // Step 6: ByteTrack (CPU-based, lightweight)
    std::vector<TrackedObject> tracked_objects = tracker_->update(detections);
    
    auto tracking_end = std::chrono::high_resolution_clock::now();
    last_tracking_time_ms_ = std::chrono::duration<double, std::milli>(
        tracking_end - tracking_start).count();
    
    return tracked_objects;
}

} // namespace yolo_trt
