#ifndef TRT_ENGINE_H
#define TRT_ENGINE_H

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <memory>

namespace yolo_trt {

class TRTEngine {
public:
    explicit TRTEngine(const std::string& engine_path);
    ~TRTEngine();

    // Delete copy semantics (resource management)
    TRTEngine(const TRTEngine&) = delete;
    TRTEngine& operator=(const TRTEngine&) = delete;

    // Initialize engine and allocate resources
    bool initialize();

    // Execute inference (non-blocking)
    bool infer(void* input_device, void* output_device, cudaStream_t stream);

    // Getters
    int getInputWidth() const { return input_width_; }
    int getInputHeight() const { return input_height_; }
    int getInputChannels() const { return input_channels_; }
    size_t getInputSize() const { return input_size_; }
    size_t getOutputSize() const { return output_size_; }
    
private:
    std::string engine_path_;
    
    // TensorRT objects
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
    
    // Tensor dimensions
    int input_width_;
    int input_height_;
    int input_channels_;
    size_t input_size_;
    size_t output_size_;
    
    // Tensor bindings
    int input_index_;
    int output_index_;
    
    // Load engine from file
    bool loadEngine();
};

} // namespace yolo_trt

#endif // TRT_ENGINE_H
