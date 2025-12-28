#include "trt_engine.h"
#include <fstream>
#include <iostream>
#include <NvOnnxParser.h>

namespace yolo_trt {

// TensorRT logger
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // Only log warnings and errors in production
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << std::endl;
        }
    }
} gLogger;

TRTEngine::TRTEngine(const std::string& engine_path)
    : engine_path_(engine_path)
    , input_width_(0)
    , input_height_(0)
    , input_channels_(3)
    , input_size_(0)
    , output_size_(0)
    , input_index_(-1)
    , output_index_(-1) {
}

TRTEngine::~TRTEngine() {
    // Modern TensorRT API (8.5+) uses delete instead of destroy()
    if (context_) {
        delete context_;
        context_ = nullptr;
    }
    if (engine_) {
        delete engine_;
        engine_ = nullptr;
    }
    if (runtime_) {
        delete runtime_;
        runtime_ = nullptr;
    }
}

bool TRTEngine::loadEngine() {
    std::ifstream file(engine_path_, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Failed to open engine file: " << engine_path_ << std::endl;
        return false;
    }

    // Get file size
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    // Read engine data
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    // Deserialize engine
    runtime_ = nvinfer1::createInferRuntime(gLogger);
    if (!runtime_) {
        std::cerr << "Failed to create TensorRT runtime" << std::endl;
        return false;
    }

    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), size);
    if (!engine_) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }

    return true;
}

bool TRTEngine::initialize() {
    if (!loadEngine()) {
        return false;
    }

    // Create execution context
    context_ = engine_->createExecutionContext();
    if (!context_) {
        std::cerr << "Failed to create execution context" << std::endl;
        return false;
    }

    // Get input/output tensor information
    const int num_bindings = engine_->getNbIOTensors();
    
    for (int i = 0; i < num_bindings; ++i) {
        const char* tensor_name = engine_->getIOTensorName(i);
        nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(tensor_name);
        nvinfer1::Dims dims = engine_->getTensorShape(tensor_name);
        
        size_t tensor_size = 1;
        for (int d = 0; d < dims.nbDims; ++d) {
            tensor_size *= dims.d[d];
        }
        
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_index_ = i;
            input_height_ = dims.d[2];  // CHW format
            input_width_ = dims.d[3];
            input_channels_ = dims.d[1];
            input_size_ = tensor_size * sizeof(float);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            output_index_ = i;
            output_size_ = tensor_size * sizeof(float);
        }
    }

    if (input_index_ == -1 || output_index_ == -1) {
        std::cerr << "Failed to find input/output tensors" << std::endl;
        return false;
    }

    std::cout << "TensorRT Engine Initialized:" << std::endl;
    std::cout << "  Input: " << input_width_ << "x" << input_height_ 
              << "x" << input_channels_ << std::endl;
    std::cout << "  Output size: " << output_size_ << " bytes" << std::endl;

    return true;
}

bool TRTEngine::infer(void* input_device, void* output_device, cudaStream_t stream) {
    // Set tensor addresses
    const char* input_name = engine_->getIOTensorName(input_index_);
    const char* output_name = engine_->getIOTensorName(output_index_);
    
    if (!context_->setTensorAddress(input_name, input_device)) {
        std::cerr << "Failed to set input tensor address" << std::endl;
        return false;
    }
    
    if (!context_->setTensorAddress(output_name, output_device)) {
        std::cerr << "Failed to set output tensor address" << std::endl;
        return false;
    }

    // Execute inference (asynchronous)
    if (!context_->enqueueV3(stream)) {
        std::cerr << "Failed to enqueue inference" << std::endl;
        return false;
    }

    return true;
}

} // namespace yolo_trt
