# Architecture Documentation

## System Design Philosophy

This implementation follows three core principles:

1. **Vendor-Specific Optimization**: Leverage NVIDIA hardware capabilities directly
2. **Zero-Copy Design**: Minimize data movement between CPU and GPU
3. **Resource Reuse**: Allocate once, reuse across frames

## Component Architecture

### 1. TRTEngine (TensorRT Wrapper)

**Responsibility**: Manage TensorRT engine lifecycle and inference execution

**Key Design Decisions:**

- **RAII Pattern**: Engine, runtime, and context are properly destroyed in destructor
- **Explicit Batch Mode**: Modern TensorRT API (v8.6+) with explicit tensor addressing
- **Zero Synchronization**: Uses `enqueueV3()` for truly asynchronous execution
- **Static Shape**: No dynamic batching overhead

**Performance Critical:**
```cpp
// NO synchronization inside infer()
bool infer(void* input_device, void* output_device, cudaStream_t stream) {
    context_->setTensorAddress(input_name, input_device);
    context_->setTensorAddress(output_name, output_device);
    context_->enqueueV3(stream);  // Async, returns immediately
    return true;
}
```

**Memory Layout:**
```
Input Tensor:  [1, 3, 640, 640] (CHW, RGB, float32)
Output Tensor: [num_det, boxes(4), scores, classes] (EfficientNMS format)
```

---

### 2. CUDA Preprocessing Kernel

**Responsibility**: Fuse all preprocessing operations into single GPU kernel

**Operations Performed:**
1. Bilinear resize (any resolution → 640x640)
2. Color space conversion (BGR → RGB)
3. Memory layout transform (HWC → CHW)
4. Normalization (uint8 → float, /255.0)

**Why Fused Kernel?**

Traditional approach (CPU-based):
```
Read frame (5ms) → Resize (10ms) → Normalize (3ms) → Upload (2ms) = 20ms
```

Our approach (GPU-based):
```
Upload raw (0.5ms) → Fused kernel (0.3ms) = 0.8ms
```

**Kernel Design:**
```cuda
__global__ void preprocessKernel(
    const uint8_t* input,  // Raw BGR frame
    float* output,         // Normalized RGB CHW tensor
    int src_w, int src_h,
    int dst_w, int dst_h
)
```

**Thread Organization:**
- Block size: 16x16 (256 threads)
- Grid size: Covers entire output tensor
- Each thread processes one output pixel

**Memory Access Pattern:**
- Coalesced writes to output (CHW layout)
- Cached reads from input (texture memory candidate)

---

### 3. YOLOPostProcessor

**Responsibility**: Decode TensorRT output into detection boxes

**Input Format (EfficientNMS):**
```
[num_detections(1), boxes(N*4), scores(N), classes(N)]
```

**Output Format:**
```cpp
struct Detection {
    float x1, y1, x2, y2;  // Already in pixel coordinates
    float confidence;
    int class_id;
};
```

**Key Operations:**

1. **Parse EfficientNMS Output**
   - Boxes are already filtered by NMS
   - No CPU-based NMS required
   - O(N) complexity where N = detected objects

2. **Coordinate Scaling**
   ```
   Model coords (0-640) → Image coords (0-W, 0-H)
   ```

3. **Boundary Clamping**
   - Ensure boxes don't exceed image boundaries
   - Handle edge cases from resize operation

**Why EfficientNMS?**

Alternative (CPU NMS):
```
GPU inference (2ms) → D2H transfer (1ms) → CPU NMS (5ms) = 8ms
```

With EfficientNMS:
```
GPU inference (2ms) → Filtered D2H (0.3ms) = 2.3ms
```

---

### 4. ByteTracker

**Responsibility**: Maintain track IDs across frames

**Algorithm Overview:**

ByteTrack is a two-stage data association approach:

**Stage 1: High Confidence Association**
- Match existing tracks with high-confidence detections (score > 0.6)
- Uses IoU-based cost matrix
- Greedy assignment (production-friendly, O(N²))

**Stage 2: Low Confidence Recovery**
- Match unmatched tracks with low-confidence detections (0.1 < score < 0.6)
- Recovers tracks during partial occlusions
- Prevents ID switches

**Data Structures:**

```cpp
struct Track {
    int track_id;           // Persistent ID
    float x1, y1, x2, y2;  // Current position
    float score;            // Last detection score
    int age;                // Frames since last match
    int hits;               // Total successful matches
};
```

**Why CPU-Based?**

Tracking is inherently sequential and involves complex logic:
- Dynamic track creation/deletion
- History management
- Association algorithms

GPU implementation would require:
- Complex kernel synchronization
- Atomic operations for track updates
- Higher latency due to H2D/D2H transfers

**CPU cost is < 1ms**, making GPU acceleration unnecessary.

**Optimization Techniques:**

1. **Reserved Capacity**: Pre-allocate vectors to avoid reallocation
2. **Greedy Assignment**: O(N²) but fast for typical N < 100
3. **In-Place Updates**: Modify tracks directly, no copies

---

### 5. TrackingPipeline (Main Orchestration)

**Responsibility**: Coordinate all components with optimal memory management

**Memory Management Strategy:**

```cpp
// Allocated ONCE during initialize()
uint8_t* input_image_device_;      // Raw BGR frame (GPU)
float* preprocessed_device_;       // Normalized tensor (GPU)
float* inference_output_device_;   // TensorRT output (GPU)
float* inference_output_host_;     // Pinned host memory

// Reused for EVERY frame - zero allocations in loop
```

**Why Pinned Host Memory?**

Regular malloc:
```
D2H transfer: ~2ms (pageable memory)
```

Pinned memory (`cudaMallocHost`):
```
D2H transfer: ~0.3ms (DMA-capable)
```

**Frame Processing Flow:**

```cpp
std::vector<TrackedObject> processFrame(const cv::Mat& frame) {
    // 1. Upload to GPU (async)
    cudaMemcpyAsync(input_image_device_, frame.data, size, H2D, stream);
    
    // 2. Preprocess (async)
    launchPreprocessKernel(..., stream);
    
    // 3. Inference (async)
    engine_->infer(preprocessed_device_, output_device_, stream);
    
    // 4. Copy results (async)
    cudaMemcpyAsync(output_host_, output_device_, size, D2H, stream);
    
    // 5. Synchronize (ONLY synchronization point)
    cudaStreamSynchronize(stream);
    
    // 6. CPU postprocessing
    auto detections = postprocessor_->process(output_host_, ...);
    
    // 7. CPU tracking
    return tracker_->update(detections);
}
```

**Critical: Single Synchronization Point**

All GPU operations are queued asynchronously. We synchronize ONCE after all GPU work is submitted, maximizing parallelism.

---

## Performance Optimization Techniques

### 1. CUDA Stream Management

**Single Stream Design:**
- Simplifies synchronization
- Guarantees execution order
- Sufficient for single-video use case

**Why Not Multiple Streams?**
- Overhead of stream management
- Marginal benefit for sequential pipeline
- Complexity increase not justified

### 2. Memory Transfer Minimization

**Upload:**
- Raw frame only (minimal data)
- All processing happens on GPU

**Download:**
- Only final detection boxes (~few KB)
- NOT intermediate feature maps (~few MB)

**Bandwidth Saved:**
```
Without optimization: ~50 MB/frame
With optimization:     ~1 KB/frame
```

### 3. Computational Fusion

**Preprocessing Kernel:**
- 5 operations fused into 1 kernel
- Single memory write
- Eliminates intermediate buffers

**Benefits:**
- Reduced memory bandwidth
- Better cache utilization
- Fewer kernel launches

### 4. Fixed-Size Allocations

**Problem with Dynamic Allocation:**
```cpp
// BAD: Allocates every frame
for (int i = 0; i < num_frames; i++) {
    float* temp;
    cudaMalloc(&temp, size);  // SLOW
    // ... use temp
    cudaFree(temp);           // SLOW
}
```

**Our Approach:**
```cpp
// GOOD: Allocate once
cudaMalloc(&persistent_buffer, size);

for (int i = 0; i < num_frames; i++) {
    // Reuse persistent_buffer
}

cudaFree(persistent_buffer);  // Cleanup
```

### 5. Compiler Optimizations

**CMake Configuration:**
```cmake
target_compile_options(yolo_tracker PRIVATE
    -O3              # Maximum optimization
    -march=native    # CPU-specific instructions
    -ffast-math      # Fast floating-point math
    -DNDEBUG         # Disable assertions
)
```

**CUDA Configuration:**
```cmake
target_compile_options(cuda_preprocess PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>  # Fast math
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>              # Optimization
)
```

---

## Scalability Considerations

### Current Limitations

1. **Single Stream**: One video at a time
2. **Batch Size = 1**: No batching
3. **Sequential Processing**: Frame-by-frame

### Scaling to Multi-Stream

**Architecture Changes Required:**

```cpp
class MultiStreamPipeline {
    std::vector<TrackingPipeline> pipelines_;
    std::vector<std::thread> threads_;
    
    void processStream(int stream_id) {
        while (true) {
            Mat frame = sources_[stream_id].read();
            results_[stream_id] = pipelines_[stream_id].processFrame(frame);
        }
    }
};
```

**Resource Allocation:**
- One `TrackingPipeline` per stream
- Separate CUDA stream per pipeline
- Thread pool for parallel processing

**Memory Requirements:**
```
Single stream:  ~2 GB GPU memory
10 streams:     ~20 GB GPU memory (A100/H100 territory)
```

---

## Error Handling Strategy

### GPU Operations

```cpp
// Check CUDA errors
cudaError_t err = cudaMalloc(&ptr, size);
if (err != cudaSuccess) {
    std::cerr << "CUDA error: " << cudaGetErrorString(err);
    return false;
}
```

### TensorRT Operations

```cpp
// Check engine creation
engine_ = runtime_->deserializeCudaEngine(data, size);
if (!engine_) {
    std::cerr << "Failed to deserialize engine";
    return false;
}
```

### Resource Cleanup

**RAII Pattern Ensures:**
- Automatic cleanup on exception
- No memory leaks
- Deterministic resource management

---

## Profiling Guidelines

### What to Profile

1. **GPU Kernel Time**: CUDA kernel execution
2. **Memory Transfer**: H2D and D2H bandwidth
3. **CPU Overhead**: Tracking and postprocessing
4. **Synchronization**: Wait times

### Profiling Commands

```bash
# System-level profiling
nsys profile -o report ./yolo_tracker model.engine video.mp4

# Kernel-level profiling
ncu --set full -o kernels ./yolo_tracker model.engine video.mp4
```

### Expected Bottlenecks

1. **Inference**: 70-85% of time
2. **Memory Transfer**: 5-10% of time
3. **Preprocessing**: 3-5% of time
4. **Tracking**: 1-2% of time

---

## Future Enhancements

### Possible Improvements

1. **INT8 Quantization**
   - 4x faster inference
   - Requires calibration

2. **Multi-GPU Support**
   - Horizontal scaling
   - Load balancing

3. **Tensorcore Optimization**
   - Leverage Tensor Cores for matrix ops
   - Requires specific tensor layouts

4. **Custom NMS Kernel**
   - Replace EfficientNMS for more control
   - Potential for specialized optimizations

5. **Frame Skipping**
   - Track-by-detection approach
   - Run inference every N frames
   - Interpolate intermediate frames

---

## Comparison: This vs DeepStream

| Aspect | DeepStream | This Implementation |
|--------|-----------|-------------------|
| Flexibility | Limited | Full control |
| Learning Curve | Steep | Moderate |
| Performance | Excellent | Comparable |
| Debugging | Difficult | Straightforward |
| Customization | Plugin-based | Direct code |
| Dependencies | Heavy | Minimal |

**When to use DeepStream:**
- Multi-stream production deployment
- Gst-based pipelines required
- Official NVIDIA support needed

**When to use this:**
- Research and development
- Custom tracking algorithms
- Full control required
- Educational purposes

---

## Conclusion

This architecture prioritizes:
1. **Performance**: Minimize latency at every step
2. **Clarity**: Code is readable and maintainable
3. **Correctness**: Proper resource management and error handling

The result is production-ready code that serves as both a high-performance tracker and an educational reference for CUDA/TensorRT optimization techniques.
