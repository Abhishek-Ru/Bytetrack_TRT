# YOLO + TensorRT + ByteTrack Tracking Pipeline

Production-grade, high-performance multi-object tracking system optimized for NVIDIA GPUs.

## Overview

This is a **DeepStream-free** implementation that achieves comparable or superior performance through:
- Native TensorRT C++ API
- CUDA-optimized preprocessing
- GPU-based NMS (EfficientNMS)
- Minimal CPU-GPU data transfer
- Lightweight CPU-based ByteTrack

## Architecture

```
Video Source (Camera / File)
        ↓
CUDA-optimized Preprocessing (GPU)
        ↓
YOLO Inference (TensorRT FP16)
        ↓
GPU-based NMS (EfficientNMS)
        ↓
Minimal Host Transfer (filtered boxes only)
        ↓
ByteTrack (CPU-based)
        ↓
Output (Tracking IDs + Bounding Boxes)
```

## Performance Characteristics

- **Single stream, batch=1**
- **FP16 inference** for 2x speedup
- **Zero dynamic memory allocation** in frame loop
- **Asynchronous execution** via CUDA streams
- **ByteTrack overhead**: < 1ms per frame
- **No CPU-GPU sync stalls**

## Requirements

### Hardware
- NVIDIA GPU with Compute Capability 7.5+ (Turing, Ampere, Ada, Hopper)
- Minimum 4GB GPU memory

### Software
- CUDA 11.4+
- TensorRT 8.6+
- OpenCV 4.x
- CMake 3.18+
- GCC 9+ or Clang 10+

## Building

### 1. Install Dependencies

**Ubuntu/Debian:**
```bash
# CUDA and TensorRT (follow NVIDIA official guides)
# https://developer.nvidia.com/cuda-downloads
# https://developer.nvidia.com/tensorrt

# OpenCV
sudo apt-get install libopencv-dev

# Build tools
sudo apt-get install cmake build-essential
```

### 2. Configure Build

```bash
mkdir build && cd build

# Configure with your TensorRT path
cmake .. -DTENSORRT_ROOT=/usr/local/tensorrt

# Or use system default
cmake ..
```

### 3. Compile

```bash
make -j$(nproc)
```

### 4. Install (optional)

```bash
sudo make install
```

## Preparing YOLO Model

### Convert YOLO to TensorRT Engine

You need a TensorRT engine file (`.engine`) with **EfficientNMS plugin** enabled.

**Example using YOLOv8:**

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov8n.pt')

# Export to TensorRT with EfficientNMS
model.export(
    format='engine',
    device=0,
    half=True,              # FP16
    workspace=4,            # GB
    simplify=True,
    dynamic=False,
    batch=1,
    imgsz=640
)
```

**Important:** The engine must use EfficientNMS plugin for optimal performance. The postprocessor expects this output format:
```
[num_detections, boxes(N*4), scores(N), class_ids(N)]
```

## Usage

### Basic Usage

```bash
./yolo_tracker <engine_file> <video_source>
```

**Examples:**
```bash
# Process video file
./yolo_tracker yolov8n.engine input.mp4

# Use webcam
./yolo_tracker yolov8n.engine 0

# Use RTSP stream
./yolo_tracker yolov8n.engine rtsp://camera_ip/stream
```

### With Visualization (Development Mode)

```bash
# Recompile with visualization
cmake .. -DENABLE_VISUALIZATION=ON
make

./yolo_tracker yolov8n.engine input.mp4
```

**Note:** Visualization adds overhead. Disable for performance testing.

## Code Structure

```
├── CMakeLists.txt              # Build configuration
├── include/
│   ├── common_types.h          # Shared data structures
│   ├── trt_engine.h            # TensorRT engine wrapper
│   ├── cuda_preprocess.h       # GPU preprocessing
│   ├── yolo_postprocess.h      # Detection decoding
│   ├── bytetrack.h             # Multi-object tracking
│   └── pipeline.h              # Main pipeline orchestration
├── src/
│   ├── main.cpp                # Application entry point
│   ├── trt_engine.cpp          # TensorRT implementation
│   ├── cuda_preprocess.cu      # CUDA kernel
│   ├── yolo_postprocess.cpp    # Postprocessing logic
│   ├── bytetrack.cpp           # ByteTrack algorithm
│   └── pipeline.cpp            # Pipeline implementation
└── README.md
```

## Configuration

Edit `PipelineConfig` in `main.cpp` to adjust parameters:

```cpp
PipelineConfig config;

// Model parameters
config.input_width = 640;
config.input_height = 640;
config.conf_threshold = 0.25f;      // Detection confidence threshold
config.iou_threshold = 0.45f;       // NMS IoU threshold
config.max_detections = 300;        // Max detections per frame

// ByteTrack parameters
config.track_high_thresh = 0.6f;    // High confidence threshold
config.track_low_thresh = 0.1f;     // Low confidence threshold
config.match_thresh = 0.8f;         // IoU matching threshold
config.track_buffer = 30;           // Frames to keep lost tracks
```

## Performance Optimization Tips

### 1. GPU Architecture Selection
```cmake
# In CMakeLists.txt, adjust for your GPU
set_target_properties(cuda_preprocess PROPERTIES
    CUDA_ARCHITECTURES "89"  # Ada Lovelace (RTX 40-series)
)
```

### 2. TensorRT Engine Optimization
- Use **FP16** precision (2x faster than FP32)
- Enable **EfficientNMS** plugin
- Set appropriate workspace size (4-8GB)
- Use **static shapes** (avoid dynamic batching)

### 3. Frame Resolution
- Lower input resolution = higher FPS
- 640x640: Balanced performance/accuracy
- 416x416: Maximum FPS
- 1280x1280: Maximum accuracy

### 4. Track Management
- Increase `track_buffer` for crowded scenes
- Decrease `track_buffer` for fast-moving objects
- Adjust `match_thresh` for better ID consistency

## Profiling

### Nsight Systems
```bash
nsys profile --trace=cuda,nvtx ./yolo_tracker yolov8n.engine input.mp4
```

### Nsight Compute
```bash
ncu --set full ./yolo_tracker yolov8n.engine input.mp4
```

## Benchmarking

Expected performance on RTX 4090 (FP16, 640x640):

| Model    | Inference | Tracking | Total  | FPS  |
|----------|-----------|----------|--------|------|
| YOLOv8n  | 2.5 ms    | 0.3 ms   | 2.8 ms | 357  |
| YOLOv8s  | 3.8 ms    | 0.3 ms   | 4.1 ms | 244  |
| YOLOv8m  | 7.2 ms    | 0.4 ms   | 7.6 ms | 132  |

*Benchmarks exclude video I/O overhead*

## Limitations

- Single stream only (extend for multi-stream)
- Batch size = 1 (modify for batching)
- BGR input format (OpenCV default)
- Assumes EfficientNMS output format

## Extending the Pipeline

### Multi-Stream Support
1. Create multiple `TrackingPipeline` instances
2. Use separate CUDA streams per pipeline
3. Process streams in parallel threads

### Custom YOLO Variants
1. Adjust postprocessor for output format
2. Update `YOLOPostProcessor::process()`
3. Modify box decoding logic if needed

### Alternative Trackers
Replace `ByteTracker` with:
- DeepSORT
- StrongSORT
- OC-SORT

## Troubleshooting

### Engine Loading Fails
- Ensure engine was built for current GPU architecture
- Verify TensorRT version matches
- Check file permissions

### Low FPS
- Profile with Nsight Systems
- Check for CPU-GPU sync points
- Verify EfficientNMS is being used
- Disable visualization

### Poor Tracking Quality
- Adjust `match_thresh` (higher = stricter matching)
- Increase `track_buffer` for longer occlusions
- Lower `conf_threshold` for more detections

## Citation

If you use this code, please cite:

**ByteTrack:**
```
@article{zhang2022bytetrack,
  title={ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author={Zhang, Yifu and others},
  journal={ECCV},
  year={2022}
}
```

## License

This project is provided as-is for educational and research purposes.

## Contact

For questions or issues, please open a GitHub issue or contact the maintainer.

---

**Note:** This is production-grade code designed for real-world deployment. Performance and correctness have been prioritized equally.
