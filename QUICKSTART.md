# Quick Start Guide

Get up and running with the YOLO TensorRT tracking pipeline in minutes.

## Prerequisites Check

Before starting, verify you have:

```bash
# Check CUDA
nvcc --version  # Should show CUDA 11.4+

# Check TensorRT
ls /usr/local/tensorrt/lib  # Should contain libnvinfer.so

# Check OpenCV
pkg-config --modversion opencv4  # Should show 4.x
```

## Step 1: Clone and Build

```bash
# Navigate to project directory
cd yolo-tensorrt-tracker

# Make build script executable
chmod +x build.sh

# Build with default settings
./build.sh

# Or build with custom TensorRT path
./build.sh --tensorrt /opt/tensorrt
```

Expected output:
```
=== Build Successful! ===
Executable: build/yolo_tracker
```

## Step 2: Prepare YOLO Model

### Option A: Using Ultralytics (Recommended)

```python
from ultralytics import YOLO

# Load your trained model
model = YOLO('yolov8n.pt')  # or yolov8s.pt, yolov8m.pt, etc.

# Export to TensorRT
model.export(
    format='engine',
    device=0,           # GPU index
    half=True,          # FP16 precision
    workspace=4,        # GB workspace
    simplify=True,
    dynamic=False,
    batch=1,
    imgsz=640
)

# This creates: yolov8n.engine
```

### Option B: Using trtexec (Advanced)

```bash
# First export to ONNX
python export_onnx.py --weights yolov8n.pt --simplify

# Then convert to TensorRT
trtexec \
    --onnx=yolov8n.onnx \
    --saveEngine=yolov8n.engine \
    --fp16 \
    --workspace=4096 \
    --minShapes=images:1x3x640x640 \
    --optShapes=images:1x3x640x640 \
    --maxShapes=images:1x3x640x640
```

**Important:** Ensure the engine includes EfficientNMS plugin for optimal performance.

## Step 3: Run Inference

### Basic Usage

```bash
# Process video file
./build/yolo_tracker yolov8n.engine input_video.mp4

# Use webcam
./build/yolo_tracker yolov8n.engine 0

# Process RTSP stream
./build/yolo_tracker yolov8n.engine rtsp://192.168.1.100/stream
```

### Expected Output

```
Initializing tracking pipeline...
  Engine: yolov8n.engine
  Video source: input_video.mp4

TensorRT Engine Initialized:
  Input: 640x640x3
  Output size: 122880 bytes

Video opened successfully:
  Resolution: 1920x1080
  FPS: 30.0

Processing frames... (Press 'q' to quit)

Frame     30 | Inference:   2.45 ms | Tracking:  0.31 ms | Total:   2.76 ms | FPS:  362 | Tracks: 5
Frame     60 | Inference:   2.38 ms | Tracking:  0.28 ms | Total:   2.66 ms | FPS:  376 | Tracks: 8
...
```

## Step 4: Verify Performance

### Check FPS

Good performance indicators:
- **YOLOv8n**: 300+ FPS (RTX 4090), 150+ FPS (RTX 3080)
- **YOLOv8s**: 200+ FPS (RTX 4090), 100+ FPS (RTX 3080)
- **YOLOv8m**: 120+ FPS (RTX 4090), 60+ FPS (RTX 3080)

### Profile with Nsight

```bash
# System-level profiling
nsys profile -o report ./build/yolo_tracker yolov8n.engine input.mp4

# View results
nsys-ui report.qdrep
```

## Step 5: Enable Visualization (Optional)

For development and debugging:

```bash
# Rebuild with visualization
./build.sh --clean --visualize

# Run - will show bounding boxes and track IDs
./build/yolo_tracker yolov8n.engine input.mp4
```

**Note:** Visualization adds ~5-10ms overhead per frame.

## Troubleshooting

### Issue: Engine Loading Fails

```
Failed to deserialize engine
```

**Solution:**
- Rebuild engine on the same GPU architecture
- Check TensorRT version compatibility
- Verify engine file is not corrupted

### Issue: Low FPS

**Checklist:**
1. Is FP16 enabled in engine? (`half=True`)
2. Is EfficientNMS being used?
3. Is visualization disabled?
4. Profile with Nsight to find bottleneck

### Issue: Poor Tracking Quality

**Solutions:**
- Lower `conf_threshold` to detect more objects
- Increase `track_buffer` for longer occlusions
- Adjust `match_thresh` for stricter matching
- Verify detection quality first (print detection count)

### Issue: CUDA Out of Memory

**Solutions:**
- Reduce workspace size in engine export
- Lower model size (use yolov8n instead of yolov8m)
- Check for memory leaks with `nvidia-smi`

## Configuration Tuning

Edit `src/main.cpp` to adjust parameters:

```cpp
// Detection parameters
config.conf_threshold = 0.25f;  // Lower = more detections
config.iou_threshold = 0.45f;   // NMS threshold

// Tracking parameters
config.track_high_thresh = 0.6f;  // High confidence threshold
config.track_low_thresh = 0.1f;   // Low confidence threshold
config.match_thresh = 0.8f;       // IoU matching threshold
config.track_buffer = 30;         // Track memory (frames)
```

Rebuild after changes:
```bash
cd build && make -j$(nproc)
```

## Next Steps

1. **Read ARCHITECTURE.md** for in-depth understanding
2. **Profile your specific use case** with Nsight
3. **Tune parameters** for your scenario
4. **Extend for multi-stream** if needed

## Common Use Cases

### Security Camera Monitoring

```cpp
config.track_buffer = 60;        // Longer memory for occlusions
config.conf_threshold = 0.15f;   // More sensitive detection
config.track_high_thresh = 0.5f; // Accept more tracks
```

### Sports Analytics

```cpp
config.track_buffer = 15;        // Fast-moving objects
config.conf_threshold = 0.4f;    // High confidence only
config.match_thresh = 0.7f;      // Stricter matching
```

### Traffic Monitoring

```cpp
config.track_buffer = 100;       // Long track memory
config.conf_threshold = 0.3f;    // Balance detection/false positives
config.track_low_thresh = 0.15f; // Recover partially occluded vehicles
```

## Performance Optimization Checklist

- ✅ FP16 precision enabled
- ✅ EfficientNMS plugin used
- ✅ Static batch size (batch=1)
- ✅ Visualization disabled
- ✅ Appropriate workspace size (4-8GB)
- ✅ Correct CUDA architecture specified
- ✅ Release build (`-O3`)

## Getting Help

1. Check [README.md](README.md) for detailed documentation
2. Read [ARCHITECTURE.md](ARCHITECTURE.md) for design details
3. Profile with Nsight to identify bottlenecks
4. Open GitHub issue with profiling results

---

**You're ready to track objects at 300+ FPS! 🚀**
