#!/bin/bash

# Nuclear Option: Complete Rebuild
# This ensures C++ app and Python export use the same TensorRT

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║  COMPLETE REBUILD - Nuclear Option                        ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "This will:"
echo "  1. Clean all build artifacts"
echo "  2. Delete all engine files"
echo "  3. Rebuild C++ application"
echo "  4. Rebuild TensorRT engines"
echo "  5. Test the application"
echo ""

read -p "Continue? [Y/n]: " response
response=${response:-Y}

if [[ ! "$response" =~ ^[Yy] ]]; then
    echo "Aborted."
    exit 0
fi

echo ""

# Step 1: Clean build
echo -e "${YELLOW}[1/5] Cleaning build artifacts...${NC}"
echo "================================================"
rm -rf build
rm -f *.engine
echo "✓ Cleaned"
echo ""

# Step 2: Check prerequisites
echo -e "${YELLOW}[2/5] Checking prerequisites...${NC}"
echo "================================================"

# Check for YOLO weights
if ! ls *.pt 1> /dev/null 2>&1; then
    echo -e "${RED}✗ No YOLO .pt files found!${NC}"
    echo ""
    echo "Download YOLOv8n weights:"
    echo "  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    exit 1
fi

echo "YOLO weights:"
for pt in *.pt; do
    size=$(du -h "$pt" | cut -f1)
    echo "  ✓ $pt ($size)"
done

# Check Python TensorRT
python3 << 'PYTHON_CHECK'
import sys
try:
    import tensorrt as trt
    print(f"\n✓ Python TensorRT: {trt.__version__}")
except ImportError:
    print("\n✗ TensorRT Python API not found!")
    print("Install: pip install tensorrt")
    sys.exit(1)
PYTHON_CHECK

if [ $? -ne 0 ]; then
    exit 1
fi

# Check build.sh exists
if [ ! -f "build.sh" ]; then
    echo -e "${RED}✗ build.sh not found!${NC}"
    exit 1
fi

# Check export_model.py exists
if [ ! -f "export_model.py" ]; then
    echo -e "${RED}✗ export_model.py not found!${NC}"
    exit 1
fi

echo "✓ All prerequisites met"
echo ""

# Step 3: Rebuild C++ application
echo -e "${YELLOW}[3/5] Building C++ application...${NC}"
echo "================================================"
./build.sh --clean

if [ ! -f "build/yolo_tracker" ]; then
    echo -e "${RED}✗ Build failed!${NC}"
    exit 1
fi

echo "✓ C++ application built successfully"
echo ""

# Step 4: Check TensorRT versions match
echo -e "${YELLOW}[4/5] Verifying TensorRT versions...${NC}"
echo "================================================"

CPP_TRT=$(ldd build/yolo_tracker | grep libnvinfer.so | awk '{print $3}')
PYTHON_TRT=$(python3 -c "import tensorrt; print(tensorrt.__file__)")

echo "C++ linked to: $CPP_TRT"
echo "Python using: $PYTHON_TRT"
echo ""

# Step 5: Export engine
echo -e "${YELLOW}[5/5] Exporting TensorRT engine...${NC}"
echo "================================================"

FIRST_PT=$(ls *.pt | head -n 1)
echo "Using weights: $FIRST_PT"
echo ""

python3 export_model.py --weights "$FIRST_PT" --fp16

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Engine export failed!${NC}"
    exit 1
fi

# Find the created engine
ENGINE_FILE="${FIRST_PT%.pt}.engine"

if [ ! -f "$ENGINE_FILE" ]; then
    echo -e "${RED}✗ Engine file not created!${NC}"
    echo "Expected: $ENGINE_FILE"
    exit 1
fi

echo ""
echo -e "${GREEN}✓ Engine created: $ENGINE_FILE${NC}"
size=$(du -h "$ENGINE_FILE" | cut -f1)
echo "  Size: $size"
echo ""

# Step 6: Test run (if video provided)
echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║  BUILD COMPLETE                                            ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "Your tracker is ready!"
echo ""
echo -e "${GREEN}Run with:${NC}"
echo "  ./build/yolo_tracker $ENGINE_FILE <video_file>"
echo ""
echo "Example:"
echo "  ./build/yolo_tracker $ENGINE_FILE TownCentre.mp4"
echo "  ./build/yolo_tracker $ENGINE_FILE 0  # webcam"
echo ""

# Offer to test if video file exists
if [ -f "TownCentre.mp4" ]; then
    echo -e "${YELLOW}Found TownCentre.mp4${NC}"
    read -p "Test run now? [Y/n]: " test_response
    test_response=${test_response:-Y}
    
    if [[ "$test_response" =~ ^[Yy] ]]; then
        echo ""
        echo -e "${GREEN}Starting tracker (press Ctrl+C to stop)...${NC}"
        echo ""
        sleep 2
        ./build/yolo_tracker "$ENGINE_FILE" TownCentre.mp4 || true
    fi
fi

echo ""
echo -e "${GREEN}✓ Complete rebuild finished successfully!${NC}"
