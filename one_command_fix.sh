#!/bin/bash

# ONE COMMAND FIX - Guaranteed to work
# This deletes old engines and rebuilds fresh

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  ONE COMMAND FIX - Delete old engines & rebuild fresh"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Step 1: Show old engines
echo "Step 1: Checking for old engine files..."
if ls *.engine 1> /dev/null 2>&1; then
    echo -e "${RED}Found OLD engine files:${NC}"
    ls -lh *.engine
    echo ""
    echo "These are INCOMPATIBLE - they were built with a different TensorRT version."
    echo ""
    
    read -p "Delete them and rebuild? [Y/n]: " response
    response=${response:-Y}
    
    if [[ ! "$response" =~ ^[Yy] ]]; then
        echo "Aborted."
        exit 0
    fi
    
    echo ""
    echo -e "${YELLOW}Deleting old engines...${NC}"
    rm -v *.engine
    echo "✓ Deleted"
else
    echo "✓ No old engines found"
fi

echo ""

# Step 2: Check for weights
echo "Step 2: Checking for YOLO weights..."
if ! ls *.pt 1> /dev/null 2>&1; then
    echo -e "${RED}ERROR: No .pt files found!${NC}"
    echo ""
    echo "Download YOLO weights first:"
    echo "  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    exit 1
fi

WEIGHTS=$(ls *.pt | head -1)
echo "✓ Found: $WEIGHTS"
echo ""

# Step 3: Check Python TensorRT
echo "Step 3: Checking Python TensorRT..."
if ! python3 -c "import tensorrt" 2>/dev/null; then
    echo -e "${RED}ERROR: TensorRT not found!${NC}"
    echo ""
    echo "Install TensorRT:"
    echo "  pip install tensorrt"
    exit 1
fi

TRT_VERSION=$(python3 -c "import tensorrt as trt; print(trt.__version__)" 2>/dev/null)
echo "✓ Python TensorRT: $TRT_VERSION"
echo ""

# Step 4: Rebuild engine
echo "Step 4: Building NEW engine with YOUR current TensorRT..."
echo ""

if [ ! -f "export_model.py" ]; then
    echo -e "${RED}ERROR: export_model.py not found!${NC}"
    exit 1
fi

echo "Running: python3 export_model.py --weights $WEIGHTS --fp16"
echo ""

python3 export_model.py --weights "$WEIGHTS" --fp16

if [ $? -ne 0 ]; then
    echo ""
    echo -e "${RED}✗ Engine creation FAILED!${NC}"
    exit 1
fi

# Find the new engine
NEW_ENGINE="${WEIGHTS%.pt}.engine"

if [ ! -f "$NEW_ENGINE" ]; then
    echo ""
    echo -e "${RED}✗ Engine file was not created!${NC}"
    echo "Expected: $NEW_ENGINE"
    exit 1
fi

echo ""
echo -e "${GREEN}✓ NEW engine created: $NEW_ENGINE${NC}"
ENGINE_SIZE=$(du -h "$NEW_ENGINE" | cut -f1)
echo "  Size: $ENGINE_SIZE"
echo ""

# Step 5: Test with Python
echo "Step 5: Testing if Python can load the engine..."

python3 << PYTEST
import tensorrt as trt

try:
    with open("$NEW_ENGINE", "rb") as f:
        data = f.read()
    
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(data)
    
    if engine:
        print("✓ Python successfully loaded the engine!")
    else:
        print("✗ Python FAILED to load the engine!")
        exit(1)
except Exception as e:
    print(f"✗ Error: {e}")
    exit(1)
PYTEST

if [ $? -ne 0 ]; then
    echo ""
    echo -e "${RED}✗ Engine is not valid!${NC}"
    exit 1
fi

echo ""

# Step 6: Test with C++
echo "Step 6: Testing with C++ application..."
echo ""

if [ ! -f "build/yolo_tracker" ]; then
    echo -e "${RED}✗ C++ app not found: build/yolo_tracker${NC}"
    echo ""
    echo "Build it first:"
    echo "  ./build.sh"
    exit 1
fi

# Check which TensorRT C++ is using
echo "C++ app TensorRT linkage:"
ldd build/yolo_tracker | grep nvinfer | head -2
echo ""

# Find a video file to test
VIDEO=""
if [ -f "TownCentre.mp4" ]; then
    VIDEO="TownCentre.mp4"
elif ls *.mp4 1> /dev/null 2>&1; then
    VIDEO=$(ls *.mp4 | head -1)
fi

if [ -z "$VIDEO" ]; then
    echo -e "${YELLOW}No video file found for testing.${NC}"
    echo ""
    echo "Run manually:"
    echo "  ./build/yolo_tracker $NEW_ENGINE <your_video.mp4>"
    echo "  ./build/yolo_tracker $NEW_ENGINE 0  # for webcam"
else
    echo "═══════════════════════════════════════════════════════════"
    echo -e "${GREEN}  RUNNING TEST${NC}"
    echo "═══════════════════════════════════════════════════════════"
    echo ""
    echo "Command: ./build/yolo_tracker $NEW_ENGINE $VIDEO"
    echo ""
    echo "Press Ctrl+C to stop..."
    sleep 2
    echo ""
    
    ./build/yolo_tracker "$NEW_ENGINE" "$VIDEO"
    EXIT_CODE=$?
    
    echo ""
    if [ $EXIT_CODE -eq 0 ] || [ $EXIT_CODE -eq 130 ]; then  # 130 = Ctrl+C
        echo "═══════════════════════════════════════════════════════════"
        echo -e "${GREEN}  ✓ SUCCESS!${NC}"
        echo "═══════════════════════════════════════════════════════════"
        echo ""
        echo "If you saw 'TensorRT Engine Initialized' → IT WORKS!"
        echo ""
        echo "Run again with:"
        echo "  ./build/yolo_tracker $NEW_ENGINE $VIDEO"
    else
        echo "═══════════════════════════════════════════════════════════"
        echo -e "${RED}  ✗ FAILED!${NC}"
        echo "═══════════════════════════════════════════════════════════"
        echo ""
        echo "If you still see version mismatch error, run:"
        echo "  ./resolve_conflict.sh"
        echo ""
        echo "This will diagnose the C++/Python TensorRT version conflict."
    fi
fi

echo ""
