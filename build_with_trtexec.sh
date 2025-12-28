#!/bin/bash

# TRTEXEC Engine Builder - The Reliable Method
# This avoids all Python TensorRT conflicts by using native trtexec

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║  trtexec Engine Builder (Reliable Method)                 ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "This method avoids Python TensorRT conflicts by:"
echo "  1. Exporting YOLO → ONNX (Python, no TensorRT)"
echo "  2. Building engine with trtexec (native NVIDIA tool)"
echo "  3. Same TensorRT as your C++ app!"
echo ""

# Find YOLO weights
WEIGHTS=$(ls *.pt 2>/dev/null | head -1)

if [ -z "$WEIGHTS" ]; then
    echo -e "${RED}✗ No .pt files found!${NC}"
    echo ""
    echo "Download YOLO weights:"
    echo "  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    exit 1
fi

echo -e "${GREEN}✓ Found YOLO weights: $WEIGHTS${NC}"

# Derive names
BASE_NAME="${WEIGHTS%.pt}"
ONNX_FILE="${BASE_NAME}.onnx"
ENGINE_FILE="${BASE_NAME}.engine"

echo ""
echo "Files:"
echo "  Input:  $WEIGHTS"
echo "  ONNX:   $ONNX_FILE"
echo "  Engine: $ENGINE_FILE"
echo ""

# Step 1: Export to ONNX
echo -e "${YELLOW}Step 1: Exporting to ONNX...${NC}"
echo "================================================"

if [ -f "$ONNX_FILE" ]; then
    echo "ONNX file already exists: $ONNX_FILE"
    read -p "Re-export? [y/N]: " response
    if [[ "$response" =~ ^[Yy] ]]; then
        rm "$ONNX_FILE"
    else
        echo "Using existing ONNX file"
    fi
fi

if [ ! -f "$ONNX_FILE" ]; then
    echo "Exporting $WEIGHTS to ONNX..."
    
    python3 << PYEXPORT
from ultralytics import YOLO

try:
    model = YOLO('$WEIGHTS')
    model.export(
        format='onnx',
        simplify=True,
        dynamic=False,
        imgsz=640
    )
    print("\n✓ ONNX export successful!")
except Exception as e:
    print(f"\n✗ Export failed: {e}")
    exit(1)
PYEXPORT

    if [ $? -ne 0 ]; then
        echo -e "${RED}✗ ONNX export failed!${NC}"
        exit 1
    fi
    
    if [ ! -f "$ONNX_FILE" ]; then
        echo -e "${RED}✗ ONNX file not created!${NC}"
        exit 1
    fi
fi

ONNX_SIZE=$(du -h "$ONNX_FILE" | cut -f1)
echo -e "${GREEN}✓ ONNX ready: $ONNX_FILE ($ONNX_SIZE)${NC}"
echo ""

# Step 2: Find trtexec
echo -e "${YELLOW}Step 2: Locating trtexec...${NC}"
echo "================================================"

TRTEXEC=$(which trtexec 2>/dev/null)

if [ -z "$TRTEXEC" ]; then
    echo "trtexec not in PATH, searching..."
    
    # Common locations
    SEARCH_PATHS=(
        "/usr/src/tensorrt/bin/trtexec"
        "/usr/local/tensorrt/bin/trtexec"
        "/usr/bin/trtexec"
        "$(find /usr -name trtexec 2>/dev/null | head -1)"
    )
    
    for path in "${SEARCH_PATHS[@]}"; do
        if [ -f "$path" ]; then
            TRTEXEC="$path"
            echo "Found: $TRTEXEC"
            break
        fi
    done
fi

if [ -z "$TRTEXEC" ] || [ ! -f "$TRTEXEC" ]; then
    echo -e "${RED}✗ trtexec not found!${NC}"
    echo ""
    echo "trtexec is part of TensorRT. Install it:"
    echo "  sudo apt-get install tensorrt"
    echo ""
    echo "Or download from NVIDIA:"
    echo "  https://developer.nvidia.com/tensorrt"
    exit 1
fi

echo -e "${GREEN}✓ trtexec: $TRTEXEC${NC}"

# Check trtexec version
TRTEXEC_VERSION=$($TRTEXEC --help 2>&1 | grep "TensorRT" | head -1)
if [ -n "$TRTEXEC_VERSION" ]; then
    echo "  $TRTEXEC_VERSION"
fi

echo ""

# Step 3: Build engine with trtexec
echo -e "${YELLOW}Step 3: Building TensorRT engine...${NC}"
echo "================================================"

if [ -f "$ENGINE_FILE" ]; then
    echo "Engine file already exists: $ENGINE_FILE"
    read -p "Rebuild? [Y/n]: " response
    response=${response:-Y}
    if [[ "$response" =~ ^[Yy] ]]; then
        rm "$ENGINE_FILE"
    else
        echo "Using existing engine file"
        echo ""
        echo -e "${GREEN}✓ Engine ready: $ENGINE_FILE${NC}"
        
        # Skip to testing
        if [ -f "build/yolo_tracker" ] && [ -f "TownCentre.mp4" ]; then
            read -p "Test now? [Y/n]: " test_response
            test_response=${test_response:-Y}
            if [[ "$test_response" =~ ^[Yy] ]]; then
                echo ""
                ./build/yolo_tracker "$ENGINE_FILE" TownCentre.mp4
            fi
        fi
        exit 0
    fi
fi

echo "Building engine (this may take 2-5 minutes)..."
echo ""

# Find plugin library
PLUGIN_LIB=$(find /usr -name "libnvinfer_plugin.so.8*" 2>/dev/null | head -1)
if [ -z "$PLUGIN_LIB" ]; then
    PLUGIN_LIB=$(find /usr -name "libnvinfer_plugin.so*" 2>/dev/null | head -1)
fi

PLUGIN_ARG=""
if [ -n "$PLUGIN_LIB" ]; then
    echo "Using plugin: $PLUGIN_LIB"
    PLUGIN_ARG="--staticPlugins=$PLUGIN_LIB"
fi

echo ""
echo "Running trtexec..."

$TRTEXEC \
    --onnx="$ONNX_FILE" \
    --saveEngine="$ENGINE_FILE" \
    --fp16 \
    --workspace=4096 \
    $PLUGIN_ARG \
    --buildOnly \
    --verbose

BUILD_STATUS=$?

echo ""

if [ $BUILD_STATUS -ne 0 ]; then
    echo -e "${RED}✗ Engine build failed!${NC}"
    echo ""
    echo "Try without plugins:"
    echo "  $TRTEXEC --onnx=$ONNX_FILE --saveEngine=$ENGINE_FILE --fp16 --workspace=4096 --buildOnly"
    exit 1
fi

if [ ! -f "$ENGINE_FILE" ]; then
    echo -e "${RED}✗ Engine file not created!${NC}"
    exit 1
fi

ENGINE_SIZE=$(du -h "$ENGINE_FILE" | cut -f1)
echo -e "${GREEN}✓ Engine built: $ENGINE_FILE ($ENGINE_SIZE)${NC}"
echo ""

# Step 4: Test with C++ app
echo -e "${YELLOW}Step 4: Testing with C++ application...${NC}"
echo "================================================"

if [ ! -f "build/yolo_tracker" ]; then
    echo -e "${YELLOW}⚠ C++ app not built yet${NC}"
    echo ""
    echo "Build it first:"
    echo "  ./build.sh"
    echo ""
    echo "Then run:"
    echo "  ./build/yolo_tracker $ENGINE_FILE <video_file>"
    exit 0
fi

# Check which TensorRT C++ uses
echo "C++ app linked to:"
ldd build/yolo_tracker | grep nvinfer | head -2
echo ""

# Test
if [ -f "TownCentre.mp4" ]; then
    echo "Found video: TownCentre.mp4"
    read -p "Test now? [Y/n]: " response
    response=${response:-Y}
    
    if [[ "$response" =~ ^[Yy] ]]; then
        echo ""
        echo -e "${GREEN}Running tracker (press Ctrl+C to stop)...${NC}"
        echo ""
        sleep 1
        
        ./build/yolo_tracker "$ENGINE_FILE" TownCentre.mp4
        EXIT_CODE=$?
        
        echo ""
        if [ $EXIT_CODE -eq 0 ] || [ $EXIT_CODE -eq 130 ]; then
            echo -e "${GREEN}╔════════════════════════════════════════════════════════════╗${NC}"
            echo -e "${GREEN}║  ✓ SUCCESS!                                                ║${NC}"
            echo -e "${GREEN}╚════════════════════════════════════════════════════════════╝${NC}"
            echo ""
            echo "If you saw 'TensorRT Engine Initialized' → IT WORKS!"
        else
            echo -e "${RED}╔════════════════════════════════════════════════════════════╗${NC}"
            echo -e "${RED}║  ✗ FAILED                                                  ║${NC}"
            echo -e "${RED}╚════════════════════════════════════════════════════════════╝${NC}"
            echo ""
            echo "If you still see version errors:"
            echo "  1. Rebuild C++ app: ./build.sh --clean"
            echo "  2. Try again: ./build/yolo_tracker $ENGINE_FILE TownCentre.mp4"
        fi
    fi
else
    echo "No TownCentre.mp4 found for testing"
    echo ""
    echo "Run manually:"
    echo "  ./build/yolo_tracker $ENGINE_FILE <your_video.mp4>"
fi

echo ""
echo -e "${BLUE}════════════════════════════════════════════════════════════${NC}"
echo ""
echo "Engine file: $ENGINE_FILE"
echo ""
echo "Usage:"
echo "  ./build/yolo_tracker $ENGINE_FILE <video_file>"
echo "  ./build/yolo_tracker $ENGINE_FILE 0  # webcam"
echo ""
