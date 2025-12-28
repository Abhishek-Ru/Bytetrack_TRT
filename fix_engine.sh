#!/bin/bash

# Quick fix script for TensorRT engine version mismatch
# This is the most common error when running the tracker

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}=== TensorRT Engine Fix Tool ===${NC}"
echo ""
echo "This script will:"
echo "1. Check for YOLO .pt weight files"
echo "2. Delete old incompatible .engine files"
echo "3. Rebuild fresh engines on your current system"
echo ""

# Check for .pt files
PT_FILES=(*.pt)
if [ ! -e "${PT_FILES[0]}" ]; then
    echo -e "${RED}Error: No .pt files found!${NC}"
    echo ""
    echo "Download YOLO weights first:"
    echo "  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    exit 1
fi

echo -e "${GREEN}Found YOLO weight files:${NC}"
for pt_file in *.pt; do
    [ -e "$pt_file" ] || continue
    size=$(du -h "$pt_file" | cut -f1)
    echo "  - $pt_file ($size)"
done
echo ""

# Check for old engines
ENGINE_FILES=(*.engine)
if [ -e "${ENGINE_FILES[0]}" ]; then
    echo -e "${YELLOW}Found old engine files:${NC}"
    for engine_file in *.engine; do
        [ -e "$engine_file" ] || continue
        size=$(du -h "$engine_file" | cut -f1)
        echo "  - $engine_file ($size)"
    done
    echo ""
    
    read -p "Delete old engines and rebuild? [Y/n]: " response
    response=${response:-Y}
    
    if [[ "$response" =~ ^[Yy] ]]; then
        echo ""
        echo -e "${YELLOW}Deleting old engines...${NC}"
        rm -v *.engine
        echo ""
    else
        echo "Skipping deletion."
        exit 0
    fi
fi

# Check if export script exists
if [ ! -f "export_model.py" ]; then
    echo -e "${RED}Error: export_model.py not found!${NC}"
    echo "Make sure you're in the project directory."
    exit 1
fi

# Check TensorRT Python API
echo -e "${GREEN}Checking TensorRT...${NC}"
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')" 2>/dev/null || {
    echo -e "${RED}Error: TensorRT Python API not found!${NC}"
    echo "Install with: pip install tensorrt"
    exit 1
}
echo ""

# Rebuild engines
echo -e "${GREEN}Rebuilding engines with FP16 precision...${NC}"
echo ""

for pt_file in *.pt; do
    [ -e "$pt_file" ] || continue
    
    echo -e "${YELLOW}Processing: $pt_file${NC}"
    python3 export_model.py --weights "$pt_file" --fp16
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Success!${NC}"
    else
        echo -e "${RED}✗ Failed to build engine for $pt_file${NC}"
    fi
    echo ""
done

echo ""
echo -e "${GREEN}=== Engine Rebuild Complete! ===${NC}"
echo ""

# List new engines
if ls *.engine 1> /dev/null 2>&1; then
    echo "New engine files:"
    ls -lh *.engine
    echo ""
    
    # Get first engine and suggest command
    FIRST_ENGINE=$(ls *.engine | head -n 1)
    echo "Now you can run:"
    echo -e "${GREEN}  ./build/yolo_tracker $FIRST_ENGINE your_video.mp4${NC}"
    echo ""
    echo "Or with webcam:"
    echo -e "${GREEN}  ./build/yolo_tracker $FIRST_ENGINE 0${NC}"
else
    echo -e "${RED}No engine files were created. Check errors above.${NC}"
    exit 1
fi
