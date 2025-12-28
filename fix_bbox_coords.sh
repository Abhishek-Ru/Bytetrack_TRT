#!/bin/bash

# Fix Bounding Box Coordinates - Letterboxing Support

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${YELLOW}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${YELLOW}║  Fixing Bounding Box Coordinates (Letterboxing)           ║${NC}"
echo -e "${YELLOW}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

echo "The issue: YOLO uses letterboxing (maintains aspect ratio + padding)"
echo "The fix: Account for padding offset when scaling coordinates"
echo ""

cd ~/mcw_learnings/files

echo "Rebuilding with letterboxing fix..."
cd build && make -j$(nproc)

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}✓ Build successful!${NC}"
    echo ""
    echo "The bounding boxes should now be correctly positioned!"
    echo ""
    echo "Test it:"
    echo "  ./build/yolo_tracker yolov8n.engine TownCentre.mp4"
    echo ""
else
    echo ""
    echo -e "${RED}✗ Build failed!${NC}"
    exit 1
fi
