#!/bin/bash

# Build script for YOLO TensorRT ByteTrack Pipeline
# Usage: ./build.sh [OPTIONS]

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
BUILD_TYPE="Release"
#TENSORRT_ROOT="/usr/local/tensorrt"
TENSORRT_ROOT="/usr"
BUILD_DIR="build"
ENABLE_VIS="OFF"
CLEAN_BUILD=false
NUM_JOBS=$(nproc)

# Print usage
print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -t, --tensorrt PATH    TensorRT installation path (default: /usr/local/tensorrt)"
    echo "  -d, --debug            Build in Debug mode (default: Release)"
    echo "  -v, --visualize        Enable visualization (adds OpenCV imshow)"
    echo "  -c, --clean            Clean build (remove existing build directory)"
    echo "  -j, --jobs N           Number of parallel jobs (default: nproc)"
    echo "  -h, --help             Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                                          # Standard release build"
    echo "  $0 --clean                                  # Clean build"
    echo "  $0 --tensorrt /opt/tensorrt --visualize   # Custom TensorRT path with viz"
    echo "  $0 --debug --jobs 4                        # Debug build with 4 jobs"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--tensorrt)
            TENSORRT_ROOT="$2"
            shift 2
            ;;
        -d|--debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        -v|--visualize)
            ENABLE_VIS="ON"
            shift
            ;;
        -c|--clean)
            CLEAN_BUILD=true
            shift
            ;;
        -j|--jobs)
            NUM_JOBS="$2"
            shift 2
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Error: Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Print configuration
echo -e "${GREEN}=== Build Configuration ===${NC}"
echo "Build Type:       $BUILD_TYPE"
echo "TensorRT Root:    $TENSORRT_ROOT"
echo "Build Directory:  $BUILD_DIR"
echo "Visualization:    $ENABLE_VIS"
echo "Parallel Jobs:    $NUM_JOBS"
echo ""

# Check if TensorRT exists
if [ ! -d "$TENSORRT_ROOT" ]; then
    echo -e "${RED}Error: TensorRT not found at $TENSORRT_ROOT${NC}"
    echo "Please specify correct path with --tensorrt option"
    exit 1
fi

# Check CUDA
if ! command -v nvcc &> /dev/null; then
    echo -e "${RED}Error: CUDA (nvcc) not found in PATH${NC}"
    echo "Please install CUDA toolkit"
    exit 1
fi

CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
echo -e "${GREEN}Found CUDA version: $CUDA_VERSION${NC}"

# Check OpenCV
if ! pkg-config --exists opencv4; then
    echo -e "${YELLOW}Warning: OpenCV4 not found via pkg-config${NC}"
    echo "Build might fail if OpenCV is not installed"
fi

# Clean build if requested
if [ "$CLEAN_BUILD" = true ] && [ -d "$BUILD_DIR" ]; then
    echo -e "${YELLOW}Cleaning build directory...${NC}"
    rm -rf "$BUILD_DIR"
fi

# Create build directory
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure with CMake
echo -e "${GREEN}Configuring CMake...${NC}"
cmake .. \
    -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
    -DTENSORRT_ROOT=$TENSORRT_ROOT \
    -DENABLE_VISUALIZATION=$ENABLE_VIS \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# Build
echo -e "${GREEN}Building project...${NC}"
make -j$NUM_JOBS

# Check if build succeeded
if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}=== Build Successful! ===${NC}"
    echo ""
    echo "Executable: $BUILD_DIR/yolo_tracker"
    echo ""
    echo "Usage:"
    echo "  ./yolo_tracker <engine_file> <video_source>"
    echo ""
    echo "Example:"
    echo "  ./yolo_tracker yolov8n.engine video.mp4"
    echo "  ./yolo_tracker yolov8n.engine 0"
else
    echo ""
    echo -e "${RED}=== Build Failed ===${NC}"
    exit 1
fi
