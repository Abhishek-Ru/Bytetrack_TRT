cmake_minimum_required(VERSION 3.18)
project(yolo_tensorrt_bytetrack CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Enable CUDA language support
enable_language(CUDA)

# Find required packages
find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)

# TensorRT paths (adjust as needed)
set(TENSORRT_ROOT "/usr/local/tensorrt" CACHE PATH "TensorRT installation directory")
set(TENSORRT_INCLUDE_DIR ${TENSORRT_ROOT}/include)
set(TENSORRT_LIB_DIR ${TENSORRT_ROOT}/lib)

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

link_directories(
    ${TENSORRT_LIB_DIR}
)

# CUDA preprocessing kernel
add_library(cuda_preprocess STATIC
    src/cuda_preprocess.cu
)

target_compile_options(cuda_preprocess PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

set_target_properties(cuda_preprocess PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "75;80;86;89;90"  # Adjust for your GPU
)

# Main executable
add_executable(yolo_tracker
    src/main.cpp
    src/trt_engine.cpp
    src/yolo_postprocess.cpp
    src/bytetrack.cpp
    src/pipeline.cpp
)

target_link_libraries(yolo_tracker
    cuda_preprocess
    nvinfer
    nvonnxparser
    CUDA::cudart
    ${OpenCV_LIBS}
    pthread
)

# Compiler optimizations
target_compile_options(yolo_tracker PRIVATE
    -O3
    -march=native
    -ffast-math
    -DNDEBUG
)

# Installation
install(TARGETS yolo_tracker DESTINATION bin)
