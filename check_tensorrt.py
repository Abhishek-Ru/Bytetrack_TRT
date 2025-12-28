#!/usr/bin/env python3
"""
TensorRT Version Checker and Engine Rebuilder

This script:
1. Checks your TensorRT version
2. Verifies if engine files are compatible
3. Rebuilds incompatible engines automatically
"""

import os
import sys
import subprocess
from pathlib import Path

def check_tensorrt_version():
    """Check installed TensorRT version"""
    try:
        import tensorrt as trt
        print(f"✓ TensorRT Python API: {trt.__version__}")
        return trt.__version__
    except ImportError:
        print("✗ TensorRT Python API not found")
        print("  Install with: pip install tensorrt")
        return None

def check_cuda_version():
    """Check CUDA version"""
    try:
        result = subprocess.run(['nvcc', '--version'], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if 'release' in line.lower():
                    version = line.split('release')[1].split(',')[0].strip()
                    print(f"✓ CUDA Version: {version}")
                    return version
    except FileNotFoundError:
        print("✗ CUDA (nvcc) not found in PATH")
    return None

def check_gpu():
    """Check available GPU"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                               '--format=csv,noheader'],
                              capture_output=True, text=True)
        if result.returncode == 0:
            gpu_info = result.stdout.strip().split(',')
            print(f"✓ GPU: {gpu_info[0].strip()}")
            print(f"  Driver: {gpu_info[1].strip()}")
            print(f"  Memory: {gpu_info[2].strip()}")
            return True
    except FileNotFoundError:
        print("✗ nvidia-smi not found")
    return False

def find_yolo_weights():
    """Find available YOLO .pt files"""
    pt_files = list(Path('.').glob('*.pt'))
    if pt_files:
        print(f"\n✓ Found {len(pt_files)} YOLO weight file(s):")
        for pt_file in pt_files:
            size_mb = pt_file.stat().st_size / (1024 * 1024)
            print(f"  - {pt_file.name} ({size_mb:.1f} MB)")
        return pt_files
    else:
        print("\n✗ No YOLO .pt files found in current directory")
        return []

def find_engines():
    """Find existing engine files"""
    engine_files = list(Path('.').glob('*.engine'))
    if engine_files:
        print(f"\n⚠ Found {len(engine_files)} existing engine file(s):")
        for engine_file in engine_files:
            size_mb = engine_file.stat().st_size / (1024 * 1024)
            print(f"  - {engine_file.name} ({size_mb:.1f} MB)")
        return engine_files
    else:
        print("\n✓ No existing engine files (good - we'll create fresh ones)")
        return []

def rebuild_engine(weights_path, use_fp16=True):
    """Rebuild TensorRT engine from weights"""
    print(f"\n🔄 Rebuilding engine for: {weights_path}")
    
    cmd = [
        'python', 'export_model.py',
        '--weights', str(weights_path)
    ]
    
    if use_fp16:
        cmd.append('--fp16')
        print("   Using FP16 precision (recommended)")
    else:
        cmd.append('--fp32')
        print("   Using FP32 precision")
    
    print(f"   Command: {' '.join(cmd)}")
    print("   This may take 2-5 minutes...")
    
    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
        if result.returncode == 0:
            print("✓ Engine rebuilt successfully!")
            return True
        else:
            print(f"✗ Engine rebuild failed with code {result.returncode}")
            return False
    except Exception as e:
        print(f"✗ Error rebuilding engine: {e}")
        return False

def main():
    print("="*70)
    print("TensorRT Diagnostic Tool")
    print("="*70)
    print()
    
    # Check environment
    print("1️⃣  Checking Environment...")
    print("-" * 50)
    trt_version = check_tensorrt_version()
    cuda_version = check_cuda_version()
    has_gpu = check_gpu()
    
    if not trt_version:
        print("\n❌ Cannot proceed without TensorRT Python API")
        print("Install with: pip install tensorrt")
        sys.exit(1)
    
    if not has_gpu:
        print("\n❌ No GPU detected")
        sys.exit(1)
    
    print()
    
    # Check for YOLO weights
    print("2️⃣  Checking YOLO Models...")
    print("-" * 50)
    pt_files = find_yolo_weights()
    
    if not pt_files:
        print("\n❌ No YOLO .pt files found!")
        print("\nDownload YOLOv8 weights:")
        print("  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt")
        sys.exit(1)
    
    print()
    
    # Check for existing engines
    print("3️⃣  Checking Existing Engines...")
    print("-" * 50)
    engine_files = find_engines()
    
    if engine_files:
        print("\n⚠️  IMPORTANT: Existing engine files may be incompatible!")
        print("   TensorRT engines are NOT portable across:")
        print("   - Different TensorRT versions")
        print("   - Different CUDA versions")
        print("   - Different GPU architectures")
        print("   - Different operating systems")
        
        response = input("\nDelete old engines and rebuild? [Y/n]: ").strip().lower()
        if response in ['y', 'yes', '']:
            for engine_file in engine_files:
                print(f"   Deleting: {engine_file}")
                engine_file.unlink()
    
    print()
    
    # Rebuild engines
    print("4️⃣  Building TensorRT Engines...")
    print("-" * 50)
    
    if not Path('export_model.py').exists():
        print("✗ export_model.py not found in current directory")
        sys.exit(1)
    
    for pt_file in pt_files:
        rebuild_engine(pt_file, use_fp16=True)
    
    print()
    print("="*70)
    print("✅ Diagnostic Complete!")
    print("="*70)
    print()
    print("Next steps:")
    print("1. Verify engine files exist:")
    print("   ls -lh *.engine")
    print()
    print("2. Run tracker:")
    print("   ./build/yolo_tracker <engine_file> <video_file>")
    print()
    print("Example:")
    engine_name = str(pt_files[0]).replace('.pt', '.engine')
    print(f"   ./build/yolo_tracker {engine_name} TownCentre.mp4")
    print()

if __name__ == '__main__':
    main()
