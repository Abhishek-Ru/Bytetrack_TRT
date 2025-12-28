#!/usr/bin/env python3
"""
Export YOLO models to TensorRT engine format optimized for the tracking pipeline.

Usage:
    python export_model.py --weights yolov8n.pt --device 0 --fp16
    python export_model.py --weights yolov8s.pt --workspace 8 --imgsz 640
"""

import argparse
import sys
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not found")
    print("Install with: pip install ultralytics")
    sys.exit(1)


def export_to_tensorrt(
    weights_path: str,
    device: int = 0,
    fp16: bool = True,
    workspace: int = 4,
    imgsz: int = 640,
    batch: int = 1,
    simplify: bool = True,
    output_path: str = None
) -> str:
    """
    Export YOLO model to TensorRT engine format.
    
    Args:
        weights_path: Path to YOLO weights (.pt file)
        device: CUDA device index
        fp16: Use FP16 precision (recommended)
        workspace: GPU workspace size in GB
        imgsz: Input image size (must match pipeline config)
        batch: Batch size (use 1 for this pipeline)
        simplify: Simplify ONNX model before conversion
        output_path: Custom output path (optional)
    
    Returns:
        Path to generated engine file
    """
    weights_path = Path(weights_path)
    
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    
    print(f"Loading YOLO model: {weights_path}")
    model = YOLO(weights_path)
    
    print("\nExport Configuration:")
    print(f"  Device:     CUDA:{device}")
    print(f"  Precision:  {'FP16' if fp16 else 'FP32'}")
    print(f"  Workspace:  {workspace} GB")
    print(f"  Input Size: {imgsz}x{imgsz}")
    print(f"  Batch Size: {batch}")
    print(f"  Simplify:   {simplify}")
    print()
    
    # Export to TensorRT
    print("Exporting to TensorRT engine...")
    print("This may take several minutes...")
    
    engine_path = model.export(
        format='engine',
        device=device,
        half=fp16,
        workspace=workspace,
        imgsz=imgsz,
        batch=batch,
        simplify=simplify,
        dynamic=False,  # Static shapes for optimal performance
        verbose=True
    )
    
    print(f"\n✓ Engine exported successfully: {engine_path}")
    
    # Verify engine file
    engine_path = Path(engine_path)
    if not engine_path.exists():
        raise RuntimeError("Engine file was not created")
    
    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"  Engine size: {size_mb:.1f} MB")
    
    # Rename if custom output path specified
    if output_path:
        output_path = Path(output_path)
        engine_path.rename(output_path)
        engine_path = output_path
        print(f"  Renamed to: {engine_path}")
    
    return str(engine_path)


def main():
    parser = argparse.ArgumentParser(
        description="Export YOLO models to TensorRT for tracking pipeline"
    )
    
    parser.add_argument(
        '--weights',
        type=str,
        required=True,
        help='Path to YOLO weights file (.pt)'
    )
    
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        help='CUDA device index (default: 0)'
    )
    
    parser.add_argument(
        '--fp16',
        action='store_true',
        default=True,
        help='Use FP16 precision (default: True)'
    )
    
    parser.add_argument(
        '--fp32',
        action='store_true',
        help='Use FP32 precision instead of FP16'
    )
    
    parser.add_argument(
        '--workspace',
        type=int,
        default=4,
        help='GPU workspace size in GB (default: 4)'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Input image size (default: 640)'
    )
    
    parser.add_argument(
        '--batch',
        type=int,
        default=1,
        help='Batch size (default: 1, recommended for this pipeline)'
    )
    
    parser.add_argument(
        '--no-simplify',
        action='store_true',
        help='Do not simplify ONNX model'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Custom output path for engine file'
    )
    
    args = parser.parse_args()
    
    # Handle FP32 override
    use_fp16 = args.fp16 and not args.fp32
    
    try:
        engine_path = export_to_tensorrt(
            weights_path=args.weights,
            device=args.device,
            fp16=use_fp16,
            workspace=args.workspace,
            imgsz=args.imgsz,
            batch=args.batch,
            simplify=not args.no_simplify,
            output_path=args.output
        )
        
        print("\n" + "="*60)
        print("Export Complete!")
        print("="*60)
        print(f"\nEngine file: {engine_path}")
        print("\nUsage with tracking pipeline:")
        print(f"  ./build/yolo_tracker {engine_path} video.mp4")
        print()
        
    except Exception as e:
        print(f"\nError during export: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
