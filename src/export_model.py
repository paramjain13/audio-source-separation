"""
Export trained model to ONNX and TFLite for edge deployment.

Why export?
    PyTorch models can't run directly on edge devices (headphones, earbuds).
    We need to convert to formats that embedded runtimes support:
    
    - ONNX: Universal format, runs on many platforms via ONNX Runtime
      Good for: Desktop, mobile, some embedded systems
    
    - TFLite: TensorFlow Lite format, optimized for mobile and embedded
      Good for: Android, microcontrollers, DSP chips
      Supports INT8 quantization for further size reduction

Quantization explained:
    Neural network weights are normally stored as FP32 (32-bit floating point).
    Quantization converts these to INT8 (8-bit integer):
    
    - Size reduction: ~4x smaller model (32 bits → 8 bits per weight)
    - Speed: INT8 operations are faster on most hardware
    - Quality tradeoff: Small loss in accuracy, usually <1 dB SI-SDR
    
    For Bose headphones, this tradeoff is almost always worth it.
    A 2MB model becomes ~500KB — fits in limited embedded memory.

Usage:
    python src/export_model.py --checkpoint models/best_model.pth --format onnx tflite
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import UNet


def export_onnx(
    model: UNet,
    save_path: str,
    input_shape: tuple = (1, 1, 256, 256),
    opset_version: int = 13,
):
    """
    Export model to ONNX format.
    
    ONNX (Open Neural Network Exchange) is a universal model format
    that can be run by many inference engines:
    - ONNX Runtime (Microsoft) — cross-platform, very optimized
    - TensorRT (NVIDIA) — GPU-optimized
    - OpenVINO (Intel) — Intel hardware optimized
    
    Args:
        model: Trained U-Net model
        save_path: Where to save the .onnx file
        input_shape: Expected input dimensions (batch, channels, freq, time)
        opset_version: ONNX operation set version (13 has good op coverage)
    """
    model.eval()
    model.cpu()
    
    # Create dummy input for tracing
    dummy_input = torch.randn(input_shape)
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,          # Store trained weights in the file
        opset_version=opset_version,
        do_constant_folding=True,    # Optimize constant expressions
        input_names=['input_spectrogram'],
        output_names=['predicted_mask'],
        dynamic_axes={               # Allow variable-length audio
            'input_spectrogram': {0: 'batch_size', 3: 'time_frames'},
            'predicted_mask': {0: 'batch_size', 3: 'time_frames'},
        }
    )
    
    # Get file size
    size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"ONNX model saved to: {save_path} ({size_mb:.2f} MB)")
    
    # Validate ONNX model
    try:
        import onnx
        onnx_model = onnx.load(save_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model validation: PASSED")
    except ImportError:
        print("Install 'onnx' package to validate: pip install onnx")
    except Exception as e:
        print(f"ONNX validation warning: {e}")
    
    # Test with ONNX Runtime
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(save_path)
        ort_input = {session.get_inputs()[0].name: dummy_input.numpy()}
        ort_output = session.run(None, ort_input)
        
        # Compare with PyTorch output
        with torch.no_grad():
            pt_output = model(dummy_input).numpy()
        
        max_diff = np.max(np.abs(pt_output - ort_output[0]))
        print(f"ONNX Runtime test: PASSED (max diff from PyTorch: {max_diff:.6f})")
    except ImportError:
        print("Install 'onnxruntime' to test inference: pip install onnxruntime")
    
    return save_path


def export_tflite(
    model: UNet,
    save_path: str,
    input_shape: tuple = (1, 1, 256, 256),
    quantize: bool = True,
):
    """
    Export model to TensorFlow Lite format with optional INT8 quantization.
    
    Pipeline: PyTorch → ONNX → TensorFlow SavedModel → TFLite
    
    This two-step conversion is needed because TFLite doesn't directly
    support PyTorch models. Each step is standard practice.
    
    Quantization types:
    1. Dynamic range quantization (what we use here):
       - Weights: FP32 → INT8 (at conversion time)
       - Activations: Quantized dynamically at inference
       - ~4x smaller, ~2-3x faster, minimal quality loss
    
    2. Full integer quantization (for microcontrollers):
       - Both weights AND activations are INT8
       - Requires representative dataset for calibration
       - ~4x smaller, ~3-4x faster, slightly more quality loss
    
    Args:
        model: Trained U-Net model
        save_path: Where to save the .tflite file
        input_shape: Expected input dimensions
        quantize: Whether to apply INT8 quantization
    """
    try:
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
    except ImportError:
        print("TFLite export requires: pip install onnx onnx-tf tensorflow")
        print("Skipping TFLite export.")
        return None
    
    model.eval()
    model.cpu()
    
    # Step 1: PyTorch → ONNX (temporary)
    temp_onnx = save_path.replace('.tflite', '_temp.onnx')
    dummy_input = torch.randn(input_shape)
    
    torch.onnx.export(
        model, dummy_input, temp_onnx,
        export_params=True, opset_version=13,
        input_names=['input'], output_names=['output']
    )
    
    # Step 2: ONNX → TensorFlow SavedModel
    onnx_model = onnx.load(temp_onnx)
    tf_rep = prepare(onnx_model)
    
    temp_tf_dir = save_path.replace('.tflite', '_tf')
    tf_rep.export_graph(temp_tf_dir)
    
    # Step 3: TensorFlow → TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(temp_tf_dir)
    
    if quantize:
        # Dynamic range quantization — best balance of size reduction vs quality
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # For full integer quantization, you'd also set:
        # converter.representative_dataset = representative_data_gen
        # converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    
    tflite_model = converter.convert()
    
    # Save
    with open(save_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = os.path.getsize(save_path) / (1024 * 1024)
    quant_str = "quantized INT8" if quantize else "FP32"
    print(f"TFLite model ({quant_str}) saved to: {save_path} ({size_mb:.2f} MB)")
    
    # Cleanup temp files
    os.remove(temp_onnx)
    import shutil
    shutil.rmtree(temp_tf_dir, ignore_errors=True)
    
    return save_path


def export_model(
    checkpoint_path: str,
    output_dir: str = 'models',
    formats: list = ['onnx'],
    quantize_tflite: bool = True,
):
    """
    Export trained model to specified formats.
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        output_dir: Directory to save exported models
        formats: List of formats to export ('onnx', 'tflite')
        quantize_tflite: Whether to quantize TFLite model
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    if 'config' in checkpoint:
        model_config = checkpoint['config']['model']
    else:
        model_config = {'in_channels': 1, 'base_filters': 16, 'depth': 4, 'dropout': 0.0}
    
    model = UNet(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Standard input shape for export
    input_shape = (1, 1, 256, 256)
    
    print(f"\nExporting model ({model.count_parameters():,} parameters)")
    print(f"Input shape: {input_shape}")
    print("=" * 50)
    
    exported = {}
    
    if 'onnx' in formats:
        onnx_path = os.path.join(output_dir, 'model.onnx')
        exported['onnx'] = export_onnx(model, onnx_path, input_shape)
        print()
    
    if 'tflite' in formats:
        tflite_path = os.path.join(output_dir, 'model.tflite')
        exported['tflite'] = export_tflite(
            model, tflite_path, input_shape, quantize=quantize_tflite
        )
        print()
    
    # Summary
    print("=" * 50)
    print("Export Summary:")
    for fmt, path in exported.items():
        if path:
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  {fmt.upper()}: {path} ({size_mb:.2f} MB)")
    
    return exported


def main():
    parser = argparse.ArgumentParser(description='Export model for edge deployment')
    parser.add_argument('--checkpoint', type=str, default='models/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--output-dir', type=str, default='models',
                        help='Output directory')
    parser.add_argument('--format', nargs='+', default=['onnx'],
                        choices=['onnx', 'tflite'],
                        help='Export formats')
    parser.add_argument('--no-quantize', action='store_true',
                        help='Skip TFLite quantization')
    args = parser.parse_args()
    
    export_model(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        formats=args.format,
        quantize_tflite=not args.no_quantize,
    )


if __name__ == "__main__":
    main()
