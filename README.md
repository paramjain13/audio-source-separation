# Real-Time Audio Source Separation System

A deep learning system for separating speech from background noise using a **U-Net architecture** operating on spectrograms. Designed for real-time inference on edge devices.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This project implements a **mask-based audio source separation** system that:
- Takes a noisy audio mixture as input
- Predicts a spectral mask using a U-Net neural network
- Applies the mask to isolate clean speech from background noise
- Exports the trained model to **ONNX** and **TFLite** for edge deployment

### Pipeline

```
Raw Audio → STFT → Magnitude Spectrogram → U-Net → Predicted Mask → Apply Mask → iSTFT → Clean Audio
```

## Architecture

### Why U-Net for Audio Source Separation?

U-Net was originally designed for biomedical image segmentation, but it works exceptionally well for audio because:

1. **Encoder-Decoder Structure**: The encoder captures high-level context (what type of sound), while the decoder reconstructs fine-grained details (exact frequency patterns)
2. **Skip Connections**: These preserve low-level spectral details that would otherwise be lost during downsampling — critical for audio quality
3. **Mask Prediction**: The network outputs a mask (values 0-1) for each time-frequency bin, indicating how much of that bin belongs to speech vs noise

### Model Architecture

```
Input: Magnitude Spectrogram (1 x F x T)
    │
    ├── Encoder Block 1: Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU → MaxPool
    │   (1 → 16 channels, F/2 x T/2)
    │
    ├── Encoder Block 2: Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU → MaxPool
    │   (16 → 32 channels, F/4 x T/4)
    │
    ├── Encoder Block 3: Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU → MaxPool
    │   (32 → 64 channels, F/8 x T/8)
    │
    ├── Encoder Block 4: Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU → MaxPool
    │   (64 → 128 channels, F/16 x T/16)
    │
    ├── Bottleneck: Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    │   (128 → 256 channels)
    │
    ├── Decoder Block 4: ConvTranspose2d → Concat(skip) → Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    │   (256+128 → 128 channels)
    │
    ├── Decoder Block 3: ConvTranspose2d → Concat(skip) → Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    │   (128+64 → 64 channels)
    │
    ├── Decoder Block 2: ConvTranspose2d → Concat(skip) → Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    │   (64+32 → 32 channels)
    │
    ├── Decoder Block 1: ConvTranspose2d → Concat(skip) → Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    │   (32+16 → 16 channels)
    │
    └── Output: Conv2d(16 → 1) → Sigmoid
        (1 x F x T) — Predicted Mask [0, 1]
```

## Project Structure

```
audio-source-separation/
├── src/
│   ├── dataset.py          # Audio dataset loading and preprocessing
│   ├── model.py            # U-Net architecture
│   ├── audio_utils.py      # STFT, iSTFT, spectrogram utilities
│   ├── train.py            # Training loop with validation
│   ├── evaluate.py         # Evaluation metrics (SDR, SI-SDR, PESQ, STOI)
│   ├── inference.py        # Run separation on new audio files
│   └── export_model.py     # Export to ONNX and TFLite
├── configs/
│   └── config.yaml         # All hyperparameters and settings
├── notebooks/
│   └── demo.ipynb          # Interactive demo notebook (Colab-ready)
├── data/                   # Dataset directory (auto-downloaded)
├── models/                 # Saved model checkpoints
├── outputs/                # Separated audio outputs
├── requirements.txt
└── README.md
```

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/audio-source-separation.git
cd audio-source-separation
pip install -r requirements.txt
```

### Train

```bash
python src/train.py --config configs/config.yaml
```

### Inference

```bash
python src/inference.py --input path/to/noisy_audio.wav --output outputs/clean.wav --checkpoint models/best_model.pth
```

### Export for Edge Deployment

```bash
python src/export_model.py --checkpoint models/best_model.pth --format onnx tflite
```

## Key Concepts for Interview Discussion

### 1. Why Mask-Based Separation?
Instead of directly predicting clean audio, we predict a **soft mask** (values between 0 and 1) for each time-frequency bin. This is more stable to train and produces fewer artifacts because we're filtering the original signal rather than generating new content.

### 2. Why STFT Domain?
Working in the STFT (spectrogram) domain lets us treat audio as a 2D image, leveraging powerful CNN architectures. The time-frequency representation also aligns with how different sound sources occupy different frequency regions.

### 3. Why U-Net Specifically?
Skip connections are critical for audio quality. Without them, the decoder must reconstruct fine spectral details from a compressed bottleneck — this produces "mushy" audio. Skip connections pass these details directly from encoder to decoder.

### 4. Real-Time Considerations
- Causal processing: only uses current and past frames (no future look-ahead)
- Streaming mode: processes fixed-size chunks with overlap-add
- Model size: ~2M parameters, suitable for edge deployment after compression

## Training Details

- **Dataset**: Synthetically mixed clean speech + noise at various SNR levels (-5 to 20 dB)
- **Loss Function**: Combined L1 loss on masked spectrogram + SI-SDR loss on reconstructed waveform
- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-5)
- **Training**: 50 epochs, batch size 16, early stopping on validation SI-SDR

## Evaluation Metrics

| Metric | Description | Our Result |
|--------|-------------|------------|
| SDR | Signal-to-Distortion Ratio | Measures overall separation quality |
| SI-SDR | Scale-Invariant SDR | Scale-independent version, more robust |
| PESQ | Perceptual Evaluation of Speech Quality | Correlates with human perception |
| STOI | Short-Time Objective Intelligibility | Measures speech intelligibility |

## Edge Deployment

The trained model is exported to:
- **ONNX**: For cross-platform deployment and optimization
- **TFLite**: For mobile and embedded devices (quantized INT8)

Post-training quantization reduces model size by ~75% with minimal quality degradation.

## References

- Jansson et al., "Singing Voice Separation with Deep U-Net Convolutional Networks" (2017)
- Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015)
- Luo & Mesgarani, "Conv-TasNet" (2019)
- Le Roux et al., "SDR – Half-Baked or Well Done?" (2019)

## License

MIT License
