"""
Demo Notebook for Real-Time Audio Source Separation
====================================================

This notebook demonstrates the complete pipeline:
1. Generate synthetic training data
2. Train the U-Net model
3. Visualize spectrograms and masks
4. Run inference on test audio
5. Evaluate separation quality
6. Export model for edge deployment

To run in Google Colab:
    1. Upload this project to Google Drive or clone from GitHub
    2. Run cells in order
    
To convert to .ipynb:
    pip install jupytext
    jupytext --to notebook notebooks/demo.py
"""

# %% [markdown]
# # Real-Time Audio Source Separation with U-Net
# 
# This notebook demonstrates a complete audio source separation pipeline
# that separates speech from background noise using a U-Net neural network.

# %% Setup and imports
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), 'src'))
# If running from project root:
sys.path.insert(0, 'src')

import torch
import numpy as np
import matplotlib.pyplot as plt
import yaml

from model import UNet
from dataset import SyntheticSeparationDataset, create_dataloaders
from audio_utils import (
    compute_stft, stft_to_mag_phase, mag_phase_to_stft,
    compute_istft, normalize_spectrogram, save_audio
)
from evaluate import evaluate_separation, si_sdr
from train import train, CombinedLoss

# Check device
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
    print("Using Apple Silicon (MPS)")
else:
    device = torch.device('cpu')
    print("Using CPU")

# %% [markdown]
# ## 1. Understanding the Data Pipeline
# 
# Let's visualize what happens at each stage of the audio processing pipeline.

# %% Generate a sample and visualize
dataset = SyntheticSeparationDataset(num_samples=10, seed=42)
sample = dataset[0]

print("Sample contents:")
for key, val in sample.items():
    if isinstance(val, torch.Tensor):
        print(f"  {key}: shape={val.shape}, dtype={val.dtype}")

# %% Visualize spectrograms
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Mixture spectrogram (what the model sees as input)
im0 = axes[0, 0].imshow(
    sample['mixture_mag'][0].numpy()[:128, :128],  # Show subset for clarity
    aspect='auto', origin='lower', cmap='magma'
)
axes[0, 0].set_title('Mixture Magnitude Spectrogram (Normalized)')
axes[0, 0].set_xlabel('Time Frame')
axes[0, 0].set_ylabel('Frequency Bin')
plt.colorbar(im0, ax=axes[0, 0])

# Ideal mask (what the model should predict)
im1 = axes[0, 1].imshow(
    sample['ideal_mask'][0].numpy()[:128, :128],
    aspect='auto', origin='lower', cmap='viridis', vmin=0, vmax=1
)
axes[0, 1].set_title('Ideal Ratio Mask (Target)')
axes[0, 1].set_xlabel('Time Frame')
axes[0, 1].set_ylabel('Frequency Bin')
plt.colorbar(im1, ax=axes[0, 1])

# Mixture waveform
axes[1, 0].plot(sample['mixture_audio'].numpy()[:4000], linewidth=0.5)
axes[1, 0].set_title('Mixture Waveform (Time Domain)')
axes[1, 0].set_xlabel('Sample')
axes[1, 0].set_ylabel('Amplitude')
axes[1, 0].set_ylim(-1, 1)

# Clean waveform
axes[1, 1].plot(sample['clean_audio'].numpy()[:4000], linewidth=0.5, color='green')
axes[1, 1].set_title('Clean Speech Waveform (Target)')
axes[1, 1].set_xlabel('Sample')
axes[1, 1].set_ylabel('Amplitude')
axes[1, 1].set_ylim(-1, 1)

plt.tight_layout()
plt.savefig('outputs/data_pipeline_visualization.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved visualization to outputs/data_pipeline_visualization.png")

# %% [markdown]
# ## 2. Model Architecture
# 
# Let's inspect the U-Net model and verify input/output shapes.

# %% Create and inspect model
model = UNet(in_channels=1, base_filters=16, depth=4, dropout=0.1)
print(f"Total trainable parameters: {model.count_parameters():,}")
print(f"\nModel architecture:\n{model}")

# Test forward pass
dummy = torch.randn(2, 1, 256, 256)
with torch.no_grad():
    output = model(dummy)
print(f"\nInput shape:  {dummy.shape}")
print(f"Output shape: {output.shape}")
print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")

# %% [markdown]
# ## 3. Training
# 
# Train the model on synthetic data. Adjust settings based on your hardware.

# %% Load config and adjust for quick training
config = {
    'audio': {
        'sample_rate': 16000,
        'n_fft': 512,
        'hop_length': 128,
        'win_length': 512,
        'segment_length': 32000,
    },
    'model': {
        'in_channels': 1,
        'base_filters': 16,
        'depth': 4,
        'dropout': 0.1,
    },
    'training': {
        'batch_size': 8,        # Reduce if OOM
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'epochs': 20,           # Increase for better results
        'early_stopping_patience': 5,
        'scheduler_patience': 3,
        'scheduler_factor': 0.5,
        'loss_weights': {
            'l1_spec': 0.7,
            'si_sdr': 0.3,
        },
    },
    'data': {
        'snr_range': [-5, 20],
        'num_train': 500,       # Increase for better results (2000+)
        'num_val': 100,
        'num_test': 50,
        'noise_types': ['white', 'babble', 'traffic', 'music', 'cafe'],
    },
}

print("Training config:")
print(f"  Batch size: {config['training']['batch_size']}")
print(f"  Learning rate: {config['training']['learning_rate']}")
print(f"  Training samples: {config['data']['num_train']}")
print(f"  Epochs: {config['training']['epochs']}")
print(f"  Device: {device}")

# %% Train the model
model, history = train(config)

# %% Plot training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Loss curves
train_losses = [h['total'] for h in history['train']]
val_losses = [h['total'] for h in history['val']]
epochs = range(1, len(train_losses) + 1)

ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training & Validation Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

# SI-SDR curve
val_sisdr = [h.get('val_si_sdr', 0) for h in history['val']]
ax2.plot(epochs, val_sisdr, 'g-', label='Val SI-SDR')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('SI-SDR (dB)')
ax2.set_title('Validation SI-SDR (higher is better)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/training_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 4. Inference & Evaluation
# 
# Run the trained model on test samples and visualize the results.

# %% Load best model and run inference
checkpoint = torch.load('models/best_model.pth', map_location=device, weights_only=False)
model = UNet(**config['model']).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Generate test sample
test_dataset = SyntheticSeparationDataset(num_samples=5, seed=999)

# %% Run separation on a test sample
sample = test_dataset[0]
mixture_mag = sample['mixture_mag'].unsqueeze(0).to(device)

with torch.no_grad():
    predicted_mask = model(mixture_mag)

# Reconstruct audio
predicted_mask_np = predicted_mask.squeeze().cpu()
mixture_mag_raw = sample['mixture_mag_raw']
mixture_phase = sample['mixture_phase']

# Apply mask
estimated_mag = mixture_mag_raw * predicted_mask_np
estimated_stft = mag_phase_to_stft(
    estimated_mag.squeeze(0),
    mixture_phase.squeeze(0)
)
# Add batch dim for istft
estimated_audio = compute_istft(
    estimated_stft.unsqueeze(0),
    hop_length=128, win_length=512,
    length=sample['clean_audio'].shape[-1]
).squeeze()

# %% Evaluate
metrics = evaluate_separation(
    estimated_audio, sample['clean_audio'],
    sample_rate=16000, compute_perceptual=False
)
input_metrics = evaluate_separation(
    sample['mixture_audio'], sample['clean_audio'],
    sample_rate=16000, compute_perceptual=False
)

print("Separation Quality:")
print(f"  {'Metric':<15} {'Input':>10} {'Output':>10} {'Improvement':>12}")
print(f"  {'-'*47}")
for metric in ['SDR', 'SI-SDR']:
    inp = input_metrics[metric]
    out = metrics[metric]
    print(f"  {metric:<15} {inp:>10.2f} {out:>10.2f} {out-inp:>+12.2f} dB")

# %% Visualize separation results
fig, axes = plt.subplots(3, 2, figsize=(14, 12))

# Spectrograms
freq_show = 128
time_show = 128

axes[0, 0].imshow(mixture_mag_raw[0].numpy()[:freq_show, :time_show],
                   aspect='auto', origin='lower', cmap='magma')
axes[0, 0].set_title('Input: Mixture Spectrogram')

axes[0, 1].imshow(sample['ideal_mask'][0].numpy()[:freq_show, :time_show],
                   aspect='auto', origin='lower', cmap='viridis', vmin=0, vmax=1)
axes[0, 1].set_title('Target: Ideal Mask')

axes[1, 0].imshow(predicted_mask_np[0].numpy()[:freq_show, :time_show],
                   aspect='auto', origin='lower', cmap='viridis', vmin=0, vmax=1)
axes[1, 0].set_title('Predicted Mask')

axes[1, 1].imshow(estimated_mag[0].numpy()[:freq_show, :time_show],
                   aspect='auto', origin='lower', cmap='magma')
axes[1, 1].set_title('Output: Separated Spectrogram')

# Waveforms
t = np.arange(min(4000, len(sample['mixture_audio']))) / 16000

axes[2, 0].plot(t, sample['mixture_audio'].numpy()[:4000], 'b', linewidth=0.5, alpha=0.7, label='Mixture')
axes[2, 0].plot(t, sample['clean_audio'].numpy()[:4000], 'g', linewidth=0.5, alpha=0.7, label='Clean')
axes[2, 0].set_title('Input: Mixture vs Clean')
axes[2, 0].legend()
axes[2, 0].set_xlabel('Time (s)')

axes[2, 1].plot(t, estimated_audio.numpy()[:4000], 'r', linewidth=0.5, alpha=0.7, label='Separated')
axes[2, 1].plot(t, sample['clean_audio'].numpy()[:4000], 'g', linewidth=0.5, alpha=0.7, label='Clean')
axes[2, 1].set_title('Output: Separated vs Clean')
axes[2, 1].legend()
axes[2, 1].set_xlabel('Time (s)')

for ax in axes.flat:
    if ax.get_xlabel() == '':
        ax.set_xlabel('Time Frame')
        ax.set_ylabel('Frequency Bin')

plt.tight_layout()
plt.savefig('outputs/separation_results.png', dpi=150, bbox_inches='tight')
plt.show()

# %% Save audio outputs
os.makedirs('outputs', exist_ok=True)
save_audio('outputs/mixture.wav', sample['mixture_audio'].numpy(), 16000)
save_audio('outputs/clean_reference.wav', sample['clean_audio'].numpy(), 16000)
save_audio('outputs/separated.wav', estimated_audio.numpy(), 16000)
print("Audio files saved to outputs/")

# %% [markdown]
# ## 5. Model Export for Edge Deployment
# 
# Export the trained model to ONNX for deployment on edge devices.

# %% Export to ONNX
from export_model import export_onnx

model.cpu()
export_onnx(model, 'models/model.onnx', input_shape=(1, 1, 256, 256))

# %% [markdown]
# ## Summary
# 
# This project demonstrates:
# 1. **Audio DSP**: STFT-based feature extraction for audio ML
# 2. **Mask-based separation**: U-Net predicts a soft mask on the magnitude spectrogram
# 3. **Combined loss**: L1 spectrogram + SI-SDR waveform loss for better quality
# 4. **Real-time capability**: Streaming inference with overlap-add
# 5. **Edge deployment**: ONNX/TFLite export with quantization
