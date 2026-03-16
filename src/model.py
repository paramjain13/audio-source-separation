"""
U-Net Model for Audio Source Separation

Architecture Overview:
    The U-Net is an encoder-decoder network with skip connections.
    
    For audio source separation, it works like this:
    1. INPUT: Noisy magnitude spectrogram (looks like a 2D image)
    2. ENCODER: Progressively downsamples, capturing high-level patterns
       (e.g., "there's speech here and noise there")
    3. BOTTLENECK: Most compressed representation — captures global context
    4. DECODER: Progressively upsamples back to original resolution
    5. SKIP CONNECTIONS: Pass fine-grained details from encoder to decoder
       (critical for audio quality — without these, output sounds "mushy")
    6. OUTPUT: A soft mask (0 to 1) for each time-frequency bin
       - 1.0 = keep this bin (speech)
       - 0.0 = suppress this bin (noise)

Why U-Net works well for audio:
    - Spectrograms have LOCAL patterns (harmonics, formants) → convolutions capture these
    - Source separation needs both GLOBAL context (what type of sound) and LOCAL detail 
      (exact frequency bins) → encoder-decoder + skip connections provide both
    - Mask prediction is essentially a per-pixel binary decision → similar to image segmentation

Key design choices explained inline below.
"""

import torch
import torch.nn as nn
from typing import List


class ConvBlock(nn.Module):
    """
    Double convolution block — the basic building block of U-Net.
    
    Each block applies:
        Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    
    Why double convolution?
    - First conv captures simple patterns (edges, frequency bands)
    - Second conv combines those into more complex features
    - BatchNorm stabilizes training and acts as mild regularization
    - ReLU introduces nonlinearity (essential for learning complex mappings)
    
    Why 3x3 kernels?
    - Small enough to be efficient, large enough to capture local patterns
    - A 3x3 kernel on a spectrogram covers ~3 time frames × 3 frequency bins
    - At our STFT settings: ~24ms of time × ~94Hz of frequency — good for 
      capturing speech formant transitions
    """
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # Optional dropout for regularization
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.conv(x))


class Encoder(nn.Module):
    """
    U-Net Encoder — progressively downsamples the spectrogram.
    
    At each level:
    1. ConvBlock extracts features at current resolution
    2. MaxPool2d halves spatial dimensions (both time and frequency)
    
    This creates a feature pyramid:
    Level 0: Full resolution, 16 channels — captures fine details (individual harmonics)
    Level 1: Half resolution, 32 channels — captures medium patterns (formant shapes)
    Level 2: Quarter resolution, 64 channels — captures broader patterns (speech vs noise regions)  
    Level 3: 1/8 resolution, 128 channels — captures high-level context (source characteristics)
    
    Why MaxPool and not strided convolution?
    - MaxPool is parameter-free and picks the strongest activation
    - For spectrograms, the strongest activation in a local region is usually
      the most informative (e.g., the peak of a harmonic)
    """
    
    def __init__(self, in_channels: int, base_filters: int, depth: int, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        channels = in_channels
        for i in range(depth):
            out_channels = base_filters * (2 ** i)  # 16, 32, 64, 128
            self.blocks.append(ConvBlock(channels, out_channels, dropout if i >= 2 else 0.0))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            channels = out_channels
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Returns:
            x: Downsampled output for the bottleneck
            skip_connections: List of feature maps at each level (used by decoder)
        """
        skip_connections = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            skip_connections.append(x)  # Save BEFORE pooling — full resolution features
            x = pool(x)
        return x, skip_connections


class Decoder(nn.Module):
    """
    U-Net Decoder — progressively upsamples back to original resolution.
    
    At each level:
    1. ConvTranspose2d doubles spatial dimensions (learnable upsampling)
    2. CONCATENATE with skip connection from encoder (this is the key innovation!)
    3. ConvBlock processes the combined features
    
    Why skip connections matter for audio:
        Without skip connections, the decoder must reconstruct fine spectral details
        (exact harmonic positions, noise floor characteristics) from a highly compressed
        bottleneck. This is extremely difficult and results in "mushy" or "watery" 
        sounding audio — a common artifact in audio ML.
        
        Skip connections pass the fine-grained spectral details directly from encoder 
        to decoder. The decoder then just needs to learn WHICH details to keep (speech) 
        and which to suppress (noise), rather than reconstructing them from scratch.
    
    Why ConvTranspose2d and not simple upsampling?
        ConvTranspose2d learns how to upsample, which can produce smoother results
        than nearest-neighbor or bilinear interpolation. For spectrograms, learned
        upsampling better preserves harmonic structure.
    """
    
    def __init__(self, base_filters: int, depth: int, dropout: float = 0.0):
        super().__init__()
        self.upconvs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        
        for i in range(depth - 1, -1, -1):  # Reverse order: 128→64→32→16
            in_ch = base_filters * (2 ** (i + 1)) if i < depth - 1 else base_filters * (2 ** depth)
            out_ch = base_filters * (2 ** i)
            
            self.upconvs.append(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
            )
            # Input channels = out_ch (from upconv) + out_ch (from skip connection)
            self.blocks.append(
                ConvBlock(out_ch * 2, out_ch, dropout if i >= 2 else 0.0)
            )
    
    def forward(self, x: torch.Tensor, skip_connections: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: Bottleneck output
            skip_connections: From encoder, in order [level0, level1, level2, level3]
                              We use them in reverse: level3 first, level0 last
        """
        for i, (upconv, block) in enumerate(zip(self.upconvs, self.blocks)):
            x = upconv(x)
            
            # Get corresponding skip connection (reverse order)
            skip = skip_connections[-(i + 1)]
            
            # Handle size mismatches (can happen due to odd dimensions during pooling)
            # Crop skip connection to match upsampled size
            if x.shape != skip.shape:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = nn.functional.pad(x, [
                    diff_w // 2, diff_w - diff_w // 2,
                    diff_h // 2, diff_h - diff_h // 2
                ])
            
            # Concatenate along channel dimension
            # This is THE key operation — combines upsampled features with 
            # fine-grained encoder features
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        
        return x


class UNet(nn.Module):
    """
    Complete U-Net for audio source separation.
    
    Input:  Normalized magnitude spectrogram — shape (batch, 1, freq_bins, time_frames)
    Output: Predicted soft mask — shape (batch, 1, freq_bins, time_frames), values in [0, 1]
    
    The mask is applied element-wise to the mixture magnitude spectrogram:
        estimated_speech_mag = mixture_mag * mask
    
    Total parameters with default settings: ~2M (suitable for edge deployment)
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        base_filters: int = 16,
        depth: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.encoder = Encoder(in_channels, base_filters, depth, dropout)
        
        # Bottleneck — the most compressed representation
        # This captures the highest-level understanding of the input
        bottleneck_channels = base_filters * (2 ** depth)  # 256 with default settings
        self.bottleneck = ConvBlock(
            base_filters * (2 ** (depth - 1)),  # 128 → 256
            bottleneck_channels,
            dropout=dropout
        )
        
        self.decoder = Decoder(base_filters, depth, dropout)
        
        # Final 1x1 convolution to produce single-channel mask
        # 1x1 conv = per-pixel linear transformation (no spatial context)
        # Sigmoid squashes output to [0, 1] range for mask
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_filters, 1, kernel_size=1),
            nn.Sigmoid()  # Ensures mask values are between 0 and 1
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Normalized magnitude spectrogram (batch, 1, freq_bins, time_frames)
            
        Returns:
            mask: Predicted separation mask (batch, 1, freq_bins, time_frames)
        """
        # Encoder: extract multi-scale features
        enc_out, skip_connections = self.encoder(x)
        
        # Bottleneck: process most compressed representation
        bottleneck = self.bottleneck(enc_out)
        
        # Decoder: upsample and combine with skip connections
        decoded = self.decoder(bottleneck, skip_connections)
        
        # Final mask prediction
        mask = self.final_conv(decoded)
        
        return mask
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(config: dict) -> UNet:
    """Create model from config dictionary."""
    model = UNet(
        in_channels=config.get('in_channels', 1),
        base_filters=config.get('base_filters', 16),
        depth=config.get('depth', 4),
        dropout=config.get('dropout', 0.1)
    )
    return model


# Quick test
if __name__ == "__main__":
    model = UNet(in_channels=1, base_filters=16, depth=4)
    print(f"Total parameters: {model.count_parameters():,}")
    
    # Test with a sample spectrogram
    # Simulating: 2-second audio at 16kHz, n_fft=512, hop=128
    # freq_bins = 512//2 + 1 = 257, time_frames = 32000//128 + 1 ≈ 251
    # Pad to nearest multiple of 16 (2^depth) for clean pooling: 256 x 256
    dummy_input = torch.randn(2, 1, 256, 256)
    mask = model(dummy_input)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {mask.shape}")
    print(f"Mask range:   [{mask.min().item():.4f}, {mask.max().item():.4f}]")
