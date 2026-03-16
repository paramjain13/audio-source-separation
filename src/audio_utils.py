"""
Audio utility functions for source separation.

This module handles the conversion between waveforms and spectrograms,
which is the foundation of our separation pipeline:

    Raw Audio → STFT → Magnitude + Phase → [Model processes magnitude] → Apply Mask → iSTFT → Clean Audio

Key concepts:
- STFT converts time-domain audio into a 2D time-frequency representation
- We separate magnitude (what frequencies are present) from phase (timing of those frequencies)
- The model only predicts a mask on the MAGNITUDE
- We reuse the ORIGINAL PHASE for reconstruction (phase is hard to model but perceptually less critical)
"""

import torch
import numpy as np
import soundfile as sf
from typing import Tuple, Optional


def load_audio(path: str, sample_rate: int = 16000) -> np.ndarray:
    """
    Load an audio file and ensure it's mono at the target sample rate.
    
    Args:
        path: Path to audio file (wav, flac, mp3, etc.)
        sample_rate: Target sample rate in Hz
        
    Returns:
        1D numpy array of audio samples, normalized to [-1, 1]
    """
    audio, sr = sf.read(path, dtype='float32')
    
    # Convert stereo to mono by averaging channels
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    
    # Resample if needed (simple approach — for production, use librosa.resample)
    if sr != sample_rate:
        try:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        except ImportError:
            raise ValueError(
                f"Audio sample rate {sr} != target {sample_rate}. "
                f"Install librosa for resampling: pip install librosa"
            )
    
    # Normalize to [-1, 1]
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val
    
    return audio


def save_audio(path: str, audio: np.ndarray, sample_rate: int = 16000):
    """Save audio array to wav file."""
    # Clip to prevent clipping distortion
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(path, audio, sample_rate)


def compute_stft(
    audio: torch.Tensor,
    n_fft: int = 512,
    hop_length: int = 128,
    win_length: int = 512
) -> torch.Tensor:
    """
    Compute the Short-Time Fourier Transform.
    
    Why these default parameters?
    - n_fft=512: At 16kHz, this gives 257 frequency bins spanning 0-8kHz
      Each bin covers ~31.25 Hz (16000/512). Good resolution for speech.
    - hop_length=128: 8ms hop at 16kHz. This gives ~75% overlap between
      adjacent frames, producing a smooth time representation.
    - win_length=512: 32ms window at 16kHz. Long enough to capture ~2 cycles
      of the lowest male speech fundamental (~85Hz), giving reasonable
      frequency resolution for speech signals.
    
    Args:
        audio: (batch, samples) or (samples,) waveform tensor
        n_fft: FFT size — determines number of frequency bins (n_fft//2 + 1)
        hop_length: Samples between adjacent STFT frames
        win_length: Window size in samples
        
    Returns:
        Complex STFT tensor of shape (batch, freq_bins, time_frames)
    """
    # Ensure batch dimension
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    
    # Hann window — smoothly tapers frame edges to zero, reducing spectral leakage
    # Why Hann? It's the standard choice — good balance of main lobe width
    # (frequency resolution) and side lobe suppression (reduced artifacts)
    window = torch.hann_window(win_length, device=audio.device)
    
    # Compute STFT
    # Output shape: (batch, freq_bins, time_frames) — complex valued
    stft = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        center=True,           # Pad signal so first frame is centered at t=0
        pad_mode='reflect'     # Reflect padding reduces edge artifacts
    )
    
    return stft


def stft_to_mag_phase(stft: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decompose complex STFT into magnitude and phase.
    
    Why separate magnitude and phase?
    - Magnitude tells us HOW MUCH of each frequency is present — this is what
      we want to modify (keep speech frequencies, remove noise frequencies)
    - Phase tells us the TIMING of each frequency component — this is 
      perceptually less important and very hard to model
    - So we predict a mask on magnitude only, and reuse original phase
    
    Args:
        stft: Complex STFT tensor (batch, freq_bins, time_frames)
        
    Returns:
        magnitude: (batch, freq_bins, time_frames) — always positive
        phase: (batch, freq_bins, time_frames) — angle in radians [-π, π]
    """
    magnitude = torch.abs(stft)
    phase = torch.angle(stft)
    return magnitude, phase


def mag_phase_to_stft(magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """
    Reconstruct complex STFT from magnitude and phase.
    
    This is the inverse of stft_to_mag_phase:
        complex = magnitude * e^(j*phase) = magnitude * (cos(phase) + j*sin(phase))
    
    Args:
        magnitude: (batch, freq_bins, time_frames)
        phase: (batch, freq_bins, time_frames)
        
    Returns:
        Complex STFT tensor
    """
    real = magnitude * torch.cos(phase)
    imag = magnitude * torch.sin(phase)
    return torch.complex(real, imag)


def compute_istft(
    stft: torch.Tensor,
    hop_length: int = 128,
    win_length: int = 512,
    length: Optional[int] = None
) -> torch.Tensor:
    """
    Inverse STFT — convert spectrogram back to waveform.
    
    Uses overlap-add synthesis: each reconstructed frame is windowed and
    overlapped with adjacent frames. The overlap-add of Hann windows with
    75% overlap produces a perfect reconstruction (windows sum to 1.0).
    
    Args:
        stft: Complex STFT tensor (batch, freq_bins, time_frames)
        hop_length: Must match the hop_length used in compute_stft
        win_length: Must match the win_length used in compute_stft
        length: Desired output length in samples (trims/pads to match)
        
    Returns:
        Reconstructed waveform (batch, samples)
    """
    n_fft = (stft.shape[-2] - 1) * 2  # Recover n_fft from frequency bins
    window = torch.hann_window(win_length, device=stft.device)
    
    audio = torch.istft(
        stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=length
    )
    
    return audio


def apply_mask(
    mixture_mag: torch.Tensor,
    mask: torch.Tensor,
    mixture_phase: torch.Tensor,
    hop_length: int = 128,
    win_length: int = 512,
    length: Optional[int] = None
) -> torch.Tensor:
    """
    Apply predicted mask to mixture spectrogram and reconstruct audio.
    
    This is the core of mask-based source separation:
    1. Multiply mixture magnitude by the predicted mask
       - Where mask ≈ 1.0: keep that time-frequency bin (speech)
       - Where mask ≈ 0.0: suppress that bin (noise)
    2. Combine masked magnitude with original phase
    3. Inverse STFT to get the separated waveform
    
    Args:
        mixture_mag: Magnitude spectrogram of the noisy mixture
        mask: Predicted mask from U-Net (values in [0, 1])
        mixture_phase: Phase of the noisy mixture (reused as-is)
        hop_length: STFT hop length
        win_length: STFT window length
        length: Desired output waveform length
        
    Returns:
        Separated audio waveform
    """
    # Apply mask to magnitude
    estimated_mag = mixture_mag * mask
    
    # Reconstruct complex STFT using original phase
    estimated_stft = mag_phase_to_stft(estimated_mag, mixture_phase)
    
    # Convert back to waveform
    estimated_audio = compute_istft(
        estimated_stft,
        hop_length=hop_length,
        win_length=win_length,
        length=length
    )
    
    return estimated_audio


def normalize_spectrogram(magnitude: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Log-normalize magnitude spectrogram for model input.
    
    Why log compression?
    - Raw magnitude values have HUGE dynamic range (quiet sounds ~0.001, loud ~1.0)
    - Neural networks work best with values roughly in [-1, 1] range
    - Log compression mimics human loudness perception (Weber-Fechner law)
    - It also makes quiet sounds more visible to the model
    
    Returns:
        normalized: Log-compressed and standardized spectrogram
        mean: Per-sample mean (needed to denormalize)
        std: Per-sample std (needed to denormalize)
    """
    # Log compression (add eps to avoid log(0))
    log_mag = torch.log(magnitude + eps)
    
    # Standardize per sample (zero mean, unit variance)
    mean = log_mag.mean(dim=(-2, -1), keepdim=True)
    std = log_mag.std(dim=(-2, -1), keepdim=True)
    normalized = (log_mag - mean) / (std + eps)
    
    return normalized, mean, std


def denormalize_spectrogram(
    normalized: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Reverse the log-normalization to get back magnitude values.
    
    Returns:
        magnitude: Original-scale magnitude spectrogram
    """
    log_mag = normalized * (std + eps) + mean
    magnitude = torch.exp(log_mag) - eps
    return torch.clamp(magnitude, min=0)  # Magnitude can't be negative
