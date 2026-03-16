"""
Evaluation Metrics for Audio Source Separation

These are the standard metrics used in audio ML research and the ones
Bose will expect you to know. Each measures a different aspect of quality.

Key metrics:
    - SDR (Signal-to-Distortion Ratio): Overall separation quality in dB
    - SI-SDR (Scale-Invariant SDR): More robust version, ignores volume differences
    - PESQ: Perceptual quality score (correlates with human listening tests)
    - STOI: Speech intelligibility (can a human understand the words?)

Interview tip: Know what each measures, when to use which, and their limitations.
"""

import torch
import numpy as np
from typing import Dict, Optional


def si_sdr(estimated: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-Invariant Signal-to-Distortion Ratio (SI-SDR).
    
    THE most commonly used metric in source separation research.
    
    Why scale-invariant?
        Regular SDR penalizes volume differences. If your model outputs speech
        at half the volume, SDR says it's bad — but perceptually it sounds fine,
        just quieter. SI-SDR removes this volume sensitivity by first finding
        the optimal scaling factor.
    
    Formula:
        1. Project estimated onto target: s_target = <est, target> * target / ||target||^2
        2. Compute noise: e_noise = estimated - s_target
        3. SI-SDR = 10 * log10(||s_target||^2 / ||e_noise||^2)
    
    Interpretation:
        - Higher is better
        - 0 dB: Signal and noise have equal power (bad)
        - 10 dB: Signal is 10x stronger than noise (decent)
        - 20 dB: Signal is 100x stronger than noise (good)
        - Improvement over input SI-SDR matters more than absolute value
    
    Args:
        estimated: Estimated (separated) signal, shape (batch, samples) or (samples,)
        target: Target (clean) signal, same shape
        
    Returns:
        SI-SDR in dB (scalar or per-batch)
    """
    if estimated.dim() == 1:
        estimated = estimated.unsqueeze(0)
        target = target.unsqueeze(0)
    
    # Zero-mean normalization (removes DC offset)
    estimated = estimated - estimated.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    
    # Step 1: Optimal rescaling
    # s_target = (<est, target> / <target, target>) * target
    dot = torch.sum(estimated * target, dim=-1, keepdim=True)
    s_target = dot * target / (torch.sum(target ** 2, dim=-1, keepdim=True) + eps)
    
    # Step 2: Noise (everything in estimated that doesn't match target)
    e_noise = estimated - s_target
    
    # Step 3: Ratio in dB
    si_sdr_value = 10 * torch.log10(
        torch.sum(s_target ** 2, dim=-1) / (torch.sum(e_noise ** 2, dim=-1) + eps) + eps
    )
    
    return si_sdr_value


def sdr(estimated: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Signal-to-Distortion Ratio (SDR).
    
    Simpler than SI-SDR — just measures the ratio of signal power to error power.
    
    SDR = 10 * log10(||target||^2 / ||target - estimated||^2)
    
    Limitation: Sensitive to scaling. If estimated = 2 * target, SDR is poor
    even though the separation is perfect (just louder).
    
    Args:
        estimated: Separated signal
        target: Clean reference signal
        
    Returns:
        SDR in dB
    """
    if estimated.dim() == 1:
        estimated = estimated.unsqueeze(0)
        target = target.unsqueeze(0)
    
    noise = target - estimated
    
    sdr_value = 10 * torch.log10(
        torch.sum(target ** 2, dim=-1) / (torch.sum(noise ** 2, dim=-1) + eps) + eps
    )
    
    return sdr_value


def spectral_snr(
    estimated: torch.Tensor, 
    target: torch.Tensor,
    n_fft: int = 512,
    hop_length: int = 128,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Spectral Signal-to-Noise Ratio.
    
    Computes SNR in the frequency domain, which can reveal frequency-specific
    issues that time-domain metrics miss. For example, your model might be
    great at removing low-frequency noise but terrible at high frequencies —
    this metric helps diagnose that.
    
    Args:
        estimated: Separated signal
        target: Clean reference signal
        
    Returns:
        Average spectral SNR in dB
    """
    if estimated.dim() == 1:
        estimated = estimated.unsqueeze(0)
        target = target.unsqueeze(0)
    
    window = torch.hann_window(n_fft, device=estimated.device)
    
    est_stft = torch.stft(estimated, n_fft, hop_length, window=window, return_complex=True)
    tgt_stft = torch.stft(target, n_fft, hop_length, window=window, return_complex=True)
    
    est_mag = torch.abs(est_stft)
    tgt_mag = torch.abs(tgt_stft)
    
    noise_mag = tgt_mag - est_mag
    
    snr = 10 * torch.log10(
        torch.mean(tgt_mag ** 2, dim=(-2, -1)) / 
        (torch.mean(noise_mag ** 2, dim=(-2, -1)) + eps) + eps
    )
    
    return snr


def compute_pesq(estimated: np.ndarray, target: np.ndarray, sample_rate: int = 16000) -> float:
    """
    Perceptual Evaluation of Speech Quality (PESQ).
    
    PESQ is an ITU standard (P.862) that models human perception of speech quality.
    It compares the degraded signal to the reference and outputs a score.
    
    Score range: -0.5 to 4.5
        - 1.0: Bad quality
        - 2.0: Poor quality  
        - 3.0: Fair quality
        - 4.0: Good quality
        - 4.5: Excellent quality
    
    Why it matters: SDR/SI-SDR are purely mathematical — they don't account
    for psychoacoustic effects. PESQ does, making it better correlated with
    actual human listening test results.
    
    Limitation: Only defined for speech at 8kHz or 16kHz. Can't use for music.
    
    Requires: pip install pesq
    """
    try:
        from pesq import pesq
        score = pesq(sample_rate, target, estimated, 'wb')  # 'wb' = wideband (16kHz)
        return score
    except ImportError:
        print("PESQ not available. Install with: pip install pesq")
        return float('nan')
    except Exception as e:
        print(f"PESQ computation failed: {e}")
        return float('nan')


def compute_stoi(estimated: np.ndarray, target: np.ndarray, sample_rate: int = 16000) -> float:
    """
    Short-Time Objective Intelligibility (STOI).
    
    Measures how intelligible (understandable) the speech is.
    
    Score range: 0 to 1
        - 0.0: Completely unintelligible
        - 0.6: Roughly intelligible
        - 0.8: Good intelligibility
        - 1.0: Perfect intelligibility
    
    Why it matters: A signal can sound "clean" (high PESQ) but still be hard
    to understand if important consonants are smeared. STOI specifically
    measures intelligibility, which is critical for Bose hearing augmentation.
    
    Requires: pip install pystoi
    """
    try:
        from pystoi import stoi
        score = stoi(target, estimated, sample_rate, extended=False)
        return score
    except ImportError:
        print("STOI not available. Install with: pip install pystoi")
        return float('nan')
    except Exception as e:
        print(f"STOI computation failed: {e}")
        return float('nan')


def evaluate_separation(
    estimated: torch.Tensor,
    target: torch.Tensor,
    sample_rate: int = 16000,
    compute_perceptual: bool = True
) -> Dict[str, float]:
    """
    Compute all evaluation metrics for a separated audio signal.
    
    Args:
        estimated: Separated signal (1D tensor or numpy array)
        target: Clean reference signal
        sample_rate: Audio sample rate
        compute_perceptual: Whether to compute PESQ/STOI (slower)
        
    Returns:
        Dictionary of metric names and values
    """
    # Ensure tensors
    if isinstance(estimated, np.ndarray):
        estimated = torch.from_numpy(estimated).float()
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target).float()
    
    # Match lengths
    min_len = min(estimated.shape[-1], target.shape[-1])
    estimated = estimated[..., :min_len]
    target = target[..., :min_len]
    
    metrics = {
        'SDR': sdr(estimated, target).mean().item(),
        'SI-SDR': si_sdr(estimated, target).mean().item(),
        'Spectral_SNR': spectral_snr(estimated, target).mean().item(),
    }
    
    if compute_perceptual:
        est_np = estimated.squeeze().numpy()
        tgt_np = target.squeeze().numpy()
        metrics['PESQ'] = compute_pesq(est_np, tgt_np, sample_rate)
        metrics['STOI'] = compute_stoi(est_np, tgt_np, sample_rate)
    
    return metrics


# Quick test
if __name__ == "__main__":
    # Test with synthetic signals
    torch.manual_seed(42)
    clean = torch.randn(16000)  # 1 second of "clean" audio
    noise = torch.randn(16000) * 0.3  # noise at ~10dB SNR
    mixture = clean + noise
    
    # If model perfectly separated, SI-SDR should be high
    perfect_metrics = evaluate_separation(clean, clean, compute_perceptual=False)
    print("Perfect separation:", {k: f"{v:.2f}" for k, v in perfect_metrics.items()})
    
    # Mixture vs clean — shows what we start with
    input_metrics = evaluate_separation(mixture, clean, compute_perceptual=False)
    print("Input (no separation):", {k: f"{v:.2f}" for k, v in input_metrics.items()})
    
    # Partially separated (remove half the noise)
    partial = clean + noise * 0.5
    partial_metrics = evaluate_separation(partial, clean, compute_perceptual=False)
    print("Partial separation:", {k: f"{v:.2f}" for k, v in partial_metrics.items()})
