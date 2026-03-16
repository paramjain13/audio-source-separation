"""
Dataset module for audio source separation.

Since we need paired (clean, noisy) audio for supervised training, we create
synthetic mixtures by adding noise to clean speech at various Signal-to-Noise
Ratios (SNR). This is the standard approach in speech enhancement research.

Pipeline:
    1. Load clean speech audio
    2. Load or generate noise audio  
    3. Mix at a random SNR level: mixture = clean + noise * scale_factor
    4. Compute STFT of mixture and clean
    5. Create the "ideal" mask: mask = clean_mag / (mixture_mag + eps)
    6. Return (mixture_spectrogram, ideal_mask, mixture_phase, clean_audio)

The model learns to predict the ideal mask from the mixture spectrogram.

SNR (Signal-to-Noise Ratio) explained:
    - SNR = 20 dB: Clean audio is 10x louder than noise (easy case)
    - SNR = 0 dB:  Clean audio and noise are equally loud (moderate)
    - SNR = -5 dB: Noise is louder than the clean audio (hard case)
    
    Training across a range (-5 to 20 dB) makes the model robust to
    different real-world conditions.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from typing import Optional, Tuple, Dict
from pathlib import Path

from audio_utils import compute_stft, stft_to_mag_phase, normalize_spectrogram


class SyntheticSeparationDataset(Dataset):
    """
    Generates synthetic speech + noise mixtures for training.
    
    For simplicity and to run without downloading large datasets, this
    generates synthetic signals. For real training, replace the audio
    generation methods with loading from actual speech/noise datasets
    (e.g., LibriSpeech for speech, DEMAND for noise).
    """
    
    def __init__(
        self,
        num_samples: int = 2000,
        segment_length: int = 32000,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512,
        snr_range: Tuple[float, float] = (-5.0, 20.0),
        seed: Optional[int] = None,
        use_real_data: bool = False,
        clean_dir: Optional[str] = None,
        noise_dir: Optional[str] = None,
    ):
        """
        Args:
            num_samples: Number of synthetic mixtures to generate per epoch
            segment_length: Audio length in samples (32000 = 2 seconds at 16kHz)
            sample_rate: Audio sample rate
            n_fft: FFT size for STFT
            hop_length: STFT hop length
            win_length: STFT window length
            snr_range: (min_snr, max_snr) in dB for random mixing
            seed: Random seed for reproducibility
            use_real_data: If True, load from clean_dir and noise_dir
            clean_dir: Path to directory of clean speech wav files
            noise_dir: Path to directory of noise wav files
        """
        self.num_samples = num_samples
        self.segment_length = segment_length
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.snr_range = snr_range
        self.use_real_data = use_real_data
        
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        else:
            self.rng = np.random.RandomState()
        
        # Load real data file lists if available
        self.clean_files = []
        self.noise_files = []
        if use_real_data and clean_dir and noise_dir:
            self.clean_files = sorted(Path(clean_dir).glob("*.wav"))
            self.noise_files = sorted(Path(noise_dir).glob("*.wav"))
            if not self.clean_files or not self.noise_files:
                print("Warning: No wav files found. Falling back to synthetic data.")
                self.use_real_data = False

        # Pre-compute target spectrogram dimensions for padding
        # We need dimensions to be divisible by 2^depth (16) for clean U-Net pooling
        num_frames = segment_length // hop_length + 1
        num_freq = n_fft // 2 + 1
        self.target_frames = self._next_multiple(num_frames, 16)
        self.target_freq = self._next_multiple(num_freq, 16)
    
    @staticmethod
    def _next_multiple(n: int, mult: int) -> int:
        """Round up to the next multiple of mult."""
        return ((n + mult - 1) // mult) * mult
    
    def _generate_synthetic_speech(self) -> np.ndarray:
        """
        Generate synthetic speech-like signal.
        
        Real speech has:
        - Fundamental frequency (F0): 85-300 Hz (male-female range)
        - Harmonics: integer multiples of F0
        - Formants: resonant peaks that define vowel sounds
        - Amplitude modulation: syllable rhythm at 3-5 Hz
        
        This creates a simplified version with harmonics and amplitude modulation.
        For real training, use LibriSpeech, VCTK, or DNS Challenge datasets.
        """
        t = np.linspace(0, self.segment_length / self.sample_rate, 
                        self.segment_length, dtype=np.float32)
        
        # Random fundamental frequency (pitch)
        f0 = self.rng.uniform(85, 300)
        
        # Generate harmonics (speech is quasi-periodic)
        signal = np.zeros_like(t)
        num_harmonics = self.rng.randint(5, 15)
        for h in range(1, num_harmonics + 1):
            freq = f0 * h
            if freq > self.sample_rate / 2:  # Don't exceed Nyquist
                break
            # Harmonics decrease in amplitude (roughly 1/h)
            amplitude = 1.0 / (h ** self.rng.uniform(0.5, 1.5))
            phase = self.rng.uniform(0, 2 * np.pi)
            signal += amplitude * np.sin(2 * np.pi * freq * t + phase)
        
        # Add formant-like spectral shaping (bandpass filtering effect)
        # Simulated by adding resonant peaks
        num_formants = self.rng.randint(2, 5)
        for _ in range(num_formants):
            formant_freq = self.rng.uniform(300, 3500)
            bw = self.rng.uniform(50, 200)  # bandwidth
            formant = np.exp(-0.5 * ((np.fft.rfftfreq(self.segment_length, 
                            1/self.sample_rate) - formant_freq) / bw) ** 2)
            spec = np.fft.rfft(signal)
            signal = np.fft.irfft(spec * formant, n=self.segment_length).astype(np.float32)
        
        # Amplitude modulation (syllable rhythm)
        mod_freq = self.rng.uniform(2, 6)  # Hz
        modulation = 0.5 + 0.5 * np.sin(2 * np.pi * mod_freq * t)
        signal = signal * modulation
        
        # Add some randomness to simulate natural speech variation
        # Short random silent segments (pauses between words)
        num_pauses = self.rng.randint(1, 4)
        for _ in range(num_pauses):
            pause_start = self.rng.randint(0, len(signal) - 3200)
            pause_length = self.rng.randint(800, 3200)  # 50-200ms
            fade = np.linspace(1, 0, min(400, pause_length // 2))
            signal[pause_start:pause_start + len(fade)] *= fade
            signal[pause_start + len(fade):pause_start + pause_length] = 0
        
        # Normalize
        max_val = np.max(np.abs(signal))
        if max_val > 0:
            signal = signal / max_val
        
        return signal.astype(np.float32)
    
    def _generate_noise(self) -> np.ndarray:
        """
        Generate various types of noise.
        
        Different noise types test different aspects of the model:
        - White noise: Equal energy at all frequencies (hardest — overlaps with everything)
        - Pink noise: More energy at low frequencies (common in nature)
        - Babble: Multiple speech signals mixed (challenging — same frequency range as target)
        - Ambient: Band-limited noise (air conditioning, traffic)
        """
        t = np.linspace(0, self.segment_length / self.sample_rate, 
                        self.segment_length, dtype=np.float32)
        
        noise_type = self.rng.choice(['white', 'pink', 'babble', 'ambient', 'harmonic'])
        
        if noise_type == 'white':
            noise = self.rng.randn(self.segment_length).astype(np.float32)
            
        elif noise_type == 'pink':
            # Pink noise: 1/f spectrum (more low-frequency energy)
            white = self.rng.randn(self.segment_length)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(self.segment_length, 1/self.sample_rate)
            freqs[0] = 1  # Avoid division by zero
            spec = spec / np.sqrt(freqs)
            noise = np.fft.irfft(spec, n=self.segment_length).astype(np.float32)
            
        elif noise_type == 'babble':
            # Babble noise: sum of multiple speech-like signals
            noise = np.zeros(self.segment_length, dtype=np.float32)
            num_speakers = self.rng.randint(3, 8)
            for _ in range(num_speakers):
                noise += self._generate_synthetic_speech() * self.rng.uniform(0.3, 1.0)
                
        elif noise_type == 'ambient':
            # Band-limited noise (like air conditioning or traffic)
            white = self.rng.randn(self.segment_length)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(self.segment_length, 1/self.sample_rate)
            low_freq = self.rng.uniform(50, 500)
            high_freq = self.rng.uniform(1000, 4000)
            mask = ((freqs >= low_freq) & (freqs <= high_freq)).astype(np.float32)
            # Smooth the mask edges
            from scipy.ndimage import gaussian_filter1d
            mask = gaussian_filter1d(mask.astype(float), sigma=10).astype(np.float32)
            spec = spec * mask
            noise = np.fft.irfft(spec, n=self.segment_length).astype(np.float32)
            
        else:  # harmonic — like music or machinery
            noise = np.zeros(self.segment_length, dtype=np.float32)
            base_freq = self.rng.uniform(100, 1000)
            for h in range(1, self.rng.randint(3, 10)):
                amp = self.rng.uniform(0.1, 1.0)
                noise += amp * np.sin(2 * np.pi * base_freq * h * t + 
                                      self.rng.uniform(0, 2*np.pi))
        
        # Normalize
        max_val = np.max(np.abs(noise))
        if max_val > 0:
            noise = noise / max_val
        
        return noise.astype(np.float32)
    
    def _mix_at_snr(
        self, clean: np.ndarray, noise: np.ndarray, snr_db: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Mix clean speech and noise at a specified SNR level.
        
        SNR (dB) = 10 * log10(power_signal / power_noise)
        
        To achieve target SNR, we scale the noise:
            noise_scaled = noise * sqrt(power_signal / (power_noise * 10^(snr/10)))
        
        Args:
            clean: Clean speech signal
            noise: Noise signal
            snr_db: Target SNR in decibels
            
        Returns:
            mixture: clean + scaled_noise
            clean: Original clean signal (unchanged)
            noise_scaled: Noise at the target SNR level
        """
        # Compute signal powers
        clean_power = np.mean(clean ** 2) + 1e-8
        noise_power = np.mean(noise ** 2) + 1e-8
        
        # Calculate scaling factor for noise
        # snr_linear = 10^(snr_db/10) = power_clean / power_noise_desired
        snr_linear = 10 ** (snr_db / 10)
        noise_scale = np.sqrt(clean_power / (noise_power * snr_linear))
        
        noise_scaled = noise * noise_scale
        mixture = clean + noise_scaled
        
        # Normalize mixture to prevent clipping
        max_val = np.max(np.abs(mixture))
        if max_val > 1.0:
            mixture = mixture / max_val
            clean = clean / max_val
            noise_scaled = noise_scaled / max_val
        
        return mixture, clean, noise_scaled
    
    def _pad_spectrogram(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Pad spectrogram to dimensions divisible by 2^depth (16).
        
        U-Net with 4 pooling layers halves dimensions 4 times (÷16).
        If input isn't divisible by 16, pooling produces fractional sizes
        and the decoder can't reconstruct the exact original size.
        
        We pad with zeros (silence in spectrogram domain).
        """
        freq_pad = self.target_freq - spec.shape[-2]
        time_pad = self.target_frames - spec.shape[-1]
        
        if freq_pad > 0 or time_pad > 0:
            spec = torch.nn.functional.pad(spec, (0, time_pad, 0, freq_pad))
        
        return spec
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Generate one training sample.
        
        Returns dict with:
            - mixture_mag: Normalized magnitude spectrogram of noisy mixture (model input)
            - ideal_mask: Target mask the model should predict (training target)
            - mixture_phase: Phase of mixture (needed for reconstruction at inference)
            - clean_audio: Clean speech waveform (for loss computation)
            - mixture_audio: Noisy mixture waveform
            - norm_mean, norm_std: Normalization stats (needed to denormalize)
        """
        # Generate or load audio
        if self.use_real_data and self.clean_files:
            from audio_utils import load_audio
            clean_idx = self.rng.randint(0, len(self.clean_files))
            noise_idx = self.rng.randint(0, len(self.noise_files))
            clean = load_audio(str(self.clean_files[clean_idx]), self.sample_rate)
            noise = load_audio(str(self.noise_files[noise_idx]), self.sample_rate)
            
            # Trim or pad to segment_length
            for sig_name in ['clean', 'noise']:
                sig = locals()[sig_name]
                if len(sig) > self.segment_length:
                    start = self.rng.randint(0, len(sig) - self.segment_length)
                    sig = sig[start:start + self.segment_length]
                elif len(sig) < self.segment_length:
                    sig = np.pad(sig, (0, self.segment_length - len(sig)))
                if sig_name == 'clean':
                    clean = sig
                else:
                    noise = sig
        else:
            clean = self._generate_synthetic_speech()
            noise = self._generate_noise()
        
        # Random SNR
        snr_db = self.rng.uniform(self.snr_range[0], self.snr_range[1])
        
        # Mix
        mixture, clean, noise_scaled = self._mix_at_snr(clean, noise, snr_db)
        
        # Convert to tensors
        mixture_tensor = torch.from_numpy(mixture)
        clean_tensor = torch.from_numpy(clean)
        
        # Compute STFTs
        mixture_stft = compute_stft(
            mixture_tensor, self.n_fft, self.hop_length, self.win_length
        ).squeeze(0)  # Remove batch dim
        
        clean_stft = compute_stft(
            clean_tensor, self.n_fft, self.hop_length, self.win_length
        ).squeeze(0)
        
        # Get magnitude and phase
        mixture_mag, mixture_phase = stft_to_mag_phase(mixture_stft)
        clean_mag, _ = stft_to_mag_phase(clean_stft)
        
        # Compute Ideal Ratio Mask (IRM)
        # IRM = clean_magnitude / mixture_magnitude
        # This is the "perfect" mask — what we want the model to predict
        # Clamped to [0, 1] because mask values outside this range don't make physical sense
        eps = 1e-8
        ideal_mask = torch.clamp(clean_mag / (mixture_mag + eps), 0.0, 1.0)
        
        # Normalize magnitude for model input
        mixture_mag_norm, norm_mean, norm_std = normalize_spectrogram(
            mixture_mag.unsqueeze(0)
        )
        
        # Add channel dimension and pad
        mixture_mag_norm = self._pad_spectrogram(mixture_mag_norm.squeeze(0).unsqueeze(0))
        ideal_mask = self._pad_spectrogram(ideal_mask.unsqueeze(0))
        mixture_phase = self._pad_spectrogram(mixture_phase.unsqueeze(0))
        mixture_mag_padded = self._pad_spectrogram(mixture_mag.unsqueeze(0))
        
        return {
            'mixture_mag': mixture_mag_norm,       # (1, F_pad, T_pad) — model input
            'ideal_mask': ideal_mask,               # (1, F_pad, T_pad) — target
            'mixture_phase': mixture_phase,         # (1, F_pad, T_pad) — for reconstruction
            'mixture_mag_raw': mixture_mag_padded,  # (1, F_pad, T_pad) — unprocessed magnitude
            'clean_audio': clean_tensor,            # (samples,) — for waveform loss
            'mixture_audio': mixture_tensor,        # (samples,) — original mixture
            'norm_mean': norm_mean.squeeze(),       # scalar — for denormalization
            'norm_std': norm_std.squeeze(),         # scalar — for denormalization
        }


def create_dataloaders(config: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test data loaders from config."""
    
    audio_cfg = config['audio']
    data_cfg = config['data']
    train_cfg = config['training']
    
    common_kwargs = dict(
        segment_length=audio_cfg['segment_length'],
        sample_rate=audio_cfg['sample_rate'],
        n_fft=audio_cfg['n_fft'],
        hop_length=audio_cfg['hop_length'],
        win_length=audio_cfg['win_length'],
        snr_range=tuple(data_cfg['snr_range']),
    )
    
    train_dataset = SyntheticSeparationDataset(
        num_samples=data_cfg['num_train'],
        seed=42,
        **common_kwargs
    )
    
    val_dataset = SyntheticSeparationDataset(
        num_samples=data_cfg['num_val'],
        seed=123,
        **common_kwargs
    )
    
    test_dataset = SyntheticSeparationDataset(
        num_samples=data_cfg['num_test'],
        seed=456,
        **common_kwargs
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=True,
        num_workers=0,  # 0 for compatibility with all platforms
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    
    return train_loader, val_loader, test_loader


# Quick test
if __name__ == "__main__":
    dataset = SyntheticSeparationDataset(num_samples=5, seed=42)
    sample = dataset[0]
    
    print("Dataset sample shapes:")
    for key, val in sample.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key}: {val.shape} (dtype: {val.dtype})")
        else:
            print(f"  {key}: {val}")
