"""
Inference script — run audio source separation on new audio files.

This handles the complete pipeline:
    1. Load audio file
    2. Compute STFT → magnitude + phase
    3. Normalize and pad magnitude
    4. Run U-Net to predict mask
    5. Apply mask to original magnitude
    6. Reconstruct audio using original phase + iSTFT
    7. Save separated audio

For real-time/streaming inference, see the StreamingSeparator class below.
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import UNet
from audio_utils import (
    load_audio, save_audio, compute_stft, stft_to_mag_phase,
    mag_phase_to_stft, compute_istft, normalize_spectrogram
)
from evaluate import evaluate_separation


class AudioSeparator:
    """
    Audio source separation inference wrapper.
    
    Handles all preprocessing, model inference, and postprocessing.
    Supports both file-based and numpy array inputs.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'auto',
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512,
        sample_rate: int = 16000,
    ):
        # Device selection
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # STFT parameters
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sample_rate = sample_rate
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        # Calculate padding requirements
        self.pad_multiple = 16  # 2^depth for U-Net
    
    def _load_model(self, checkpoint_path: str) -> UNet:
        """Load trained model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Get model config from checkpoint
        if 'config' in checkpoint:
            model_config = checkpoint['config']['model']
        else:
            # Default config if not saved in checkpoint
            model_config = {
                'in_channels': 1,
                'base_filters': 16,
                'depth': 4,
                'dropout': 0.0  # No dropout at inference
            }
        
        model = UNet(**model_config).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
        return model
    
    def _pad_to_multiple(self, tensor: torch.Tensor) -> tuple:
        """Pad frequency and time dims to nearest multiple of pad_multiple."""
        freq_bins, time_frames = tensor.shape[-2], tensor.shape[-1]
        
        target_freq = ((freq_bins + self.pad_multiple - 1) // self.pad_multiple) * self.pad_multiple
        target_time = ((time_frames + self.pad_multiple - 1) // self.pad_multiple) * self.pad_multiple
        
        freq_pad = target_freq - freq_bins
        time_pad = target_time - time_frames
        
        if freq_pad > 0 or time_pad > 0:
            tensor = torch.nn.functional.pad(tensor, (0, time_pad, 0, freq_pad))
        
        return tensor, freq_bins, time_frames
    
    @torch.no_grad()
    def separate(self, audio: np.ndarray) -> np.ndarray:
        """
        Separate speech from noise in an audio signal.
        
        Args:
            audio: Input audio as 1D numpy array (mono, at self.sample_rate)
            
        Returns:
            Separated (cleaned) audio as 1D numpy array
        """
        original_length = len(audio)
        
        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().to(self.device)
        
        # Compute STFT
        stft = compute_stft(audio_tensor, self.n_fft, self.hop_length, self.win_length)
        magnitude, phase = stft_to_mag_phase(stft)
        
        # Remember original dimensions
        orig_magnitude = magnitude.clone()
        
        # Normalize for model input
        mag_norm, mean, std = normalize_spectrogram(magnitude)
        
        # Add channel dimension: (batch, 1, freq, time)
        mag_input = mag_norm.unsqueeze(1)
        
        # Pad to multiple of 16
        mag_input, orig_freq, orig_time = self._pad_to_multiple(mag_input)
        
        # Run model
        predicted_mask = self.model(mag_input)
        
        # Remove padding
        predicted_mask = predicted_mask[:, :, :orig_freq, :orig_time]
        
        # Apply mask to ORIGINAL (unnormalized) magnitude
        estimated_magnitude = orig_magnitude * predicted_mask.squeeze(1)
        
        # Reconstruct with original phase
        estimated_stft = mag_phase_to_stft(estimated_magnitude, phase)
        
        # Inverse STFT
        estimated_audio = compute_istft(
            estimated_stft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            length=original_length
        )
        
        return estimated_audio.squeeze().cpu().numpy()
    
    def separate_file(
        self,
        input_path: str,
        output_path: str,
        evaluate: bool = True
    ) -> dict:
        """
        Separate a single audio file.
        
        Args:
            input_path: Path to input (noisy) audio file
            output_path: Path to save separated audio
            evaluate: If True and reference exists, compute metrics
            
        Returns:
            Dict with file info and optional metrics
        """
        # Load audio
        audio = load_audio(input_path, self.sample_rate)
        print(f"Input: {input_path} ({len(audio)/self.sample_rate:.2f}s)")
        
        # Separate
        separated = self.separate(audio)
        
        # Save
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        save_audio(output_path, separated, self.sample_rate)
        print(f"Output: {output_path}")
        
        result = {
            'input': input_path,
            'output': output_path,
            'duration': len(audio) / self.sample_rate,
        }
        
        return result


class StreamingSeparator:
    """
    Streaming (real-time) audio source separation.
    
    Processes audio in fixed-size chunks with overlap, simulating
    real-time operation on an edge device.
    
    Key real-time concepts:
    - Chunk size: How much audio we process at once (e.g., 32ms = 512 samples at 16kHz)
    - Overlap: Adjacent chunks share samples for smooth transitions
    - Latency: Time from input to output = chunk_size + processing_time
    - Causal: We can only use current and past audio (no future look-ahead)
    
    For Bose interview: Be ready to discuss the latency vs quality tradeoff.
    Larger chunks = better quality (more context) but higher latency.
    """
    
    def __init__(
        self,
        separator: AudioSeparator,
        chunk_duration: float = 0.5,  # 500ms chunks
        overlap: float = 0.25,         # 250ms overlap
    ):
        self.separator = separator
        self.sr = separator.sample_rate
        self.chunk_size = int(chunk_duration * self.sr)
        self.overlap_size = int(overlap * self.sr)
        self.hop_size = self.chunk_size - self.overlap_size
    
    def process_stream(self, audio: np.ndarray) -> np.ndarray:
        """
        Process audio in streaming fashion (chunk by chunk).
        
        Uses overlap-add to smoothly combine chunks:
        1. Split audio into overlapping chunks
        2. Process each chunk independently
        3. Apply fade-in/fade-out to overlapping regions
        4. Add overlapping regions together
        
        This simulates what would happen on a real device.
        """
        output = np.zeros_like(audio)
        window = np.hanning(self.overlap_size * 2)  # Crossfade window
        
        position = 0
        chunk_count = 0
        
        while position < len(audio):
            # Extract chunk
            end = min(position + self.chunk_size, len(audio))
            chunk = audio[position:end]
            
            # Pad if chunk is shorter than expected
            if len(chunk) < self.chunk_size:
                chunk = np.pad(chunk, (0, self.chunk_size - len(chunk)))
            
            # Process chunk
            separated_chunk = self.separator.separate(chunk)
            separated_chunk = separated_chunk[:len(audio[position:end])]
            
            # Overlap-add
            if position > 0 and self.overlap_size > 0:
                overlap_end = min(position + self.overlap_size, len(audio))
                overlap_len = overlap_end - position
                
                # Crossfade
                fade_out = window[self.overlap_size:self.overlap_size + overlap_len]
                fade_in = window[:overlap_len]
                
                output[position:overlap_end] = (
                    output[position:overlap_end] * fade_out +
                    separated_chunk[:overlap_len] * fade_in
                )
                output[overlap_end:end] = separated_chunk[overlap_len:end - position]
            else:
                output[position:end] = separated_chunk[:end - position]
            
            position += self.hop_size
            chunk_count += 1
        
        print(f"Processed {chunk_count} chunks "
              f"(chunk: {self.chunk_size/self.sr*1000:.0f}ms, "
              f"overlap: {self.overlap_size/self.sr*1000:.0f}ms)")
        
        return output


def main():
    parser = argparse.ArgumentParser(description='Audio Source Separation Inference')
    parser.add_argument('--input', type=str, required=True, help='Input audio file')
    parser.add_argument('--output', type=str, required=True, help='Output audio file')
    parser.add_argument('--checkpoint', type=str, default='models/best_model.pth',
                        help='Model checkpoint path')
    parser.add_argument('--streaming', action='store_true',
                        help='Use streaming (real-time) mode')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: auto, cpu, cuda, mps')
    args = parser.parse_args()
    
    # Create separator
    separator = AudioSeparator(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    
    if args.streaming:
        streamer = StreamingSeparator(separator)
        audio = load_audio(args.input, separator.sample_rate)
        separated = streamer.process_stream(audio)
        save_audio(args.output, separated, separator.sample_rate)
        print(f"Streaming output saved to: {args.output}")
    else:
        separator.separate_file(args.input, args.output)


if __name__ == "__main__":
    main()
