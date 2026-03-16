"""
Training script for the Audio Source Separation U-Net.

Training pipeline:
    1. Generate synthetic mixtures (clean speech + noise)
    2. Compute STFT and magnitude spectrograms
    3. Feed normalized magnitude to U-Net → predicted mask
    4. Compare predicted mask with ideal mask (L1 loss)
    5. Also compare reconstructed audio with clean audio (SI-SDR loss)
    6. Backpropagate and update model weights

Loss function design:
    We use a COMBINED loss because each component captures different aspects:
    
    - L1 Spectrogram Loss (weight: 0.7):
      Measures mask prediction accuracy in the frequency domain.
      L1 (absolute error) is preferred over L2 (squared error) because
      L2 penalizes large errors disproportionately, which can make the
      model conservative — producing "safe" masks that are too smooth.
      L1 produces sharper, more decisive masks.
    
    - SI-SDR Loss (weight: 0.3):  
      Measures final audio quality in the time domain.
      This ensures the model optimizes for what actually matters —
      how the reconstructed audio sounds. Without this, the model might
      produce masks that look good numerically but sound bad due to
      phase interactions.

Usage:
    python src/train.py --config configs/config.yaml
"""

import os
import sys
import time
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import UNet, create_model
from dataset import create_dataloaders
from audio_utils import apply_mask, compute_istft, mag_phase_to_stft
from evaluate import si_sdr


class CombinedLoss(nn.Module):
    """
    Combined loss function for audio source separation.
    
    Why combine multiple losses?
    - Spectrogram L1 loss: Good gradient signal for mask prediction
      (directly compares predicted vs ideal mask output)
    - SI-SDR loss: Ensures the final reconstructed AUDIO sounds good
      (catches issues that spectrogram loss might miss, like phase artifacts)
    
    The weights (0.7 L1 + 0.3 SI-SDR) were found empirically. The spectrogram
    loss gets higher weight because it provides more stable gradients early
    in training. SI-SDR can be noisy when the model is still random.
    """
    
    def __init__(self, l1_weight: float = 0.7, sisdr_weight: float = 0.3):
        super().__init__()
        self.l1_weight = l1_weight
        self.sisdr_weight = sisdr_weight
        self.l1_loss = nn.L1Loss()
    
    def forward(
        self,
        predicted_mask: torch.Tensor,
        ideal_mask: torch.Tensor,
        estimated_audio: torch.Tensor = None,
        clean_audio: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            predicted_mask: Model output mask (batch, 1, F, T)
            ideal_mask: Target mask (batch, 1, F, T)
            estimated_audio: Reconstructed waveform (batch, samples) — optional
            clean_audio: Reference clean waveform (batch, samples) — optional
            
        Returns:
            Dict with total loss and component losses for logging
        """
        # Spectrogram domain loss
        l1 = self.l1_loss(predicted_mask, ideal_mask)
        
        total = self.l1_weight * l1
        losses = {'l1_spec': l1.item()}
        
        # Time domain loss (if audio is provided)
        if estimated_audio is not None and clean_audio is not None:
            # Match lengths
            min_len = min(estimated_audio.shape[-1], clean_audio.shape[-1])
            est = estimated_audio[..., :min_len]
            cln = clean_audio[..., :min_len]
            
            # SI-SDR loss (negative because we want to maximize SI-SDR)
            sisdr = -si_sdr(est, cln).mean()
            total = total + self.sisdr_weight * sisdr
            losses['si_sdr'] = -sisdr.item()  # Log positive SI-SDR
        
        losses['total'] = total.item()
        return total, losses


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: CombinedLoss,
    device: torch.device,
    epoch: int,
    config: dict,
) -> dict:
    """Train for one epoch and return average losses."""
    model.train()
    running_losses = {}
    num_batches = 0
    
    for batch_idx, batch in enumerate(train_loader):
        # Move data to device
        mixture_mag = batch['mixture_mag'].to(device)
        ideal_mask = batch['ideal_mask'].to(device)
        
        # Forward pass — model predicts mask from normalized magnitude
        predicted_mask = model(mixture_mag)
        
        # Compute loss
        loss, losses = criterion(predicted_mask, ideal_mask)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping — prevents exploding gradients which can
        # destabilize training, especially early on
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        
        optimizer.step()
        
        # Accumulate losses
        for key, val in losses.items():
            running_losses[key] = running_losses.get(key, 0) + val
        num_batches += 1
        
        # Print progress
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
            avg_loss = running_losses['total'] / num_batches
            print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | "
                  f"Loss: {avg_loss:.4f}")
    
    # Average losses
    avg_losses = {k: v / num_batches for k, v in running_losses.items()}
    return avg_losses


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: CombinedLoss,
    device: torch.device,
) -> dict:
    """Run validation and return average losses and SI-SDR."""
    model.eval()
    running_losses = {}
    running_sisdr = 0
    num_batches = 0
    
    for batch in val_loader:
        mixture_mag = batch['mixture_mag'].to(device)
        ideal_mask = batch['ideal_mask'].to(device)
        
        # Forward pass
        predicted_mask = model(mixture_mag)
        
        # Compute loss
        loss, losses = criterion(predicted_mask, ideal_mask)
        
        # Also compute SI-SDR on reconstructed audio for a few samples
        mixture_mag_raw = batch['mixture_mag_raw'].to(device)
        mixture_phase = batch['mixture_phase'].to(device)
        clean_audio = batch['clean_audio'].to(device)
        
        # Apply predicted mask and reconstruct audio
        estimated_mag = mixture_mag_raw * predicted_mask
        estimated_stft = mag_phase_to_stft(
            estimated_mag.squeeze(1), mixture_phase.squeeze(1)
        )
        estimated_audio = compute_istft(
            estimated_stft,
            hop_length=128,
            win_length=512,
            length=clean_audio.shape[-1]
        )
        
        batch_sisdr = si_sdr(estimated_audio, clean_audio).mean().item()
        running_sisdr += batch_sisdr
        
        for key, val in losses.items():
            running_losses[key] = running_losses.get(key, 0) + val
        num_batches += 1
    
    avg_losses = {k: v / num_batches for k, v in running_losses.items()}
    avg_losses['val_si_sdr'] = running_sisdr / num_batches
    return avg_losses


def train(config: dict):
    """
    Main training function.
    
    Training strategy:
    1. Adam optimizer with learning rate 1e-3 (standard for audio models)
    2. ReduceLROnPlateau scheduler: If validation doesn't improve for 3 epochs,
       reduce learning rate by half. This helps fine-tune in later epochs.
    3. Early stopping: If no improvement for 7 epochs, stop training.
       Prevents overfitting and saves time.
    4. Gradient clipping at 5.0: Audio models can have unstable gradients
       due to the large dynamic range of spectrograms.
    """
    # Device selection — supports CUDA, Apple Silicon (MPS), and CPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple Silicon (MPS)")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    # Create data loaders
    print("\nCreating datasets...")
    train_loader, val_loader, _ = create_dataloaders(config)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model
    model = create_model(config['model']).to(device)
    print(f"\nModel parameters: {model.count_parameters():,}")
    
    # Loss, optimizer, scheduler
    loss_weights = config['training']['loss_weights']
    criterion = CombinedLoss(
        l1_weight=loss_weights['l1_spec'],
        sisdr_weight=loss_weights['si_sdr']
    )
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=config['training']['scheduler_patience'],
        factor=config['training']['scheduler_factor'],
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train': [], 'val': []}
    
    save_dir = Path('models')
    save_dir.mkdir(exist_ok=True)
    
    print(f"\nStarting training for {config['training']['epochs']} epochs...")
    print("=" * 60)
    
    for epoch in range(config['training']['epochs']):
        epoch_start = time.time()
        
        # Train
        train_losses = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, config
        )
        
        # Validate
        val_losses = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_losses['total'])
        
        epoch_time = time.time() - epoch_start
        
        # Logging
        print(f"\nEpoch {epoch+1}/{config['training']['epochs']} ({epoch_time:.1f}s)")
        print(f"  Train Loss: {train_losses['total']:.4f} | "
              f"L1: {train_losses['l1_spec']:.4f}")
        print(f"  Val Loss:   {val_losses['total']:.4f} | "
              f"L1: {val_losses['l1_spec']:.4f} | "
              f"SI-SDR: {val_losses.get('val_si_sdr', 'N/A'):.2f} dB")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        history['train'].append(train_losses)
        history['val'].append(val_losses)
        
        # Save best model
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            patience_counter = 0
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'config': config,
            }, save_dir / 'best_model.pth')
            print(f"  ✓ Saved best model (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{config['training']['early_stopping_patience']})")
        
        # Early stopping
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        
        print("-" * 60)
    
    print("\n" + "=" * 60)
    print(f"Training complete! Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved to: {save_dir / 'best_model.pth'}")
    
    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train Audio Source Separation Model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Train
    model, history = train(config)


if __name__ == "__main__":
    main()
