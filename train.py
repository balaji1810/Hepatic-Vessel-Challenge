"""
Training script for Hepatic Vessel Segmentation.
Implements complete training loop with validation, checkpointing, and logging.
"""

import os
import sys

import yaml

import argparse
import time
from pathlib import Path
from datetime import datetime

import numpy as np

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete, Compose, Activations

from models import create_unet3d
from data import create_data_loaders, get_train_transforms, get_val_transforms
from utils import create_loss_function, MetricCalculator, plot_training_curves

class Trainer:
    """
    Trainer class for medical image segmentation.
    """
    
    def __init__(self, config, resume_checkpoint=None):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary
            resume_checkpoint: Path to checkpoint to resume from
        """
        self.config = config
        self.device = torch.device(f"cuda:{config['system']['gpu_id']}" if torch.cuda.is_available() else "cpu")
        
        print(f"Using device: {self.device}")
        
        # Set up directories
        self.log_dir = Path(config['logging']['log_dir'])
        self.checkpoint_dir = Path(config['logging']['checkpoint_dir'])
        self.output_dir = Path(config['logging']['output_dir'])
        
        self.log_dir.mkdir(exist_ok=True)
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        
        # Set up tensorboard
        self.writer = SummaryWriter(log_dir=config['logging']['tensorboard_dir'])
        
        # Initialize model
        self.model = create_unet3d(config).to(self.device)
        
        # Initialize loss function
        self.criterion = create_loss_function(config).to(self.device)
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training
        self.use_amp = config['training']['mixed_precision']
        self.scaler = GradScaler('cuda') if self.use_amp else None
        
        # Initialize metric calculator
        self.metric_calculator = MetricCalculator(
            include_background=config['training']['loss']['include_background'],
            num_classes=config['model']['out_channels']
        )
        
        # Training state
        self.start_epoch = 0
        self.best_metric = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        self.val_epochs = []  # Track which epochs had validation
        self.train_metrics = []
        self.val_metrics = []
        
        # Post-processing transforms
        self.post_pred = Compose([
            Activations(softmax=True),
            AsDiscrete(argmax=True, to_onehot=config['model']['out_channels'])
        ])
        self.post_label = Compose([
            AsDiscrete(to_onehot=config['model']['out_channels'], dim=0)
        ])
        
        # Resume from checkpoint if provided
        if resume_checkpoint:
            self.load_checkpoint(resume_checkpoint)
    
    def _create_optimizer(self):
        """Create optimizer based on configuration."""
        optimizer_name = self.config['training']['optimizer'].lower()
        lr = float(self.config['training']['learning_rate'])
        weight_decay = float(self.config['training']['weight_decay'])
        
        if optimizer_name == 'adam':
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == 'sgd':
            optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        print(f"Created optimizer: {optimizer_name} (lr={lr}, weight_decay={weight_decay})")
        return optimizer
    
    def _create_scheduler(self):
        """Create learning rate scheduler based on configuration."""
        scheduler_config = self.config['training']['scheduler']
        scheduler_type = scheduler_config['type'].lower()
        
        if scheduler_type == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=int(self.config['training']['num_epochs']) - int(scheduler_config['warmup_epochs']),
                eta_min=float(scheduler_config['min_lr'])
            )
        elif scheduler_type == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=int(scheduler_config['patience']),
                min_lr=float(scheduler_config['min_lr'])
            )
        elif scheduler_type == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.5
            )
        else:
            scheduler = None
        
        print(f"Created scheduler: {scheduler_type}")
        return scheduler
    
    def train_epoch(self, train_loader, epoch):
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Average loss and metrics for the epoch
        """
        self.model.train()
        epoch_loss = 0
        step = 0
        skipped = 0
        
        # Log current batch to file (helps identify hangs)
        batch_log = self.log_dir / f"current_batch_epoch_{epoch}.txt"
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch_data in enumerate(pbar):
            try:
                # Write current batch to log file (before processing)
                with open(batch_log, 'w') as f:
                    f.write(f"Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}\n")
                    f.write(f"Time: {datetime.now()}\n")
                    if 'image_meta_dict' in batch_data and 'filename_or_obj' in batch_data['image_meta_dict']:
                        filenames = batch_data['image_meta_dict']['filename_or_obj']
                        f.write(f"Files: {filenames}\n")
                
                step += 1
                
                # Get data with timeout check
                inputs = batch_data["image"].to(self.device)
                labels = batch_data["label"].to(self.device)
                
                # Validate data
                if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                    print(f"\nWarning: NaN/Inf in batch {batch_idx}, skipping...")
                    skipped += 1
                    continue
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass with mixed precision
                if self.use_amp:
                    with autocast('cuda'):
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, labels)
                    
                    # Check for NaN loss
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"\nWarning: NaN/Inf loss in batch {batch_idx}, skipping...")
                        skipped += 1
                        continue
                    
                    # Backward pass
                    self.scaler.scale(loss).backward()
                    
                    # Gradient clipping
                    if self.config['training']['gradient_clip'] > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config['training']['gradient_clip']
                        )
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"\nWarning: NaN/Inf loss in batch {batch_idx}, skipping...")
                        skipped += 1
                        continue
                    
                    loss.backward()
                    
                    # Gradient clipping
                    if self.config['training']['gradient_clip'] > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config['training']['gradient_clip']
                        )
                    
                    self.optimizer.step()
                
                epoch_loss += loss.item()
                
                # Update progress bar
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'skip': skipped})
                # pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
                # Log to tensorboard
                if step % self.config['logging']['log_interval'] == 0:
                    global_step = (epoch - 1) * len(train_loader) + step
                    self.writer.add_scalar('Train/Loss', loss.item(), global_step)
                    self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], global_step)
                    
            except Exception as e:
                print(f"\nError in batch {batch_idx}: {e}")
                print("Skipping this batch and continuing...")
                skipped += 1
                continue
        
        if skipped > 0:
            print(f"\nSkipped {skipped} problematic batches this epoch")
        
        epoch_loss /= max(step - skipped, 1)
        return epoch_loss
    
    def validate(self, val_loader, epoch):
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Average loss and metrics for validation
        """
        self.model.eval()
        epoch_loss = 0
        all_metrics = []
        
        # FAST VALIDATION: Use patches instead of sliding window (much faster for training)
        # Full sliding window inference is only done during final evaluation
        use_fast_validation = True  # Set to False for full sliding window validation
        
        with torch.no_grad():
            for batch_data in tqdm(val_loader, desc="Validation"):
                inputs = batch_data["image"].to(self.device)
                labels = batch_data["label"].to(self.device)
                
                if use_fast_validation:
                    # Fast validation: direct forward pass (uses patches like training)
                    outputs = self.model(inputs)
                else:
                    # Slow validation: sliding window inference (full volume)
                    roi_size = self.config['inference']['sliding_window']['roi_size']
                    overlap = self.config['inference']['sliding_window']['overlap']
                    
                    outputs = sliding_window_inference(
                        inputs,
                        roi_size,
                        self.config['training']['val_batch_size'],
                        self.model,
                        overlap=overlap
                    )
                
                # Calculate loss
                loss = self.criterion(outputs, labels)
                epoch_loss += loss.item()
                
                # Calculate metrics directly (batch_size=1 for validation)
                # outputs: [1, C, D, H, W], labels: [1, 1, D, H, W]
                
                # Apply softmax and argmax to get predictions
                pred_softmax = torch.softmax(outputs, dim=1)  # [1, C, D, H, W]
                pred_class = torch.argmax(pred_softmax, dim=1, keepdim=True)  # [1, 1, D, H, W]
                
                # Convert to one-hot for dice calculation
                # Predictions: [1, C, D, H, W] already softmax probabilities
                # Labels: [1, 1, D, H, W] -> need to convert to one-hot [1, C, D, H, W]
                num_classes = self.config['model']['out_channels']
                label_onehot = F.one_hot(labels.squeeze(1).long(), num_classes=num_classes)
                label_onehot = label_onehot.permute(0, 4, 1, 2, 3).float()  # [1, C, D, H, W]
                
                # Calculate metrics (expects [B, C, D, H, W])
                metrics = self.metric_calculator.dice_score(pred_softmax, label_onehot)
                all_metrics.append(metrics)
        
        epoch_loss /= len(val_loader)
        
        # Average metrics
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        # Log to tensorboard
        self.writer.add_scalar('Val/Loss', epoch_loss, epoch)
        for key, value in avg_metrics.items():
            self.writer.add_scalar(f'Val/{key}', value, epoch)
        
        return epoch_loss, avg_metrics
    
    def train(self, train_loader, val_loader):
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        print("\nStarting training...")
        print(f"Total epochs: {self.config['training']['num_epochs']}")
        print(f"Validation interval: {self.config['training']['val_interval']} epochs")
        
        for epoch in range(self.start_epoch + 1, self.config['training']['num_epochs'] + 1):
            epoch_start_time = time.time()
            
            # Train
            train_loss = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            if epoch % self.config['training']['val_interval'] == 0:
                val_loss, val_metrics = self.validate(val_loader, epoch)
                self.val_losses.append(val_loss)
                self.val_epochs.append(epoch)
                self.val_metrics.append(val_metrics)
                
                # Print metrics
                print(f"\nEpoch {epoch}/{self.config['training']['num_epochs']}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"Val Loss: {val_loss:.4f}")
                for key, value in val_metrics.items():
                    print(f"Val {key}: {value:.4f}")
                
                # Check for improvement
                current_metric = val_metrics['dice_mean']
                
                if current_metric > self.best_metric:
                    self.best_metric = current_metric
                    self.best_epoch = epoch
                    self.patience_counter = 0
                    
                    # Save best model
                    self.save_checkpoint(epoch, is_best=True)
                    print(f"New best model! Dice: {self.best_metric:.4f}")
                else:
                    self.patience_counter += 1
                
                # Update scheduler
                if self.scheduler is not None:
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(current_metric)
                    else:
                        self.scheduler.step()
                
                # Early stopping
                if self.config['training']['early_stopping']['enable']:
                    if self.patience_counter >= self.config['training']['early_stopping']['patience']:
                        print(f"\nEarly stopping triggered after {epoch} epochs")
                        print(f"Best model was at epoch {self.best_epoch} with Dice: {self.best_metric:.4f}")
                        break
            
            # Save checkpoint periodically
            if epoch % self.config['training']['save_interval'] == 0:
                self.save_checkpoint(epoch, is_best=False)
            
            epoch_time = time.time() - epoch_start_time
            print(f"Epoch time: {epoch_time:.2f}s")
        
        # Plot training curves
        print("\nTraining completed!")
        print(f"Best Dice Score: {self.best_metric:.4f} at epoch {self.best_epoch}")
        
        # Save final training curves
        plot_path = self.output_dir / "training_curves.png"
        plot_training_curves(
            self.train_losses,
            self.val_losses,
            self.val_epochs,
            self.train_metrics,
            self.val_metrics,
            save_path=str(plot_path)
        )
        print(f"Training curves saved to {plot_path}")
        
        self.writer.close()
    
    def save_checkpoint(self, epoch, is_best=False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch,
            'patience_counter': self.patience_counter,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_epochs': self.val_epochs,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics,
            'config': self.config
        }
        
        if is_best:
            path = self.checkpoint_dir / "best_model.pth"
        else:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.start_epoch = checkpoint['epoch']
        self.best_metric = checkpoint['best_metric']
        self.best_epoch = checkpoint.get('best_epoch', 0)
        self.patience_counter = checkpoint.get('patience_counter', 0)
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.val_epochs = checkpoint.get('val_epochs', [])
        self.train_metrics = checkpoint.get('train_metrics', [])
        self.val_metrics = checkpoint.get('val_metrics', [])
        
        print(f"Resumed from epoch {self.start_epoch}, best metric: {self.best_metric:.4f}")
        print(f"Best epoch: {self.best_epoch}, patience counter: {self.patience_counter}")


def main():
    """Main training function."""
    try:
        parser = argparse.ArgumentParser(description='Train Hepatic Vessel Segmentation Model')
        parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
        parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
        args = parser.parse_args()
        
        print(f"Loading configuration from: {args.config}")
        
        # Load configuration
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found: {args.config}")
        
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        
        print("Configuration loaded successfully!")
        
        # Set random seeds for reproducibility
        torch.manual_seed(config['data']['random_seed'])
        np.random.seed(config['data']['random_seed'])
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(config['data']['random_seed'])
            torch.backends.cudnn.deterministic = config['system']['deterministic']
            torch.backends.cudnn.benchmark = config['system']['benchmark']
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("CUDA not available, using CPU")
        
        # Create data loaders
        print("Creating data loaders...")
        train_transforms = get_train_transforms(config)
        val_transforms = get_val_transforms(config)
        train_loader, val_loader, dataset = create_data_loaders(config, train_transforms, val_transforms)
        print(f"Data loaders created. Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
        
        # Create trainer
        print("Initializing trainer...")
        trainer = Trainer(config, resume_checkpoint=args.resume)
        
        # Start training
        print("Starting training loop...")
        trainer.train(train_loader, val_loader)
        
    except Exception as e:
        print("\n" + "="*60)
        print("ERROR OCCURRED:")
        print("="*60)
        print(f"{type(e).__name__}: {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        print("="*60)
        input("\nPress Enter to exit...")
        sys.exit(1)


if __name__ == "__main__":
    main()
