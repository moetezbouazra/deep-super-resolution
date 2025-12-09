"""
Generic training script for super-resolution models.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from utils import (
    load_config,
    create_dataloader,
    build_loss,
    set_random_seed,
    setup_logger,
    save_checkpoint,
    load_checkpoint,
    get_optimizer,
    get_scheduler,
    AverageMeter
)
from utils.metrics import MetricCalculator


class Trainer:
    """
    Generic trainer for super-resolution models.
    
    Args:
        config (dict): Configuration dictionary
        model (nn.Module): Model to train
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        device (torch.device): Device to train on
    """
    
    def __init__(
        self,
        config: dict,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device
    ):
        self.config = config
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Training configuration
        train_cfg = config.get('training', {})
        self.epochs = train_cfg.get('epochs', 100)
        self.save_freq = train_cfg.get('save_freq', 10)
        self.val_freq = train_cfg.get('val_freq', 5)
        self.log_freq = train_cfg.get('log_freq', 100)
        
        # Setup loss function
        loss_type = config.get('loss', {}).get('type', 'L1').lower()
        self.criterion = build_loss(config, loss_type).to(device)
        
        # Setup optimizer and scheduler
        self.optimizer = get_optimizer(config, self.model.parameters())
        self.scheduler = get_scheduler(config, self.optimizer)
        
        # Metric calculator
        eval_cfg = config.get('evaluation', {})
        self.metric_calculator = MetricCalculator(
            metrics=eval_cfg.get('metrics', ['psnr', 'ssim'])
        )
        
        # Mixed precision training
        self.use_amp = train_cfg.get('use_amp', False)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Gradient clipping
        self.grad_clip = train_cfg.get('grad_clip', 0.0)
        
        # Setup logging
        log_dir = os.path.join('logs', config['model']['name'])
        os.makedirs(log_dir, exist_ok=True)
        self.logger = setup_logger(log_dir)
        
        # TensorBoard
        if train_cfg.get('use_tensorboard', True):
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None
        
        # Checkpoint directory
        self.checkpoint_dir = os.path.join('checkpoints', config['model']['name'])
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_psnr = 0.0
    
    def train_epoch(self) -> dict:
        """
        Train for one epoch.
        
        Returns:
            dict: Dictionary containing average loss and metrics
        """
        self.model.train()
        loss_meter = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}/{self.epochs}')
        
        for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            # Forward pass
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    sr_imgs = self.model(lr_imgs)
                    loss = self.criterion(sr_imgs, hr_imgs)
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                sr_imgs = self.model(lr_imgs)
                loss = self.criterion(sr_imgs, hr_imgs)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                self.optimizer.step()
            
            # Update metrics
            loss_meter.update(loss.item(), lr_imgs.size(0))
            self.global_step += 1
            
            # Logging
            if self.global_step % self.log_freq == 0:
                pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
                
                if self.writer is not None:
                    self.writer.add_scalar('train/loss', loss_meter.avg, self.global_step)
                    self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)
        
        return {'loss': loss_meter.avg}
    
    @torch.no_grad()
    def validate(self) -> dict:
        """
        Validate the model.
        
        Returns:
            dict: Dictionary containing validation metrics
        """
        self.model.eval()
        
        metrics_sum = {metric: 0.0 for metric in self.metric_calculator.metrics}
        num_samples = 0
        
        for lr_imgs, hr_imgs in tqdm(self.val_loader, desc='Validation'):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            # Forward pass
            sr_imgs = self.model(lr_imgs)
            
            # Calculate metrics for each image in batch
            for i in range(sr_imgs.size(0)):
                metrics = self.metric_calculator.calculate(sr_imgs[i], hr_imgs[i])
                for key, value in metrics.items():
                    metrics_sum[key] += value
                num_samples += 1
        
        # Average metrics
        avg_metrics = {key: value / num_samples for key, value in metrics_sum.items()}
        
        return avg_metrics
    
    def train(self, resume: str = None):
        """
        Main training loop.
        
        Args:
            resume (str, optional): Path to checkpoint to resume from
        """
        # Resume from checkpoint if specified
        if resume is not None and os.path.exists(resume):
            checkpoint = load_checkpoint(resume, self.model, self.optimizer, self.scheduler)
            self.current_epoch = checkpoint.get('epoch', 0)
            self.global_step = checkpoint.get('global_step', 0)
            self.best_psnr = checkpoint.get('best_psnr', 0.0)
            self.logger.info(f"Resumed from epoch {self.current_epoch}")
        
        self.logger.info(f"Starting training for {self.epochs} epochs")
        
        for epoch in range(self.current_epoch, self.epochs):
            self.current_epoch = epoch + 1
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            self.logger.info(f"Epoch {self.current_epoch}: Train Loss = {train_metrics['loss']:.4f}")
            
            # Validate
            if self.current_epoch % self.val_freq == 0:
                val_metrics = self.validate()
                
                # Log validation metrics
                log_str = f"Epoch {self.current_epoch} Validation:"
                for key, value in val_metrics.items():
                    log_str += f" {key.upper()} = {value:.4f}"
                    if self.writer is not None:
                        self.writer.add_scalar(f'val/{key}', value, self.current_epoch)
                
                self.logger.info(log_str)
                
                # Save best model
                if 'psnr' in val_metrics and val_metrics['psnr'] > self.best_psnr:
                    self.best_psnr = val_metrics['psnr']
                    self.save_checkpoint('best_model.pth')
                    self.logger.info(f"Best model saved with PSNR = {self.best_psnr:.4f}")
            
            # Save checkpoint
            if self.current_epoch % self.save_freq == 0:
                self.save_checkpoint(f'checkpoint_epoch_{self.current_epoch}.pth')
            
            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()
        
        self.logger.info("Training completed!")
        
        if self.writer is not None:
            self.writer.close()
    
    def save_checkpoint(self, filename: str):
        """Save training checkpoint."""
        state = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_psnr': self.best_psnr,
            'config': self.config
        }
        
        if self.scheduler is not None:
            state['scheduler_state_dict'] = self.scheduler.state_dict()
        
        save_checkpoint(state, self.checkpoint_dir, filename)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train super-resolution model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seed
    seed = config.get('seed', 42)
    deterministic = config.get('deterministic', False)
    set_random_seed(seed, deterministic)
    
    # Setup device
    device_cfg = config.get('device', {})
    if device_cfg.get('use_cuda', True) and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
    else:
        device = torch.device('cpu')
    
    print(f"Using device: {device}")
    
    # Build model
    print("Building model...")
    model = build_model(config)
    print(f"Model: {config['model']['name']}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader = create_dataloader(config, mode='train')
    val_loader = create_dataloader(config, mode='val')
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create trainer and start training
    trainer = Trainer(config, model, train_loader, val_loader, device)
    trainer.train(resume=args.resume)


if __name__ == '__main__':
    main()
