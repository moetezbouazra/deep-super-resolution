"""
Training script for ESRGAN model.

ESRGAN uses a two-stage training process:
1. Pretrain generator with pixel loss only
2. Train with GAN loss + perceptual loss
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_esrgan
from utils import (
    load_config,
    create_dataloader,
    build_loss,
    set_random_seed,
    setup_logger,
    save_checkpoint,
    load_checkpoint,
    get_optimizer,
    AverageMeter
)
from utils.metrics import MetricCalculator


class ESRGANTrainer:
    """
    Trainer for ESRGAN model.
    
    Implements two-stage training with generator and discriminator.
    """
    
    def __init__(
        self,
        config: dict,
        generator: nn.Module,
        discriminator: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device
    ):
        self.config = config
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Training configuration
        train_cfg = config.get('training', {})
        self.epochs = train_cfg.get('epochs', 400)
        self.pretrain_epochs = train_cfg.get('pretrain_epochs', 50)
        self.save_freq = train_cfg.get('save_freq', 10)
        self.val_freq = train_cfg.get('val_freq', 5)
        self.log_freq = train_cfg.get('log_freq', 100)
        
        # Setup losses
        loss_cfg = config.get('loss', {})
        
        # Pixel loss (L1)
        self.pixel_loss = nn.L1Loss().to(device)
        self.pixel_weight = loss_cfg.get('l1', {}).get('weight', 0.01)
        
        # Perceptual loss
        self.perceptual_loss = build_loss(config, 'perceptual').to(device)
        self.perceptual_weight = loss_cfg.get('perceptual', {}).get('weight', 1.0)
        
        # Adversarial loss
        self.adversarial_loss = build_loss(config, 'gan').to(device)
        self.adversarial_weight = loss_cfg.get('adversarial', {}).get('weight', 0.005)
        
        # Setup optimizers
        gen_lr = train_cfg.get('generator_lr', 1e-4)
        disc_lr = train_cfg.get('discriminator_lr', 1e-4)
        
        self.optimizer_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=gen_lr,
            betas=(0.9, 0.999)
        )
        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=disc_lr,
            betas=(0.9, 0.999)
        )
        
        # Schedulers
        # TODO: Implement custom schedulers based on config
        
        # Metric calculator
        eval_cfg = config.get('evaluation', {})
        self.metric_calculator = MetricCalculator(
            metrics=eval_cfg.get('metrics', ['psnr', 'ssim'])
        )
        
        # Setup logging
        log_dir = os.path.join('logs', 'ESRGAN')
        os.makedirs(log_dir, exist_ok=True)
        self.logger = setup_logger(log_dir)
        
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # Checkpoint directory
        self.checkpoint_dir = os.path.join('checkpoints', 'ESRGAN')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_psnr = 0.0
        self.is_pretraining = True
    
    def train_pretrain_step(self, lr_imgs: torch.Tensor, hr_imgs: torch.Tensor) -> dict:
        """
        Pretrain generator with pixel loss only.
        
        Args:
            lr_imgs: Low-resolution images
            hr_imgs: High-resolution images
            
        Returns:
            dict: Loss dictionary
        """
        # TODO: Implement pretraining step
        # 1. Forward pass through generator
        # 2. Calculate pixel loss
        # 3. Backward pass and optimize
        
        self.optimizer_g.zero_grad()
        
        sr_imgs = self.generator(lr_imgs)
        loss = self.pixel_loss(sr_imgs, hr_imgs)
        
        loss.backward()
        self.optimizer_g.step()
        
        return {'pixel_loss': loss.item()}
    
    def train_gan_step(self, lr_imgs: torch.Tensor, hr_imgs: torch.Tensor) -> dict:
        """
        Train with GAN loss.
        
        Args:
            lr_imgs: Low-resolution images
            hr_imgs: High-resolution images
            
        Returns:
            dict: Loss dictionary
        """
        # TODO: Implement GAN training step
        # 1. Update discriminator
        #    - Forward real images
        #    - Forward fake images (detached)
        #    - Calculate discriminator loss
        #    - Backward and optimize
        # 2. Update generator
        #    - Forward fake images
        #    - Calculate adversarial loss
        #    - Calculate perceptual loss
        #    - Calculate pixel loss (optional)
        #    - Backward and optimize
        
        # Generate SR images
        sr_imgs = self.generator(lr_imgs)
        
        # Update Discriminator
        self.optimizer_d.zero_grad()
        
        real_pred = self.discriminator(hr_imgs)
        fake_pred = self.discriminator(sr_imgs.detach())
        
        # Calculate discriminator loss (RaGAN)
        d_loss = self.adversarial_loss(real_pred, fake_pred, is_disc=True)
        
        d_loss.backward()
        self.optimizer_d.step()
        
        # Update Generator
        self.optimizer_g.zero_grad()
        
        fake_pred = self.discriminator(sr_imgs)
        real_pred = self.discriminator(hr_imgs)
        
        # Adversarial loss
        g_adv_loss = self.adversarial_loss(real_pred, fake_pred, is_disc=False)
        
        # Perceptual loss
        g_perceptual_loss = self.perceptual_loss(sr_imgs, hr_imgs)
        
        # Pixel loss
        g_pixel_loss = self.pixel_loss(sr_imgs, hr_imgs)
        
        # Total generator loss
        g_loss = (
            self.adversarial_weight * g_adv_loss +
            self.perceptual_weight * g_perceptual_loss +
            self.pixel_weight * g_pixel_loss
        )
        
        g_loss.backward()
        self.optimizer_g.step()
        
        return {
            'd_loss': d_loss.item(),
            'g_loss': g_loss.item(),
            'g_adv_loss': g_adv_loss.item(),
            'g_perceptual_loss': g_perceptual_loss.item(),
            'g_pixel_loss': g_pixel_loss.item()
        }
    
    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.generator.train()
        self.discriminator.train()
        
        loss_meters = {}
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}/{self.epochs}')
        
        for batch_idx, (lr_imgs, hr_imgs) in enumerate(pbar):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            # Pretraining or GAN training
            if self.is_pretraining:
                losses = self.train_pretrain_step(lr_imgs, hr_imgs)
            else:
                losses = self.train_gan_step(lr_imgs, hr_imgs)
            
            # Update meters
            for key, value in losses.items():
                if key not in loss_meters:
                    loss_meters[key] = AverageMeter()
                loss_meters[key].update(value, lr_imgs.size(0))
            
            self.global_step += 1
            
            # Logging
            if self.global_step % self.log_freq == 0:
                postfix = {k: f'{v.avg:.4f}' for k, v in loss_meters.items()}
                pbar.set_postfix(postfix)
        
        return {k: v.avg for k, v in loss_meters.items()}
    
    @torch.no_grad()
    def validate(self) -> dict:
        """Validate the generator."""
        self.generator.eval()
        
        metrics_sum = {metric: 0.0 for metric in self.metric_calculator.metrics}
        num_samples = 0
        
        for lr_imgs, hr_imgs in tqdm(self.val_loader, desc='Validation'):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            sr_imgs = self.generator(lr_imgs)
            
            for i in range(sr_imgs.size(0)):
                metrics = self.metric_calculator.calculate(sr_imgs[i], hr_imgs[i])
                for key, value in metrics.items():
                    metrics_sum[key] += value
                num_samples += 1
        
        return {key: value / num_samples for key, value in metrics_sum.items()}
    
    def train(self, resume: str = None):
        """Main training loop."""
        self.logger.info(f"Starting ESRGAN training")
        self.logger.info(f"Pretrain epochs: {self.pretrain_epochs}, Total epochs: {self.epochs}")
        
        for epoch in range(self.current_epoch, self.epochs):
            self.current_epoch = epoch + 1
            
            # Switch from pretraining to GAN training
            if self.current_epoch > self.pretrain_epochs:
                self.is_pretraining = False
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            
            log_str = f"Epoch {self.current_epoch} ({'Pretrain' if self.is_pretraining else 'GAN'}):"
            for key, value in train_metrics.items():
                log_str += f" {key} = {value:.4f}"
            self.logger.info(log_str)
            
            # Validate
            if self.current_epoch % self.val_freq == 0:
                val_metrics = self.validate()
                
                log_str = f"Epoch {self.current_epoch} Validation:"
                for key, value in val_metrics.items():
                    log_str += f" {key.upper()} = {value:.4f}"
                
                self.logger.info(log_str)
                
                # Save best model
                if 'psnr' in val_metrics and val_metrics['psnr'] > self.best_psnr:
                    self.best_psnr = val_metrics['psnr']
                    self.save_checkpoint('best_model.pth')
            
            # Save checkpoint
            if self.current_epoch % self.save_freq == 0:
                self.save_checkpoint(f'checkpoint_epoch_{self.current_epoch}.pth')
        
        self.logger.info("Training completed!")
        self.writer.close()
    
    def save_checkpoint(self, filename: str):
        """Save training checkpoint."""
        state = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'best_psnr': self.best_psnr,
            'is_pretraining': self.is_pretraining,
            'config': self.config
        }
        
        save_checkpoint(state, self.checkpoint_dir, filename)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train ESRGAN model')
    parser.add_argument('--config', type=str, default='configs/esrgan.yaml', help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seed
    set_random_seed(config.get('seed', 42), config.get('deterministic', False))
    
    # Setup device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build models
    print("Building ESRGAN...")
    generator, discriminator = build_esrgan(config)
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader = create_dataloader(config, mode='train')
    val_loader = create_dataloader(config, mode='val')
    
    # Create trainer and start training
    trainer = ESRGANTrainer(config, generator, discriminator, train_loader, val_loader, device)
    trainer.train(resume=args.resume)


if __name__ == '__main__':
    main()
