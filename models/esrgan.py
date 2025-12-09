"""
ESRGAN (Enhanced Super-Resolution Generative Adversarial Networks)

Paper: "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks"
       by Xintao Wang et al. (ECCVW 2018)

This implementation includes:
- RRDB-based Generator (Residual-in-Residual Dense Block)
- VGG-style Discriminator with Relativistic average GAN
- Perceptual loss using VGG features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class DenseBlock(nn.Module):
    """
    Dense block with 5 convolutional layers.
    Each layer takes all previous feature maps as input.
    
    Args:
        num_features (int): Number of input feature channels
        num_grow_channels (int): Growth rate (channels added per layer)
    """
    
    def __init__(self, num_features: int = 64, num_grow_channels: int = 32):
        super(DenseBlock, self).__init__()
        
        # TODO: Implement dense block architecture
        # - 5 convolutional layers with growth rate
        # - Each layer uses 3x3 kernels
        # - Use LeakyReLU activation
        # - Implement concatenation of previous features
        
        self.conv1 = nn.Conv2d(num_features, num_grow_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_features + num_grow_channels, num_grow_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_features + 2 * num_grow_channels, num_grow_channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_features + 3 * num_grow_channels, num_grow_channels, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_features + 4 * num_grow_channels, num_features, 3, 1, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dense connections."""
        # TODO: Implement forward pass with concatenation
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        
        return x5 * 0.2 + x  # Residual scaling


class RRDB(nn.Module):
    """
    Residual-in-Residual Dense Block.
    
    Combines multiple dense blocks with residual connections.
    
    Args:
        num_features (int): Number of feature channels
        num_grow_channels (int): Growth rate in dense blocks
    """
    
    def __init__(self, num_features: int = 64, num_grow_channels: int = 32):
        super(RRDB, self).__init__()
        
        self.dense_block1 = DenseBlock(num_features, num_grow_channels)
        self.dense_block2 = DenseBlock(num_features, num_grow_channels)
        self.dense_block3 = DenseBlock(num_features, num_grow_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with nested residual connections."""
        # TODO: Implement RRDB forward pass
        # - Pass through 3 dense blocks
        # - Add residual connection with scaling (0.2)
        
        out = self.dense_block1(x)
        out = self.dense_block2(out)
        out = self.dense_block3(out)
        
        return out * 0.2 + x  # Residual scaling


class RRDBNet(nn.Module):
    """
    ESRGAN Generator: RRDB-based network.
    
    Args:
        num_channels (int): Number of input/output channels
        num_features (int): Number of base feature channels
        num_blocks (int): Number of RRDB blocks
        num_grow_channels (int): Growth rate in dense blocks
        scale_factor (int): Upscaling factor (2, 4, or 8)
    """
    
    def __init__(
        self,
        num_channels: int = 3,
        num_features: int = 64,
        num_blocks: int = 23,
        num_grow_channels: int = 32,
        scale_factor: int = 4
    ):
        super(RRDBNet, self).__init__()
        
        self.scale_factor = scale_factor
        
        # First convolution
        self.conv_first = nn.Conv2d(num_channels, num_features, 3, 1, 1)
        
        # RRDB blocks
        self.rrdb_blocks = nn.ModuleList([
            RRDB(num_features, num_grow_channels) for _ in range(num_blocks)
        ])
        
        # Middle convolution
        self.conv_body = nn.Conv2d(num_features, num_features, 3, 1, 1)
        
        # Upsampling layers
        # TODO: Implement upsampling based on scale_factor
        # - Use sub-pixel convolution (PixelShuffle)
        # - For scale 4: two 2x upsample layers
        # - For scale 8: three 2x upsample layers
        
        self.upsampling = nn.Sequential()
        if scale_factor == 2 or scale_factor == 4 or scale_factor == 8:
            for _ in range(scale_factor // 2):
                self.upsampling.add_module(
                    f'upsample_{_}',
                    nn.Sequential(
                        nn.Conv2d(num_features, num_features * 4, 3, 1, 1),
                        nn.PixelShuffle(2),
                        nn.LeakyReLU(negative_slope=0.2, inplace=True)
                    )
                )
        
        # Final convolution
        self.conv_last = nn.Sequential(
            nn.Conv2d(num_features, num_features, 3, 1, 1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(num_features, num_channels, 3, 1, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of ESRGAN generator.
        
        Args:
            x (torch.Tensor): Low-resolution input (B, C, H, W)
            
        Returns:
            torch.Tensor: High-resolution output (B, C, H*scale, W*scale)
        """
        # TODO: Implement forward pass
        # 1. First convolution
        # 2. Pass through RRDB blocks
        # 3. Middle convolution + residual
        # 4. Upsampling
        # 5. Final convolution
        
        feat = self.conv_first(x)
        body_feat = feat
        
        for block in self.rrdb_blocks:
            body_feat = block(body_feat)
        
        body_feat = self.conv_body(body_feat)
        feat = feat + body_feat
        
        feat = self.upsampling(feat)
        out = self.conv_last(feat)
        
        return out


class VGGDiscriminator(nn.Module):
    """
    VGG-style discriminator for ESRGAN.
    
    Args:
        num_channels (int): Number of input channels
        num_features (int): Base number of feature channels
        num_layers (int): Number of convolutional layers
    """
    
    def __init__(
        self,
        num_channels: int = 3,
        num_features: int = 64,
        num_layers: int = 5
    ):
        super(VGGDiscriminator, self).__init__()
        
        # TODO: Implement VGG-style discriminator
        # - Convolutional layers with stride 2 for downsampling
        # - BatchNorm after each conv (except first)
        # - LeakyReLU activation
        # - Final FC layers for classification
        
        layers = []
        in_channels = num_channels
        
        for i in range(num_layers):
            out_channels = num_features * (2 ** min(i, 3))
            
            # Two conv blocks per stage
            layers.append(nn.Conv2d(in_channels, out_channels, 3, 1, 1))
            layers.append(nn.LeakyReLU(0.2, True))
            
            layers.append(nn.Conv2d(out_channels, out_channels, 4, 2, 1))
            if i > 0:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, True))
            
            in_channels = out_channels
        
        self.features = nn.Sequential(*layers)
        
        # TODO: Add adaptive pooling and classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, 1024),
            nn.LeakyReLU(0.2, True),
            nn.Linear(1024, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of discriminator.
        
        Args:
            x (torch.Tensor): Input image (B, C, H, W)
            
        Returns:
            torch.Tensor: Discriminator score (B, 1)
        """
        feat = self.features(x)
        out = self.classifier(feat)
        return out


def build_esrgan(config: dict) -> tuple:
    """
    Build ESRGAN generator and discriminator from configuration.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        tuple: (generator, discriminator)
    """
    model_cfg = config.get('model', {})
    gen_cfg = model_cfg.get('generator', {})
    disc_cfg = model_cfg.get('discriminator', {})
    
    generator = RRDBNet(
        num_channels=gen_cfg.get('num_channels', 3),
        num_features=gen_cfg.get('num_features', 64),
        num_blocks=gen_cfg.get('num_blocks', 23),
        num_grow_channels=gen_cfg.get('num_grow_channels', 32),
        scale_factor=model_cfg.get('scale_factor', 4)
    )
    
    discriminator = VGGDiscriminator(
        num_channels=disc_cfg.get('num_channels', 3),
        num_features=disc_cfg.get('num_features', 64),
        num_layers=disc_cfg.get('num_layers', 5)
    )
    
    return generator, discriminator


if __name__ == "__main__":
    # Simple test
    generator = RRDBNet(scale_factor=4)
    discriminator = VGGDiscriminator()
    
    x = torch.randn(1, 3, 32, 32)
    sr = generator(x)
    score = discriminator(sr)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {sr.shape}")
    print(f"Discriminator output: {score.shape}")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
