"""
SRCNN (Super-Resolution Convolutional Neural Network)

Paper: "Image Super-Resolution Using Deep Convolutional Networks"
       by Chao Dong et al. (ECCV 2014)

This is a simple three-layer convolutional network for single image super-resolution.
Architecture: Conv(f1,n1) -> ReLU -> Conv(f2,n2) -> ReLU -> Conv(f3,c)

The model operates on bicubic-upsampled LR images.
"""

import torch
import torch.nn as nn


class SRCNN(nn.Module):
    """
    SRCNN model for image super-resolution.
    
    This network consists of three convolutional layers:
    1. Patch extraction and representation
    2. Non-linear mapping
    3. Reconstruction
    
    Args:
        num_channels (int): Number of input/output channels (typically 3 for RGB)
        scale_factor (int): Upscaling factor (2, 4, or 8)
        f1 (int): Filter size for first layer (default: 9)
        f2 (int): Filter size for second layer (default: 1)
        f3 (int): Filter size for third layer (default: 5)
        n1 (int): Number of filters in first layer (default: 64)
        n2 (int): Number of filters in second layer (default: 32)
    """
    
    def __init__(
        self,
        num_channels: int = 3,
        scale_factor: int = 2,
        f1: int = 9,
        f2: int = 1,
        f3: int = 5,
        n1: int = 64,
        n2: int = 32
    ):
        super(SRCNN, self).__init__()
        
        self.num_channels = num_channels
        self.scale_factor = scale_factor
        
        # Layer 1: Patch extraction and representation
        # Extracts overlapping patches and represents them as feature maps
        self.conv1 = nn.Conv2d(
            num_channels, n1, kernel_size=f1, padding=f1 // 2
        )
        self.relu1 = nn.ReLU(inplace=True)
        
        # Layer 2: Non-linear mapping
        # Maps feature representations to high-resolution patch representations
        self.conv2 = nn.Conv2d(
            n1, n2, kernel_size=f2, padding=f2 // 2
        )
        self.relu2 = nn.ReLU(inplace=True)
        
        # Layer 3: Reconstruction
        # Aggregates patch-wise representations to produce final HR image
        self.conv3 = nn.Conv2d(
            n2, num_channels, kernel_size=f3, padding=f3 // 2
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Initialize network weights.
        
        TODO: Implement proper weight initialization
        - Use He initialization for layers with ReLU
        - Consider using orthogonal initialization for better gradient flow
        """
        # TODO: Implement weight initialization
        pass
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of SRCNN.
        
        Note: Input should be bicubic-upsampled LR image to target size.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)
                             where H and W are already upsampled
        
        Returns:
            torch.Tensor: Super-resolved image of shape (B, C, H, W)
        """
        # TODO: Implement forward pass
        # 1. Pass through conv1 + relu1
        # 2. Pass through conv2 + relu2
        # 3. Pass through conv3
        # 4. Optionally add skip connection from input
        
        out = self.relu1(self.conv1(x))
        out = self.relu2(self.conv2(out))
        out = self.conv3(out)
        
        return out


def build_srcnn(config: dict) -> SRCNN:
    """
    Build SRCNN model from configuration.
    
    Args:
        config (dict): Configuration dictionary containing model parameters
        
    Returns:
        SRCNN: Initialized SRCNN model
    """
    model_cfg = config.get('model', {}).get('architecture', {})
    
    model = SRCNN(
        num_channels=model_cfg.get('num_channels', 3),
        scale_factor=config.get('model', {}).get('scale_factor', 2),
        f1=model_cfg.get('f1', 9),
        f2=model_cfg.get('f2', 1),
        f3=model_cfg.get('f3', 5),
        n1=model_cfg.get('n1', 64),
        n2=model_cfg.get('n2', 32)
    )
    
    return model


if __name__ == "__main__":
    # Simple test
    model = SRCNN(scale_factor=2)
    x = torch.randn(1, 3, 64, 64)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
