"""
Loss functions for super-resolution models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19
from typing import List, Optional


class VGGPerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG19 features.
    
    Computes L1 distance between feature maps of VGG19.
    
    Args:
        layers (list): List of VGG layer names to use for loss
        weights (list, optional): Weights for each layer
        use_input_norm (bool): Whether to normalize input
    """
    
    def __init__(
        self,
        layers: List[str] = ['relu5_4'],
        weights: Optional[List[float]] = None,
        use_input_norm: bool = True
    ):
        super(VGGPerceptualLoss, self).__init__()
        
        self.layers = layers
        self.weights = weights or [1.0] * len(layers)
        self.use_input_norm = use_input_norm
        
        # TODO: Implement VGG feature extractor
        # 1. Load pretrained VGG19
        # 2. Register hooks for specified layers
        # 3. Set to eval mode and freeze parameters
        
        # Load VGG19
        vgg = vgg19(pretrained=True).features
        
        # Layer name to index mapping
        layer_name_mapping = {
            'relu1_1': 1,
            'relu1_2': 3,
            'relu2_1': 6,
            'relu2_2': 8,
            'relu3_1': 11,
            'relu3_2': 13,
            'relu3_3': 15,
            'relu3_4': 17,
            'relu4_1': 20,
            'relu4_2': 22,
            'relu4_3': 24,
            'relu4_4': 26,
            'relu5_1': 29,
            'relu5_2': 31,
            'relu5_3': 33,
            'relu5_4': 35,
        }
        
        # Create feature extractor up to deepest layer
        max_idx = max([layer_name_mapping[layer] for layer in layers])
        self.vgg = nn.Sequential(*list(vgg.children())[:max_idx + 1])
        
        # Store layer indices
        self.layer_indices = [layer_name_mapping[layer] for layer in layers]
        
        # Freeze VGG parameters
        for param in self.vgg.parameters():
            param.requires_grad = False
        
        self.vgg.eval()
        
        # ImageNet normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input to ImageNet statistics."""
        return (x - self.mean) / self.std
    
    def _extract_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract features from specified VGG layers.
        
        Args:
            x (torch.Tensor): Input image (B, 3, H, W)
            
        Returns:
            list: List of feature tensors
        """
        # TODO: Implement feature extraction
        features = []
        
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layer_indices:
                features.append(x)
        
        return features
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss.
        
        Args:
            pred (torch.Tensor): Predicted image (B, 3, H, W) in range [0, 1]
            target (torch.Tensor): Target image (B, 3, H, W) in range [0, 1]
            
        Returns:
            torch.Tensor: Perceptual loss value
        """
        # TODO: Implement perceptual loss computation
        # 1. Normalize inputs if needed
        # 2. Extract features from both images
        # 3. Compute L1 loss between features
        # 4. Weight and sum losses
        
        if self.use_input_norm:
            pred = self._normalize_input(pred)
            target = self._normalize_input(target)
        
        pred_features = self._extract_features(pred)
        target_features = self._extract_features(target)
        
        loss = 0.0
        for i, (pred_feat, target_feat) in enumerate(zip(pred_features, target_features)):
            loss += self.weights[i] * F.l1_loss(pred_feat, target_feat)
        
        return loss


class GANLoss(nn.Module):
    """
    GAN loss (vanilla, LSGAN, or WGAN).
    
    Args:
        gan_type (str): Type of GAN loss ('vanilla', 'lsgan', 'wgan', 'ragan')
        real_label_val (float): Label value for real images
        fake_label_val (float): Label value for fake images
    """
    
    def __init__(
        self,
        gan_type: str = 'vanilla',
        real_label_val: float = 1.0,
        fake_label_val: float = 0.0
    ):
        super(GANLoss, self).__init__()
        
        self.gan_type = gan_type.lower()
        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val
        
        # TODO: Set up appropriate loss function based on GAN type
        if gan_type == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_type == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_type == 'wgan':
            self.loss = None  # WGAN doesn't use a loss function
        elif gan_type == 'ragan':
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise NotImplementedError(f'GAN type {gan_type} is not implemented')
    
    def forward(
        self,
        pred: torch.Tensor,
        target_is_real: bool,
        is_disc: bool = False
    ) -> torch.Tensor:
        """
        Compute GAN loss.
        
        Args:
            pred (torch.Tensor): Discriminator prediction
            target_is_real (bool): Whether target is real
            is_disc (bool): Whether this is for discriminator or generator
            
        Returns:
            torch.Tensor: GAN loss value
        """
        # TODO: Implement GAN loss computation for different types
        if self.gan_type == 'wgan':
            if target_is_real:
                loss = -pred.mean()
            else:
                loss = pred.mean()
        else:
            target_label = self.real_label_val if target_is_real else self.fake_label_val
            target_tensor = torch.full_like(pred, target_label)
            loss = self.loss(pred, target_tensor)
        
        return loss


class RelativisticGANLoss(nn.Module):
    """
    Relativistic average GAN loss (RaGAN).
    
    Used in ESRGAN for more stable training.
    
    Args:
        gan_type (str): Type of base GAN loss ('vanilla' or 'lsgan')
    """
    
    def __init__(self, gan_type: str = 'vanilla'):
        super(RelativisticGANLoss, self).__init__()
        
        self.gan_type = gan_type
        
        if gan_type == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_type == 'lsgan':
            self.loss = nn.MSELoss()
        else:
            raise NotImplementedError(f'GAN type {gan_type} not supported')
    
    def forward(
        self,
        real_pred: torch.Tensor,
        fake_pred: torch.Tensor,
        is_disc: bool = False
    ) -> torch.Tensor:
        """
        Compute relativistic GAN loss.
        
        Args:
            real_pred (torch.Tensor): Discriminator prediction on real images
            fake_pred (torch.Tensor): Discriminator prediction on fake images
            is_disc (bool): Whether computing loss for discriminator
            
        Returns:
            torch.Tensor: RaGAN loss value
        """
        # TODO: Implement relativistic GAN loss
        # For discriminator: D(real) - E[D(fake)] should be positive
        # For generator: D(fake) - E[D(real)] should be positive
        
        if is_disc:
            # Discriminator loss
            loss_real = self.loss(
                real_pred - torch.mean(fake_pred),
                torch.ones_like(real_pred)
            )
            loss_fake = self.loss(
                fake_pred - torch.mean(real_pred),
                torch.zeros_like(fake_pred)
            )
            loss = (loss_real + loss_fake) / 2
        else:
            # Generator loss
            loss_real = self.loss(
                real_pred - torch.mean(fake_pred),
                torch.zeros_like(real_pred)
            )
            loss_fake = self.loss(
                fake_pred - torch.mean(real_pred),
                torch.ones_like(fake_pred)
            )
            loss = (loss_real + loss_fake) / 2
        
        return loss


class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss (L1 variant).
    
    More robust to outliers than L2 loss.
    
    Args:
        eps (float): Small constant for numerical stability
    """
    
    def __init__(self, eps: float = 1e-6):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Charbonnier loss."""
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps)
        return torch.mean(loss)


def build_loss(config: dict, loss_type: str) -> nn.Module:
    """
    Build loss function from configuration.
    
    Args:
        config (dict): Configuration dictionary
        loss_type (str): Type of loss to build
        
    Returns:
        nn.Module: Loss function
    """
    loss_cfg = config.get('loss', {})
    
    if loss_type == 'mse':
        return nn.MSELoss()
    
    elif loss_type == 'l1':
        return nn.L1Loss()
    
    elif loss_type == 'charbonnier':
        return CharbonnierLoss()
    
    elif loss_type == 'perceptual':
        perceptual_cfg = loss_cfg.get('perceptual', {})
        return VGGPerceptualLoss(
            layers=perceptual_cfg.get('layers', ['relu5_4'])
        )
    
    elif loss_type == 'gan':
        gan_cfg = loss_cfg.get('adversarial', {})
        gan_type = gan_cfg.get('type', 'vanilla').lower()
        
        if 'ragan' in gan_type:
            return RelativisticGANLoss(gan_type='vanilla')
        else:
            return GANLoss(gan_type=gan_type)
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Create dummy data
    pred = torch.randn(2, 3, 64, 64)
    target = torch.randn(2, 3, 64, 64)
    
    # Test MSE
    mse_loss = nn.MSELoss()
    loss = mse_loss(pred, target)
    print(f"MSE Loss: {loss.item():.4f}")
    
    # Test L1
    l1_loss = nn.L1Loss()
    loss = l1_loss(pred, target)
    print(f"L1 Loss: {loss.item():.4f}")
    
    # Test Charbonnier
    char_loss = CharbonnierLoss()
    loss = char_loss(pred, target)
    print(f"Charbonnier Loss: {loss.item():.4f}")
    
    print("Loss function tests completed!")
