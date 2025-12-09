"""
Evaluation metrics for super-resolution models.

Implements:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- LPIPS (Learned Perceptual Image Patch Similarity)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional
import math


def calculate_psnr(
    img1: torch.Tensor,
    img2: torch.Tensor,
    max_val: float = 1.0,
    border: int = 0
) -> float:
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio) between two images.
    
    Args:
        img1 (torch.Tensor): First image (B, C, H, W) or (C, H, W)
        img2 (torch.Tensor): Second image (same shape as img1)
        max_val (float): Maximum possible pixel value
        border (int): Border pixels to exclude from calculation
        
    Returns:
        float: PSNR value in dB
    """
    # TODO: Implement PSNR calculation
    # PSNR = 10 * log10(MAX^2 / MSE)
    
    if border > 0:
        img1 = img1[..., border:-border, border:-border]
        img2 = img2[..., border:-border, border:-border]
    
    # Calculate MSE
    mse = torch.mean((img1 - img2) ** 2)
    
    if mse == 0:
        return float('inf')
    
    psnr = 10 * math.log10(max_val ** 2 / mse.item())
    
    return psnr


def calculate_ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    max_val: float = 1.0,
    border: int = 0
) -> float:
    """
    Calculate SSIM (Structural Similarity Index) between two images.
    
    Args:
        img1 (torch.Tensor): First image (B, C, H, W) or (C, H, W)
        img2 (torch.Tensor): Second image (same shape as img1)
        window_size (int): Size of Gaussian window
        max_val (float): Maximum possible pixel value
        border (int): Border pixels to exclude from calculation
        
    Returns:
        float: SSIM value (between -1 and 1, typically 0 to 1)
    """
    # TODO: Implement SSIM calculation
    # SSIM = (2*mu1*mu2 + C1)(2*sigma12 + C2) / ((mu1^2 + mu2^2 + C1)(sigma1^2 + sigma2^2 + C2))
    
    if border > 0:
        img1 = img1[..., border:-border, border:-border]
        img2 = img2[..., border:-border, border:-border]
    
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    
    # Constants for stability
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    
    # Create Gaussian window
    window = create_window(window_size, img1.size(1)).to(img1.device)
    
    # Calculate statistics
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=img1.size(1))
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=img2.size(1))
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=img1.size(1)) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=img2.size(1)) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=img1.size(1)) - mu1_mu2
    
    # Calculate SSIM
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def create_window(window_size: int, num_channels: int) -> torch.Tensor:
    """
    Create Gaussian window for SSIM calculation.
    
    Args:
        window_size (int): Size of the window
        num_channels (int): Number of channels
        
    Returns:
        torch.Tensor: Gaussian window
    """
    # TODO: Implement Gaussian window creation
    # Create 1D Gaussian kernel
    sigma = 1.5
    gauss = torch.Tensor([
        math.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
        for x in range(window_size)
    ])
    gauss = gauss / gauss.sum()
    
    # Create 2D kernel
    kernel_2d = gauss.unsqueeze(1) @ gauss.unsqueeze(0)
    window = kernel_2d.unsqueeze(0).unsqueeze(0)
    window = window.expand(num_channels, 1, window_size, window_size).contiguous()
    
    return window


class LPIPS(nn.Module):
    """
    LPIPS (Learned Perceptual Image Patch Similarity) metric.
    
    Uses pretrained network to compute perceptual similarity.
    Lower values indicate more similar images.
    
    Args:
        net (str): Network to use ('alex', 'vgg', 'squeeze')
        version (str): LPIPS version ('0.1' or '0.0')
    """
    
    def __init__(self, net: str = 'alex', version: str = '0.1'):
        super(LPIPS, self).__init__()
        
        # TODO: Implement LPIPS
        # This is a placeholder. In practice, you would:
        # 1. Load pretrained network (AlexNet, VGG, or SqueezeNet)
        # 2. Extract features from multiple layers
        # 3. Apply learned linear weights to features
        # 4. Compute L2 distance in feature space
        
        # For now, we'll use a simple implementation
        print("WARNING: LPIPS requires the 'lpips' package. Install with: pip install lpips")
        print("Using placeholder implementation.")
        
        self.net_type = net
        self.version = version
        self.initialized = False
        
        try:
            import lpips as lpips_lib
            self.lpips_model = lpips_lib.LPIPS(net=net, version=version)
            self.initialized = True
        except ImportError:
            self.lpips_model = None
            print("LPIPS package not installed. Metric will return 0.0")
    
    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """
        Calculate LPIPS distance.
        
        Args:
            img1 (torch.Tensor): First image (B, 3, H, W) in range [0, 1]
            img2 (torch.Tensor): Second image (B, 3, H, W) in range [0, 1]
            
        Returns:
            torch.Tensor: LPIPS distance (lower is better)
        """
        if not self.initialized or self.lpips_model is None:
            return torch.tensor(0.0)
        
        # LPIPS expects images in range [-1, 1]
        img1 = img1 * 2 - 1
        img2 = img2 * 2 - 1
        
        with torch.no_grad():
            dist = self.lpips_model(img1, img2)
        
        return dist.mean()


def calculate_lpips(
    img1: torch.Tensor,
    img2: torch.Tensor,
    net: str = 'alex'
) -> float:
    """
    Calculate LPIPS metric between two images.
    
    Args:
        img1 (torch.Tensor): First image (B, 3, H, W) or (3, H, W)
        img2 (torch.Tensor): Second image (same shape as img1)
        net (str): Network to use ('alex', 'vgg', 'squeeze')
        
    Returns:
        float: LPIPS value (lower is better, typically 0 to 1)
    """
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    
    lpips_fn = LPIPS(net=net)
    lpips_fn.eval()
    
    with torch.no_grad():
        score = lpips_fn(img1, img2)
    
    return score.item()


class MetricCalculator:
    """
    Unified metric calculator for all evaluation metrics.
    
    Args:
        metrics (list): List of metrics to calculate ('psnr', 'ssim', 'lpips')
        border (int): Border pixels to exclude from calculation
    """
    
    def __init__(self, metrics: list = ['psnr', 'ssim'], border: int = 0):
        self.metrics = metrics
        self.border = border
        
        # Initialize LPIPS if needed
        if 'lpips' in metrics:
            self.lpips_fn = LPIPS(net='alex')
            self.lpips_fn.eval()
        else:
            self.lpips_fn = None
    
    def calculate(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> dict:
        """
        Calculate all specified metrics.
        
        Args:
            pred (torch.Tensor): Predicted image (B, C, H, W) or (C, H, W)
            target (torch.Tensor): Ground truth image (same shape as pred)
            
        Returns:
            dict: Dictionary with metric names as keys and values
        """
        results = {}
        
        # Ensure images are in valid range
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)
        
        if 'psnr' in self.metrics:
            results['psnr'] = calculate_psnr(pred, target, border=self.border)
        
        if 'ssim' in self.metrics:
            results['ssim'] = calculate_ssim(pred, target, border=self.border)
        
        if 'lpips' in self.metrics and self.lpips_fn is not None:
            if pred.dim() == 3:
                pred = pred.unsqueeze(0)
                target = target.unsqueeze(0)
            
            with torch.no_grad():
                results['lpips'] = self.lpips_fn(pred, target).item()
        
        return results


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create dummy images
    img1 = torch.rand(1, 3, 64, 64)
    img2 = img1 + torch.randn(1, 3, 64, 64) * 0.1  # Add some noise
    
    # Calculate PSNR
    psnr = calculate_psnr(img1, img2)
    print(f"PSNR: {psnr:.2f} dB")
    
    # Calculate SSIM
    ssim = calculate_ssim(img1, img2)
    print(f"SSIM: {ssim:.4f}")
    
    # Test metric calculator
    calculator = MetricCalculator(metrics=['psnr', 'ssim'])
    results = calculator.calculate(img1, img2)
    print(f"Metrics: {results}")
    
    print("Metrics test completed!")
