"""
Degradation utilities for creating low-resolution images from high-resolution images.

This module implements various degradation functions:
- Gaussian blur
- Gaussian noise
- JPEG compression
- Bicubic downsampling
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional
import cv2
from scipy import ndimage
from io import BytesIO
from PIL import Image


def gaussian_kernel_2d(kernel_size: int, sigma: float) -> torch.Tensor:
    """
    Create a 2D Gaussian kernel.
    
    Args:
        kernel_size (int): Size of the kernel (should be odd)
        sigma (float): Standard deviation of the Gaussian
        
    Returns:
        torch.Tensor: 2D Gaussian kernel of shape (kernel_size, kernel_size)
    """
    # TODO: Implement 2D Gaussian kernel generation
    # 1. Create 1D Gaussian
    # 2. Outer product to get 2D kernel
    # 3. Normalize
    
    kernel_range = torch.arange(kernel_size, dtype=torch.float32)
    kernel_range = kernel_range - kernel_size // 2
    
    gaussian_1d = torch.exp(-0.5 * (kernel_range / sigma) ** 2)
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    
    kernel_2d = gaussian_1d[:, None] * gaussian_1d[None, :]
    
    return kernel_2d


def apply_gaussian_blur(
    img: torch.Tensor,
    kernel_size: int = 7,
    sigma: float = 1.5
) -> torch.Tensor:
    """
    Apply Gaussian blur to an image.
    
    Args:
        img (torch.Tensor): Input image (B, C, H, W) or (C, H, W)
        kernel_size (int): Size of Gaussian kernel (odd number)
        sigma (float): Standard deviation of Gaussian
        
    Returns:
        torch.Tensor: Blurred image with same shape as input
    """
    # TODO: Implement Gaussian blur using conv2d
    # 1. Generate Gaussian kernel
    # 2. Expand kernel for each channel
    # 3. Apply convolution with padding
    
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure odd kernel size
    
    # Add batch dimension if needed
    if img.dim() == 3:
        img = img.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    B, C, H, W = img.shape
    
    # Create Gaussian kernel
    kernel = gaussian_kernel_2d(kernel_size, sigma)
    kernel = kernel.to(img.device).to(img.dtype)
    
    # Expand kernel for each channel
    kernel = kernel.view(1, 1, kernel_size, kernel_size)
    kernel = kernel.repeat(C, 1, 1, 1)
    
    # Apply convolution with padding
    padding = kernel_size // 2
    blurred = F.conv2d(img, kernel, padding=padding, groups=C)
    
    if squeeze:
        blurred = blurred.squeeze(0)
    
    return blurred


def add_gaussian_noise(
    img: torch.Tensor,
    sigma: float = 10.0,
    noise_range: Tuple[float, float] = (0.0, 255.0)
) -> torch.Tensor:
    """
    Add Gaussian noise to an image.
    
    Args:
        img (torch.Tensor): Input image (B, C, H, W) or (C, H, W)
        sigma (float): Standard deviation of noise
        noise_range (tuple): Range for noise (min, max)
        
    Returns:
        torch.Tensor: Noisy image with same shape as input
    """
    # TODO: Implement Gaussian noise addition
    # 1. Generate Gaussian noise
    # 2. Add to image
    # 3. Clip to valid range
    
    noise = torch.randn_like(img) * (sigma / 255.0)
    noisy_img = img + noise
    
    # Clip to valid range
    noisy_img = torch.clamp(noisy_img, noise_range[0] / 255.0, noise_range[1] / 255.0)
    
    return noisy_img


def apply_jpeg_compression(
    img: torch.Tensor,
    quality: int = 75
) -> torch.Tensor:
    """
    Apply JPEG compression to an image.
    
    Args:
        img (torch.Tensor): Input image (C, H, W) in range [0, 1]
        quality (int): JPEG quality (1-100)
        
    Returns:
        torch.Tensor: Compressed image with same shape as input
    """
    # TODO: Implement JPEG compression
    # 1. Convert tensor to PIL Image
    # 2. Save with JPEG compression to buffer
    # 3. Load back and convert to tensor
    
    # Convert to numpy and PIL
    img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img_pil = Image.fromarray(img_np)
    
    # Apply JPEG compression
    buffer = BytesIO()
    img_pil.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    
    # Load back
    img_compressed = Image.open(buffer)
    img_compressed = torch.from_numpy(np.array(img_compressed)).float() / 255.0
    img_compressed = img_compressed.permute(2, 0, 1)
    
    return img_compressed.to(img.device)


def bicubic_downsample(
    img: torch.Tensor,
    scale_factor: int
) -> torch.Tensor:
    """
    Downsample image using bicubic interpolation.
    
    Args:
        img (torch.Tensor): Input image (B, C, H, W) or (C, H, W)
        scale_factor (int): Downsampling factor
        
    Returns:
        torch.Tensor: Downsampled image
    """
    # TODO: Implement bicubic downsampling
    # Use F.interpolate with bicubic mode
    
    if img.dim() == 3:
        img = img.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    B, C, H, W = img.shape
    new_H, new_W = H // scale_factor, W // scale_factor
    
    downsampled = F.interpolate(
        img,
        size=(new_H, new_W),
        mode='bicubic',
        align_corners=False
    )
    
    if squeeze:
        downsampled = downsampled.squeeze(0)
    
    return downsampled


def bicubic_upsample(
    img: torch.Tensor,
    scale_factor: int
) -> torch.Tensor:
    """
    Upsample image using bicubic interpolation.
    
    Args:
        img (torch.Tensor): Input image (B, C, H, W) or (C, H, W)
        scale_factor (int): Upsampling factor
        
    Returns:
        torch.Tensor: Upsampled image
    """
    if img.dim() == 3:
        img = img.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    
    B, C, H, W = img.shape
    new_H, new_W = H * scale_factor, W * scale_factor
    
    upsampled = F.interpolate(
        img,
        size=(new_H, new_W),
        mode='bicubic',
        align_corners=False
    )
    
    if squeeze:
        upsampled = upsampled.squeeze(0)
    
    return upsampled


def create_lr_image(
    hr_img: torch.Tensor,
    scale_factor: int,
    blur_config: Optional[dict] = None,
    noise_config: Optional[dict] = None,
    compression_config: Optional[dict] = None
) -> torch.Tensor:
    """
    Create low-resolution image from high-resolution image with degradations.
    
    Args:
        hr_img (torch.Tensor): High-resolution image (C, H, W) in range [0, 1]
        scale_factor (int): Downsampling factor (2, 4, or 8)
        blur_config (dict, optional): Blur configuration with 'kernel_size' and 'sigma'
        noise_config (dict, optional): Noise configuration with 'sigma'
        compression_config (dict, optional): Compression configuration with 'quality'
        
    Returns:
        torch.Tensor: Low-resolution degraded image
    """
    # TODO: Implement complete degradation pipeline
    # 1. Apply blur (if enabled)
    # 2. Downsample
    # 3. Add noise (if enabled)
    # 4. Apply compression (if enabled)
    
    lr_img = hr_img
    
    # Apply blur
    if blur_config and blur_config.get('enabled', False):
        lr_img = apply_gaussian_blur(
            lr_img,
            kernel_size=blur_config.get('kernel_size', 7),
            sigma=blur_config.get('sigma', 1.5)
        )
    
    # Downsample
    lr_img = bicubic_downsample(lr_img, scale_factor)
    
    # Add noise
    if noise_config and noise_config.get('enabled', False):
        lr_img = add_gaussian_noise(
            lr_img,
            sigma=noise_config.get('sigma', 10.0)
        )
    
    # Apply JPEG compression
    if compression_config and compression_config.get('enabled', False):
        lr_img = apply_jpeg_compression(
            lr_img,
            quality=compression_config.get('quality', 75)
        )
    
    return lr_img


if __name__ == "__main__":
    # Test degradation functions
    print("Testing degradation functions...")
    
    # Create a dummy high-resolution image
    hr_img = torch.rand(3, 256, 256)
    
    print(f"HR image shape: {hr_img.shape}")
    
    # Test blur
    blurred = apply_gaussian_blur(hr_img, kernel_size=7, sigma=1.5)
    print(f"Blurred image shape: {blurred.shape}")
    
    # Test noise
    noisy = add_gaussian_noise(hr_img, sigma=10.0)
    print(f"Noisy image shape: {noisy.shape}")
    
    # Test downsampling
    lr_img = bicubic_downsample(hr_img, scale_factor=4)
    print(f"LR image shape: {lr_img.shape}")
    
    # Test complete pipeline
    lr_degraded = create_lr_image(
        hr_img,
        scale_factor=4,
        blur_config={'enabled': True, 'kernel_size': 7, 'sigma': 1.5},
        noise_config={'enabled': True, 'sigma': 10.0}
    )
    print(f"LR degraded image shape: {lr_degraded.shape}")
    
    print("All tests passed!")
