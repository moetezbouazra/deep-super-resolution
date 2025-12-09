"""
Unit tests for degradation functions.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from utils.degradation import (
    apply_gaussian_blur,
    add_gaussian_noise,
    bicubic_downsample,
    bicubic_upsample,
    create_lr_image
)


def test_gaussian_blur():
    """Test Gaussian blur function."""
    img = torch.rand(3, 64, 64)
    blurred = apply_gaussian_blur(img, kernel_size=7, sigma=1.5)
    
    assert blurred.shape == img.shape
    assert torch.all(blurred >= 0) and torch.all(blurred <= 1)


def test_gaussian_noise():
    """Test Gaussian noise addition."""
    img = torch.rand(3, 64, 64)
    noisy = add_gaussian_noise(img, sigma=10.0)
    
    assert noisy.shape == img.shape
    assert torch.all(noisy >= 0) and torch.all(noisy <= 1)


def test_bicubic_downsample():
    """Test bicubic downsampling."""
    img = torch.rand(3, 64, 64)
    downsampled = bicubic_downsample(img, scale_factor=2)
    
    assert downsampled.shape == (3, 32, 32)


def test_bicubic_upsample():
    """Test bicubic upsampling."""
    img = torch.rand(3, 32, 32)
    upsampled = bicubic_upsample(img, scale_factor=2)
    
    assert upsampled.shape == (3, 64, 64)


def test_create_lr_image():
    """Test complete LR image creation pipeline."""
    hr_img = torch.rand(3, 128, 128)
    
    lr_img = create_lr_image(
        hr_img,
        scale_factor=4,
        blur_config={'enabled': True, 'kernel_size': 7, 'sigma': 1.5},
        noise_config={'enabled': True, 'sigma': 10.0}
    )
    
    assert lr_img.shape == (3, 32, 32)
    assert torch.all(lr_img >= 0) and torch.all(lr_img <= 1)


if __name__ == '__main__':
    pytest.main([__file__])
