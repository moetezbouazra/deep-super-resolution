"""
Unit tests for model architectures.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from models import SRCNN, RRDBNet, VGGDiscriminator, SwinIR


def test_srcnn():
    """Test SRCNN model."""
    model = SRCNN(scale_factor=2)
    x = torch.randn(1, 3, 64, 64)
    y = model(x)
    
    assert y.shape == x.shape
    assert not torch.isnan(y).any()


def test_esrgan_generator():
    """Test ESRGAN generator."""
    model = RRDBNet(scale_factor=4, num_blocks=3)  # Smaller for testing
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    
    assert y.shape == (1, 3, 128, 128)
    assert not torch.isnan(y).any()


def test_esrgan_discriminator():
    """Test ESRGAN discriminator."""
    model = VGGDiscriminator()
    x = torch.randn(1, 3, 128, 128)
    y = model(x)
    
    assert y.shape == (1, 1)
    assert not torch.isnan(y).any()


def test_swinir():
    """Test SwinIR model."""
    model = SwinIR(
        upscale=4,
        depths=[2, 2],  # Smaller for testing
        num_heads=[2, 2]
    )
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    
    assert y.shape == (1, 3, 128, 128)
    assert not torch.isnan(y).any()


if __name__ == '__main__':
    pytest.main([__file__])
