"""
Unit tests for evaluation metrics.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from utils.metrics import calculate_psnr, calculate_ssim, MetricCalculator


def test_psnr_identical():
    """Test PSNR for identical images."""
    img = torch.rand(3, 64, 64)
    psnr = calculate_psnr(img, img)
    
    assert psnr == float('inf')


def test_psnr_different():
    """Test PSNR for different images."""
    img1 = torch.rand(3, 64, 64)
    img2 = torch.rand(3, 64, 64)
    psnr = calculate_psnr(img1, img2)
    
    assert psnr > 0
    assert psnr < 100  # Reasonable upper bound


def test_ssim_identical():
    """Test SSIM for identical images."""
    img = torch.rand(3, 64, 64)
    ssim = calculate_ssim(img, img)
    
    assert abs(ssim - 1.0) < 0.01  # Should be close to 1


def test_ssim_different():
    """Test SSIM for different images."""
    img1 = torch.rand(3, 64, 64)
    img2 = torch.rand(3, 64, 64)
    ssim = calculate_ssim(img1, img2)
    
    assert -1 <= ssim <= 1


def test_metric_calculator():
    """Test metric calculator."""
    calculator = MetricCalculator(metrics=['psnr', 'ssim'])
    
    img1 = torch.rand(3, 64, 64)
    img2 = img1 + torch.randn(3, 64, 64) * 0.1
    
    results = calculator.calculate(img1, img2)
    
    assert 'psnr' in results
    assert 'ssim' in results
    assert results['psnr'] > 0
    assert 0 <= results['ssim'] <= 1


if __name__ == '__main__':
    pytest.main([__file__])
