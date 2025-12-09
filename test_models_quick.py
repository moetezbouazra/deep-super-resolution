#!/usr/bin/env python
"""
Quick test script to verify model architectures work correctly.
"""

import torch
from models import SRCNN, RRDBNet, VGGDiscriminator, SwinIR

def test_srcnn():
    print("Testing SRCNN...")
    model = SRCNN(scale_factor=2)
    x = torch.randn(1, 3, 64, 64)
    y = model(x)
    print(f"  Input: {x.shape} -> Output: {y.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("  ✓ SRCNN working\n")

def test_esrgan():
    print("Testing ESRGAN...")
    generator = RRDBNet(scale_factor=4, num_blocks=3)
    discriminator = VGGDiscriminator()
    
    x = torch.randn(1, 3, 32, 32)
    y = generator(x)
    score = discriminator(y)
    
    print(f"  Generator: {x.shape} -> {y.shape}")
    print(f"  Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"  Discriminator output: {score.shape}")
    print(f"  Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    print("  ✓ ESRGAN working\n")

def test_swinir():
    print("Testing SwinIR...")
    model = SwinIR(upscale=4, depths=[2, 2], num_heads=[2, 2])
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    print(f"  Input: {x.shape} -> Output: {y.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("  ✓ SwinIR working\n")

if __name__ == '__main__':
    print("=" * 60)
    print("Testing Model Architectures")
    print("=" * 60)
    print()
    
    test_srcnn()
    test_esrgan()
    test_swinir()
    
    print("=" * 60)
    print("All models working correctly! ✓")
    print("=" * 60)
