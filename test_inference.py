#!/usr/bin/env python3
"""Quick test script for CPU inference."""

import torch
import numpy as np
from PIL import Image
from models import SwinIR

print("🔍 Testing Super-Resolution Setup (CPU)")
print("=" * 50)

# 1. Check PyTorch
print(f"\n✓ PyTorch version: {torch.__version__}")
print(f"✓ CPU available: {torch.device('cpu')}")

# 2. Load model
print("\n📦 Loading SwinIR lightweight model...")
model = SwinIR(
    upscale=4,
    in_channels=3,
    img_size=64,
    window_size=8,
    depths=[6, 6, 6, 6],
    embed_dim=60,
    num_heads=[6, 6, 6, 6],
    mlp_ratio=2,
    upsampler='pixelshuffle'
)

# 3. Load pre-trained weights
checkpoint_path = "checkpoints/pretrained/SwinIR_lightweight_x4.pth"
print(f"📂 Loading weights from: {checkpoint_path}")

checkpoint = torch.load(checkpoint_path, map_location='cpu')
if 'params' in checkpoint:
    model.load_state_dict(checkpoint['params'], strict=False)
elif 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
else:
    model.load_state_dict(checkpoint, strict=False)

model.eval()
print("✓ Model loaded successfully!")

# 4. Test inference
print("\n🧪 Running test inference...")
test_input = torch.randn(1, 3, 64, 64)  # Batch x Channels x Height x Width

with torch.no_grad():
    output = model(test_input)

print(f"✓ Input shape:  {test_input.shape}")
print(f"✓ Output shape: {output.shape}")
print(f"✓ Scale factor: {output.shape[-1] // test_input.shape[-1]}x")

print("\n" + "=" * 50)
print("✅ Setup successful! Ready for inference.")
print("\n💡 Next steps:")
print("   1. Place a test image in the project folder")
print("   2. Run: python quick_upscale.py your_image.jpg")
print("=" * 50)
