#!/usr/bin/env python3
"""
Simple image upscaler using pre-trained ESRGAN.
Usage: python quick_upscale.py input.jpg [output.jpg]
"""

import sys
import torch
import cv2
import numpy as np
from pathlib import Path

def load_image(path):
    """Load image and convert to tensor."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
    return img.unsqueeze(0)

def save_image(tensor, path):
    """Save tensor as image."""
    img = tensor.data.squeeze().float().cpu().clamp_(0, 1).numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img * 255.0).round().astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)

def upscale_image(input_path, output_path=None, model_path='checkpoints/pretrained/ESRGAN_x4.pth'):
    """Upscale image using ESRGAN."""
    
    if output_path is None:
        stem = Path(input_path).stem
        ext = Path(input_path).suffix
        output_path = f"{stem}_upscaled{ext}"
    
    print(f"🔍 Loading model from: {model_path}")
    
    # Load pre-trained model
    from models import RRDBNet
    model = RRDBNet(num_channels=3, num_features=64, num_blocks=23, num_grow_channels=32, scale_factor=4)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # RealESRGAN checkpoint structure
    if 'params_ema' in checkpoint:
        model.load_state_dict(checkpoint['params_ema'], strict=False)
    elif 'params' in checkpoint:
        model.load_state_dict(checkpoint['params'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    
    model.eval()
    
    print(f"📂 Loading image: {input_path}")
    img_tensor = load_image(input_path)
    
    print(f"🎨 Input size: {img_tensor.shape[2]} x {img_tensor.shape[3]}")
    print("🚀 Upscaling (this may take a moment on CPU)...")
    
    with torch.no_grad():
        output = model(img_tensor)
    
    print(f"✓ Output size: {output.shape[2]} x {output.shape[3]}")
    print(f"💾 Saving to: {output_path}")
    
    save_image(output, output_path)
    print("✅ Done!")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python quick_upscale.py input.jpg [output.jpg]")
        print("\nExample: python quick_upscale.py my_photo.png my_photo_4x.png")
        sys.exit(1)
    
    input_img = sys.argv[1]
    output_img = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not Path(input_img).exists():
        print(f"Error: Input file '{input_img}' not found!")
        sys.exit(1)
    
    upscale_image(input_img, output_img)
