#!/usr/bin/env python3
"""
Quick demo script for testing super-resolution with pre-trained models.

This script provides a simple way to test the project with pre-trained weights.
"""

import os
import sys
import argparse
import torch
from pathlib import Path

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import RRDBNet, SwinIR
from inference import SRInference


def download_sample_image(output_path='demo_image.jpg'):
    """Download a sample image for testing."""
    import urllib.request
    
    sample_url = 'https://picsum.photos/400/300'
    
    print(f"Downloading sample image...")
    try:
        urllib.request.urlretrieve(sample_url, output_path)
        print(f"✓ Sample image saved to: {output_path}")
        return output_path
    except Exception as e:
        print(f"✗ Failed to download sample image: {e}")
        return None


def get_available_pretrained_models():
    """List available pre-trained models in checkpoints/pretrained/."""
    pretrained_dir = 'checkpoints/pretrained'
    
    if not os.path.exists(pretrained_dir):
        return []
    
    models = []
    for f in os.listdir(pretrained_dir):
        if f.endswith('.pth'):
            models.append(os.path.join(pretrained_dir, f))
    
    return models


def create_model_from_checkpoint(checkpoint_path):
    """Create appropriate model based on checkpoint name."""
    filename = os.path.basename(checkpoint_path).lower()
    
    if 'esrgan' in filename or 'real' in filename:
        print("Creating ESRGAN model...")
        if 'x2' in filename:
            scale = 2
        else:
            scale = 4
        
        model = RRDBNet(
            num_channels=3,
            num_features=64,
            num_blocks=23,
            num_grow_channels=32,
            scale_factor=scale
        )
        return model, scale
    
    elif 'swinir' in filename:
        print("Creating SwinIR model...")
        if 'x2' in filename:
            scale = 2
        else:
            scale = 4
        
        if 'lightweight' in filename:
            model = SwinIR(
                upscale=scale,
                img_size=64,
                window_size=8,
                img_range=1.,
                depths=[6, 6, 6, 6],
                embed_dim=60,
                num_heads=[6, 6, 6, 6],
                mlp_ratio=2
            )
        else:
            model = SwinIR(
                upscale=scale,
                img_size=64,
                window_size=8,
                img_range=1.,
                depths=[6, 6, 6, 6, 6, 6],
                embed_dim=180,
                num_heads=[6, 6, 6, 6, 6, 6],
                mlp_ratio=2
            )
        return model, scale
    
    else:
        raise ValueError(f"Unknown model type in: {filename}")


def run_inference_demo(image_path, checkpoint_path=None, output_path=None):
    """Run super-resolution on an image."""
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        return False
    
    # Find or use checkpoint
    if checkpoint_path is None:
        available = get_available_pretrained_models()
        if not available:
            print("No pre-trained models found in checkpoints/pretrained/")
            print("\nPlease download pre-trained models first:")
            print("  python download_pretrained.py --list")
            print("  python download_pretrained.py --model esrgan_x4")
            return False
        
        print("Available pre-trained models:")
        for i, model in enumerate(available, 1):
            print(f"  {i}. {os.path.basename(model)}")
        
        checkpoint_path = available[0]
        print(f"\nUsing: {os.path.basename(checkpoint_path)}")
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return False
    
    # Set output path
    if output_path is None:
        base = os.path.splitext(image_path)[0]
        ext = os.path.splitext(image_path)[1]
        output_path = f"{base}_SR{ext}"
    
    print(f"\n{'='*60}")
    print("Running Super-Resolution Demo")
    print(f"{'='*60}")
    print(f"Input: {image_path}")
    print(f"Output: {output_path}")
    print(f"Model: {os.path.basename(checkpoint_path)}")
    
    try:
        # Create model
        model, scale_factor = create_model_from_checkpoint(checkpoint_path)
        
        # Load checkpoint
        print("\nLoading checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if 'params' in checkpoint:
            model.load_state_dict(checkpoint['params'], strict=False)
        elif 'params_ema' in checkpoint:
            model.load_state_dict(checkpoint['params_ema'], strict=False)
        elif 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
        
        print("✓ Checkpoint loaded")
        
        # Setup device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {device}")
        
        # Create inference engine
        sr_engine = SRInference(
            model=model,
            device=device,
            scale_factor=scale_factor,
            tile_size=None  # Auto-determine
        )
        
        # Run inference
        print("\nProcessing image...")
        import time
        start = time.time()
        
        result = sr_engine.process_image(image_path, output_path, measure_time=True)
        
        print(f"✓ Processing completed in {result['time']:.2f}s")
        print(f"✓ Output saved to: {output_path}")
        
        print(f"\n{'='*60}")
        print("✅ Demo completed successfully!")
        print(f"{'='*60}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Quick demo for super-resolution',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use sample image with auto-detected model
  python quick_demo.py
  
  # Use your own image
  python quick_demo.py --image my_photo.jpg
  
  # Specify model and output
  python quick_demo.py --image photo.jpg --model checkpoints/pretrained/ESRGAN_x4.pth --output result.jpg
        """
    )
    
    parser.add_argument('--image', type=str, help='Input image path')
    parser.add_argument('--model', type=str, help='Pre-trained model checkpoint path')
    parser.add_argument('--output', type=str, help='Output image path')
    parser.add_argument('--download-sample', action='store_true', 
                       help='Download a sample image for testing')
    
    args = parser.parse_args()
    
    # Download sample if requested or no image provided
    if args.download_sample or args.image is None:
        image_path = download_sample_image()
        if image_path is None:
            print("Please provide an image with --image option")
            return 1
    else:
        image_path = args.image
    
    # Run demo
    success = run_inference_demo(image_path, args.model, args.output)
    
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
