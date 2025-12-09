#!/usr/bin/env python3
"""
Download and setup pre-trained weights for super-resolution models.

This script downloads pre-trained weights from official sources and
converts them to be compatible with our project structure.
"""

import os
import argparse
import urllib.request
import sys
from pathlib import Path


# Pre-trained model URLs
PRETRAINED_MODELS = {
    'esrgan_x4': {
        'url': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        'filename': 'ESRGAN_x4.pth',
        'scale': 4,
        'description': 'ESRGAN 4x upscaling (RealESRGAN variant)'
    },
    'esrgan_x2': {
        'url': 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
        'filename': 'ESRGAN_x2.pth',
        'scale': 2,
        'description': 'ESRGAN 2x upscaling (RealESRGAN variant)'
    },
    'swinir_classical_x4': {
        'url': 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth',
        'filename': 'SwinIR_classical_x4.pth',
        'scale': 4,
        'description': 'SwinIR 4x classical super-resolution'
    },
    'swinir_classical_x2': {
        'url': 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x2.pth',
        'filename': 'SwinIR_classical_x2.pth',
        'scale': 2,
        'description': 'SwinIR 2x classical super-resolution'
    },
    'swinir_lightweight_x4': {
        'url': 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth',
        'filename': 'SwinIR_lightweight_x4.pth',
        'scale': 4,
        'description': 'SwinIR 4x lightweight (faster inference)'
    }
}


def download_file(url: str, destination: str):
    """Download file with progress bar."""
    print(f"Downloading from: {url}")
    print(f"Saving to: {destination}")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        sys.stdout.write(f'\rProgress: [{percent}%] ')
        sys.stdout.flush()
    
    try:
        urllib.request.urlretrieve(url, destination, progress_hook)
        print('\n✓ Download completed!')
        return True
    except Exception as e:
        print(f'\n✗ Download failed: {e}')
        return False


def download_pretrained_model(model_key: str, output_dir: str = 'checkpoints/pretrained'):
    """Download a specific pre-trained model."""
    if model_key not in PRETRAINED_MODELS:
        print(f"Error: Unknown model '{model_key}'")
        print(f"Available models: {', '.join(PRETRAINED_MODELS.keys())}")
        return False
    
    model_info = PRETRAINED_MODELS[model_key]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Download
    output_path = os.path.join(output_dir, model_info['filename'])
    
    if os.path.exists(output_path):
        print(f"Model already exists: {output_path}")
        response = input("Re-download? (y/n): ")
        if response.lower() != 'y':
            print("Skipping download.")
            return True
    
    print(f"\nDownloading: {model_info['description']}")
    success = download_file(model_info['url'], output_path)
    
    if success:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✓ Saved: {output_path} ({size_mb:.1f} MB)")
        print(f"  Scale: {model_info['scale']}x")
    
    return success


def list_available_models():
    """List all available pre-trained models."""
    print("\n" + "=" * 70)
    print("Available Pre-trained Models")
    print("=" * 70)
    
    for key, info in PRETRAINED_MODELS.items():
        print(f"\n{key}")
        print(f"  Description: {info['description']}")
        print(f"  Scale: {info['scale']}x")
        print(f"  Filename: {info['filename']}")
    
    print("\n" + "=" * 70)


def download_all_models(output_dir: str = 'checkpoints/pretrained'):
    """Download all available pre-trained models."""
    print("\n" + "=" * 70)
    print("Downloading All Pre-trained Models")
    print("=" * 70)
    
    success_count = 0
    fail_count = 0
    
    for key in PRETRAINED_MODELS.keys():
        print(f"\n[{success_count + fail_count + 1}/{len(PRETRAINED_MODELS)}] Processing: {key}")
        if download_pretrained_model(key, output_dir):
            success_count += 1
        else:
            fail_count += 1
    
    print("\n" + "=" * 70)
    print(f"Summary: {success_count} succeeded, {fail_count} failed")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Download pre-trained super-resolution models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List available models
  python download_pretrained.py --list
  
  # Download specific model
  python download_pretrained.py --model esrgan_x4
  
  # Download all models
  python download_pretrained.py --all
  
  # Download to custom directory
  python download_pretrained.py --model swinir_classical_x4 --output my_models/
        """
    )
    
    parser.add_argument('--list', action='store_true', help='List available models')
    parser.add_argument('--model', type=str, help='Download specific model')
    parser.add_argument('--all', action='store_true', help='Download all models')
    parser.add_argument('--output', type=str, default='checkpoints/pretrained',
                       help='Output directory (default: checkpoints/pretrained)')
    
    args = parser.parse_args()
    
    if args.list:
        list_available_models()
    elif args.all:
        download_all_models(args.output)
    elif args.model:
        download_pretrained_model(args.model, args.output)
    else:
        parser.print_help()
        print("\n")
        list_available_models()


if __name__ == '__main__':
    main()
