"""
Example script to prepare dataset for super-resolution training.

This script helps organize and prepare your dataset:
1. Validates images
2. Creates train/val/test splits
3. Optionally resizes images
4. Generates dataset statistics
"""

import os
import argparse
from pathlib import Path
import shutil
from PIL import Image
from tqdm import tqdm
import random


def is_valid_image(image_path):
    """Check if image can be opened and is valid."""
    try:
        img = Image.open(image_path)
        img.verify()
        return True
    except:
        return False


def get_image_files(directory, extensions=['.jpg', '.jpeg', '.png', '.bmp']):
    """Get all image files from directory."""
    image_files = []
    for ext in extensions:
        image_files.extend(Path(directory).glob(f'*{ext}'))
        image_files.extend(Path(directory).glob(f'*{ext.upper()}'))
    return sorted(image_files)


def split_dataset(image_files, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Split dataset into train, val, and test sets."""
    random.seed(seed)
    random.shuffle(image_files)
    
    total = len(image_files)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    
    train_files = image_files[:train_count]
    val_files = image_files[train_count:train_count + val_count]
    test_files = image_files[train_count + val_count:]
    
    return train_files, val_files, test_files


def copy_images(image_files, output_dir):
    """Copy images to output directory."""
    os.makedirs(output_dir, exist_ok=True)
    
    for img_file in tqdm(image_files, desc=f'Copying to {output_dir}'):
        if is_valid_image(img_file):
            shutil.copy(img_file, output_dir)
        else:
            print(f"Skipping invalid image: {img_file}")


def main():
    parser = argparse.ArgumentParser(description='Prepare super-resolution dataset')
    parser.add_argument('--input-dir', type=str, required=True, help='Input directory with images')
    parser.add_argument('--output-dir', type=str, default='data', help='Output directory')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Train set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='Validation set ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Dataset Preparation for Super-Resolution")
    print("=" * 60)
    
    # Get all image files
    print(f"\nScanning images from: {args.input_dir}")
    image_files = get_image_files(args.input_dir)
    print(f"Found {len(image_files)} images")
    
    # Split dataset
    print(f"\nSplitting dataset (train: {args.train_ratio}, val: {args.val_ratio})")
    train_files, val_files, test_files = split_dataset(
        image_files,
        args.train_ratio,
        args.val_ratio,
        args.seed
    )
    
    print(f"  Train: {len(train_files)} images")
    print(f"  Val: {len(val_files)} images")
    print(f"  Test: {len(test_files)} images")
    
    # Copy files
    print(f"\nCopying images to {args.output_dir}")
    copy_images(train_files, os.path.join(args.output_dir, 'train'))
    copy_images(val_files, os.path.join(args.output_dir, 'val'))
    copy_images(test_files, os.path.join(args.output_dir, 'test'))
    
    print("\n" + "=" * 60)
    print("Dataset preparation completed!")
    print("=" * 60)
    print(f"\nYou can now train models using:")
    print(f"  python training/train.py --config configs/srcnn.yaml")


if __name__ == '__main__':
    main()
