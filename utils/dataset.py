"""
Dataset classes for super-resolution training and evaluation.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, Optional, Callable, List
import random

from .degradation import create_lr_image, bicubic_upsample


class SRDataset(Dataset):
    """
    Super-Resolution Dataset.
    
    This dataset loads high-resolution images and creates low-resolution pairs
    on-the-fly using specified degradation functions.
    
    Args:
        hr_dir (str): Directory containing high-resolution images
        scale_factor (int): Downsampling factor (2, 4, or 8)
        hr_size (int): Size of HR patches to crop during training
        degradation_config (dict): Configuration for degradation (blur, noise, compression)
        mode (str): 'train', 'val', or 'test'
        transform (callable, optional): Additional transforms to apply
    """
    
    def __init__(
        self,
        hr_dir: str,
        scale_factor: int = 4,
        hr_size: int = 128,
        degradation_config: Optional[dict] = None,
        mode: str = 'train',
        transform: Optional[Callable] = None
    ):
        super(SRDataset, self).__init__()
        
        self.hr_dir = hr_dir
        self.scale_factor = scale_factor
        self.hr_size = hr_size
        self.degradation_config = degradation_config or {}
        self.mode = mode
        self.transform = transform
        
        # Get list of image files
        self.image_files = self._get_image_files()
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {hr_dir}")
        
        print(f"Loaded {len(self.image_files)} images from {hr_dir}")
    
    def _get_image_files(self) -> List[str]:
        """
        Get list of image files from directory.
        
        TODO: Implement image file discovery
        - Support common image formats (jpg, png, bmp, etc.)
        - Filter out non-image files
        """
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        if not os.path.exists(self.hr_dir):
            return image_files
        
        for filename in os.listdir(self.hr_dir):
            ext = os.path.splitext(filename)[1].lower()
            if ext in valid_extensions:
                image_files.append(os.path.join(self.hr_dir, filename))
        
        return sorted(image_files)
    
    def _load_image(self, path: str) -> torch.Tensor:
        """
        Load image and convert to tensor.
        
        Args:
            path (str): Path to image file
            
        Returns:
            torch.Tensor: Image tensor (C, H, W) in range [0, 1]
        """
        # TODO: Implement image loading
        # 1. Load image using PIL
        # 2. Convert to RGB
        # 3. Convert to tensor
        # 4. Normalize to [0, 1]
        
        img = Image.open(path).convert('RGB')
        img = transforms.ToTensor()(img)
        
        return img
    
    def _random_crop(self, img: torch.Tensor, crop_size: int) -> torch.Tensor:
        """
        Random crop from image.
        
        Args:
            img (torch.Tensor): Input image (C, H, W)
            crop_size (int): Size of crop
            
        Returns:
            torch.Tensor: Cropped image (C, crop_size, crop_size)
        """
        # TODO: Implement random cropping
        C, H, W = img.shape
        
        if H < crop_size or W < crop_size:
            # Pad if image is smaller than crop size
            pad_h = max(0, crop_size - H)
            pad_w = max(0, crop_size - W)
            img = torch.nn.functional.pad(img, (0, pad_w, 0, pad_h), mode='reflect')
            C, H, W = img.shape
        
        # Random crop position
        top = random.randint(0, H - crop_size)
        left = random.randint(0, W - crop_size)
        
        cropped = img[:, top:top + crop_size, left:left + crop_size]
        
        return cropped
    
    def _augment(self, img: torch.Tensor) -> torch.Tensor:
        """
        Apply data augmentation.
        
        Args:
            img (torch.Tensor): Input image (C, H, W)
            
        Returns:
            torch.Tensor: Augmented image
        """
        # TODO: Implement data augmentation
        # - Random horizontal flip
        # - Random vertical flip
        # - Random rotation (90, 180, 270)
        
        if self.mode != 'train':
            return img
        
        # Random horizontal flip
        if random.random() < 0.5:
            img = torch.flip(img, dims=[2])
        
        # Random vertical flip
        if random.random() < 0.5:
            img = torch.flip(img, dims=[1])
        
        # Random rotation
        k = random.randint(0, 3)
        img = torch.rot90(img, k, dims=[1, 2])
        
        return img
    
    def __len__(self) -> int:
        """Return number of images in dataset."""
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get item from dataset.
        
        Args:
            idx (int): Index
            
        Returns:
            tuple: (lr_image, hr_image) pair
        """
        # TODO: Implement __getitem__
        # 1. Load HR image
        # 2. Crop (if training)
        # 3. Apply augmentation (if training)
        # 4. Create LR image with degradations
        # 5. Return (LR, HR) pair
        
        # Load HR image
        hr_img = self._load_image(self.image_files[idx])
        
        # Crop during training
        if self.mode == 'train':
            hr_img = self._random_crop(hr_img, self.hr_size)
        
        # Augmentation
        hr_img = self._augment(hr_img)
        
        # Create LR image with degradations
        lr_img = create_lr_image(
            hr_img,
            scale_factor=self.scale_factor,
            blur_config=self.degradation_config.get('blur'),
            noise_config=self.degradation_config.get('noise'),
            compression_config=self.degradation_config.get('compression')
        )
        
        # Apply additional transforms if specified
        if self.transform:
            lr_img = self.transform(lr_img)
            hr_img = self.transform(hr_img)
        
        return lr_img, hr_img


class PairedSRDataset(Dataset):
    """
    Paired Super-Resolution Dataset.
    
    This dataset loads pre-generated LR-HR image pairs from disk.
    Useful when degradation is expensive or when using a fixed degradation.
    
    Args:
        lr_dir (str): Directory containing low-resolution images
        hr_dir (str): Directory containing high-resolution images
        mode (str): 'train', 'val', or 'test'
        transform (callable, optional): Additional transforms to apply
    """
    
    def __init__(
        self,
        lr_dir: str,
        hr_dir: str,
        mode: str = 'train',
        transform: Optional[Callable] = None
    ):
        super(PairedSRDataset, self).__init__()
        
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.mode = mode
        self.transform = transform
        
        # TODO: Implement paired dataset initialization
        # - Verify LR and HR directories exist
        # - Match LR and HR image pairs
        # - Handle missing pairs
        
        self.image_pairs = self._get_image_pairs()
        
        print(f"Loaded {len(self.image_pairs)} image pairs")
    
    def _get_image_pairs(self) -> List[Tuple[str, str]]:
        """Get list of (LR, HR) image pairs."""
        # TODO: Implement image pair discovery
        pairs = []
        
        if not os.path.exists(self.lr_dir) or not os.path.exists(self.hr_dir):
            return pairs
        
        lr_files = set(os.listdir(self.lr_dir))
        hr_files = set(os.listdir(self.hr_dir))
        
        # Match files with same name
        common_files = lr_files & hr_files
        
        for filename in sorted(common_files):
            lr_path = os.path.join(self.lr_dir, filename)
            hr_path = os.path.join(self.hr_dir, filename)
            pairs.append((lr_path, hr_path))
        
        return pairs
    
    def __len__(self) -> int:
        return len(self.image_pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get (LR, HR) image pair."""
        lr_path, hr_path = self.image_pairs[idx]
        
        # Load images
        lr_img = Image.open(lr_path).convert('RGB')
        hr_img = Image.open(hr_path).convert('RGB')
        
        # Convert to tensor
        lr_img = transforms.ToTensor()(lr_img)
        hr_img = transforms.ToTensor()(hr_img)
        
        if self.transform:
            lr_img = self.transform(lr_img)
            hr_img = self.transform(hr_img)
        
        return lr_img, hr_img


def create_dataloader(
    config: dict,
    mode: str = 'train'
) -> DataLoader:
    """
    Create dataloader from configuration.
    
    Args:
        config (dict): Configuration dictionary
        mode (str): 'train', 'val', or 'test'
        
    Returns:
        DataLoader: PyTorch DataLoader
    """
    data_cfg = config.get('data', {})
    degradation_cfg = config.get('degradation', {})
    
    # Get directory based on mode
    if mode == 'train':
        hr_dir = data_cfg.get('train_dir')
    elif mode == 'val':
        hr_dir = data_cfg.get('val_dir')
    else:
        hr_dir = data_cfg.get('test_dir')
    
    # Create dataset
    dataset = SRDataset(
        hr_dir=hr_dir,
        scale_factor=config.get('model', {}).get('scale_factor', 4),
        hr_size=data_cfg.get('hr_size', 128),
        degradation_config=degradation_cfg,
        mode=mode
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=data_cfg.get('batch_size', 16),
        shuffle=(mode == 'train'),
        num_workers=data_cfg.get('num_workers', 4),
        pin_memory=data_cfg.get('pin_memory', True),
        drop_last=(mode == 'train')
    )
    
    return dataloader


if __name__ == "__main__":
    # Test dataset
    print("Testing dataset...")
    
    # This is a placeholder test
    # In practice, you would need actual images in the data directory
    config = {
        'data': {
            'train_dir': 'data/train',
            'batch_size': 4,
            'hr_size': 128,
            'num_workers': 2
        },
        'model': {
            'scale_factor': 4
        },
        'degradation': {
            'blur': {'enabled': True, 'kernel_size': 7, 'sigma': 1.5},
            'noise': {'enabled': True, 'sigma': 10.0}
        }
    }
    
    print("Dataset test configuration created")
