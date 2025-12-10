#!/usr/bin/env python3
"""
Script d'entraînement rapide pour SRCNN.
Entraîne SRCNN sur un petit dataset pour démonstration.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
from PIL import Image
import os
import urllib.request

from models.srcnn import SRCNN


class QuickSRDataset(Dataset):
    """Dataset simple pour entraînement rapide."""
    
    def __init__(self, image_paths, scale_factor=4, patch_size=64):
        self.image_paths = image_paths
        self.scale_factor = scale_factor
        self.patch_size = patch_size
        self.hr_patch_size = patch_size * scale_factor
        
    def __len__(self):
        return len(self.image_paths) * 10  # Multiple patches per image
    
    def __getitem__(self, idx):
        img_idx = idx % len(self.image_paths)
        img_path = self.image_paths[img_idx]
        
        # Load image
        img = Image.open(img_path).convert('RGB')
        img = np.array(img).astype(np.float32) / 255.0
        
        # Random crop
        h, w = img.shape[:2]
        if h > self.hr_patch_size and w > self.hr_patch_size:
            top = np.random.randint(0, h - self.hr_patch_size)
            left = np.random.randint(0, w - self.hr_patch_size)
            hr_patch = img[top:top+self.hr_patch_size, left:left+self.hr_patch_size]
        else:
            # Resize if too small
            img = Image.fromarray((img * 255).astype(np.uint8))
            img = img.resize((self.hr_patch_size, self.hr_patch_size), Image.BICUBIC)
            hr_patch = np.array(img).astype(np.float32) / 255.0
        
        # Create LR image by downsampling
        hr_img = Image.fromarray((hr_patch * 255).astype(np.uint8))
        lr_size = self.patch_size
        lr_img = hr_img.resize((lr_size, lr_size), Image.BICUBIC)
        lr_patch = np.array(lr_img).astype(np.float32) / 255.0
        
        # Convert to tensors (C, H, W)
        lr_tensor = torch.from_numpy(lr_patch).permute(2, 0, 1)
        hr_tensor = torch.from_numpy(hr_patch).permute(2, 0, 1)
        
        return lr_tensor, hr_tensor


def download_sample_images(num_images=10):
    """Télécharge des images d'exemple pour l'entraînement."""
    data_dir = Path('data/train_quick')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Téléchargement de {num_images} images d'entraînement...")
    
    image_paths = []
    for i in range(num_images):
        img_path = data_dir / f'train_{i:03d}.jpg'
        if not img_path.exists():
            try:
                url = f'https://picsum.photos/512/512?random={i}'
                urllib.request.urlretrieve(url, img_path)
                print(f"  ✓ {img_path.name}")
            except Exception as e:
                print(f"  ✗ Erreur: {e}")
                continue
        image_paths.append(str(img_path))
    
    return image_paths


def train_srcnn(
    num_epochs=5,
    batch_size=16,
    learning_rate=1e-3,
    scale_factor=4,
    save_path='checkpoints/pretrained/SRCNN_x4.pth'
):
    """Entraîne SRCNN rapidement."""
    
    print("=" * 70)
    print("Entraînement Rapide de SRCNN")
    print("=" * 70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Download training images
    image_paths = download_sample_images(num_images=10)
    print(f"\n✓ {len(image_paths)} images prêtes")
    
    # Create dataset and dataloader
    dataset = QuickSRDataset(image_paths, scale_factor=scale_factor, patch_size=64)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    print(f"✓ Dataset: {len(dataset)} patches")
    
    # Create model
    model = SRCNN(scale_factor=scale_factor)
    model = model.to(device)
    print(f"✓ Modèle créé: {sum(p.numel() for p in model.parameters()):,} paramètres")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print(f"\n{'Epoch':<8} {'Loss':<12} {'Avg Loss':<12}")
    print("-" * 70)
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        for lr_batch, hr_batch in dataloader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            sr_batch = model(lr_batch)
            
            # Compute loss
            loss = criterion(sr_batch, hr_batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"{epoch+1:>3}/{num_epochs:<3}  {loss.item():<12.6f} {avg_loss:<12.6f}")
    
    # Save model
    save_dir = Path(save_path).parent
    save_dir.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'scale_factor': scale_factor,
        'architecture': {
            'num_channels': 3,
            'f1': 9,
            'f2': 1,
            'f3': 5,
            'n1': 64,
            'n2': 32
        }
    }, save_path)
    
    print("\n" + "=" * 70)
    print(f"✅ Entraînement terminé!")
    print(f"✅ Modèle sauvegardé: {save_path}")
    print("=" * 70)
    
    # Test the model
    print("\nTest du modèle...")
    model.eval()
    test_input = torch.randn(1, 3, 64, 64).to(device)
    with torch.no_grad():
        test_output = model(test_input)
    print(f"✓ Test: {test_input.shape} -> {test_output.shape}")
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Entraînement rapide de SRCNN')
    parser.add_argument('--epochs', type=int, default=5, help='Nombre d\'epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Taille du batch')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--scale', type=int, default=4, help='Facteur d\'échelle')
    
    args = parser.parse_args()
    
    train_srcnn(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        scale_factor=args.scale
    )
