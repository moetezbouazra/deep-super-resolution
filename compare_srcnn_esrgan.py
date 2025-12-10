#!/usr/bin/env python3
"""
Comparaison directe entre SRCNN et ESRGAN.
"""

import os
import sys
import torch
import time
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import SRCNN, RRDBNet


def bicubic_upscale(img_tensor, scale):
    """Upscale bicubique pour référence."""
    import torch.nn.functional as F
    return F.interpolate(img_tensor, scale_factor=scale, mode='bicubic', align_corners=False)


def compare_models():
    """Compare SRCNN et ESRGAN."""
    
    print("=" * 70)
    print("COMPARAISON SRCNN vs ESRGAN")
    print("=" * 70)
    
    # Préparer l'image de test
    test_img_path = "demo_image.jpg"
    if not os.path.exists(test_img_path):
        import urllib.request
        print("\nTéléchargement de l'image de test...")
        urllib.request.urlretrieve('https://picsum.photos/400/300', test_img_path)
        print(f"✓ Image sauvegardée: {test_img_path}")
    
    os.makedirs("results/comparison", exist_ok=True)
    
    # Charger l'image
    img = Image.open(test_img_path).convert('RGB')
    img_array = np.array(img)
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0)
    
    print(f"\n📷 Image d'entrée: {img.size[0]}x{img.size[1]}")
    
    # 1. Bicubic de référence
    print("\n" + "-" * 70)
    print("🔧 Référence: Bicubic Interpolation")
    print("-" * 70)
    start = time.time()
    bicubic_tensor = bicubic_upscale(img_tensor, 4)
    bicubic_time = time.time() - start
    
    bicubic_img = bicubic_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    bicubic_img = (bicubic_img * 255).astype(np.uint8)
    bicubic_path = "results/comparison/bicubic_x4.jpg"
    Image.fromarray(bicubic_img).save(bicubic_path)
    print(f"✓ Temps: {bicubic_time:.3f}s")
    print(f"✓ Taille: {bicubic_img.shape[1]}x{bicubic_img.shape[0]}")
    print(f"✓ Sauvegardé: {bicubic_path}")
    
    # 2. SRCNN
    print("\n" + "-" * 70)
    print("🧠 SRCNN (CNN Simple)")
    print("-" * 70)
    
    srcnn = SRCNN(scale_factor=4)
    srcnn_checkpoint = "checkpoints/pretrained/SRCNN_x4.pth"
    
    if os.path.exists(srcnn_checkpoint):
        checkpoint = torch.load(srcnn_checkpoint, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            srcnn.load_state_dict(checkpoint['model_state_dict'])
        else:
            srcnn.load_state_dict(checkpoint)
        print("✓ Checkpoint chargé")
    else:
        print("⚠ Pas de checkpoint - poids aléatoires (résultats médiocres)")
    
    srcnn.eval()
    
    start = time.time()
    with torch.no_grad():
        srcnn_tensor = srcnn(img_tensor)
    srcnn_time = time.time() - start
    
    srcnn_img = srcnn_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    srcnn_img = (srcnn_img * 255).astype(np.uint8)
    srcnn_path = "results/comparison/SRCNN_x4.jpg"
    Image.fromarray(srcnn_img).save(srcnn_path)
    
    srcnn_params = sum(p.numel() for p in srcnn.parameters())
    print(f"✓ Temps: {srcnn_time:.3f}s")
    print(f"✓ Paramètres: {srcnn_params:,}")
    print(f"✓ Taille: {srcnn_img.shape[1]}x{srcnn_img.shape[0]}")
    print(f"✓ Sauvegardé: {srcnn_path}")
    
    # 3. ESRGAN
    print("\n" + "-" * 70)
    print("🚀 ESRGAN (GAN Avancé)")
    print("-" * 70)
    
    esrgan = RRDBNet(
        num_channels=3,
        num_features=64,
        num_blocks=23,
        num_grow_channels=32,
        scale_factor=4
    )
    
    esrgan_checkpoint = "checkpoints/pretrained/ESRGAN_x4.pth"
    
    if os.path.exists(esrgan_checkpoint):
        checkpoint = torch.load(esrgan_checkpoint, map_location='cpu')
        if 'params_ema' in checkpoint:
            state_dict = checkpoint['params_ema']
        elif 'params' in checkpoint:
            state_dict = checkpoint['params']
        else:
            state_dict = checkpoint
        esrgan.load_state_dict(state_dict)
        print("✓ Checkpoint chargé")
    else:
        print("⚠ Pas de checkpoint - poids aléatoires")
    
    esrgan.eval()
    
    start = time.time()
    with torch.no_grad():
        esrgan_tensor = esrgan(img_tensor)
    esrgan_time = time.time() - start
    
    esrgan_img = esrgan_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    esrgan_img = (esrgan_img * 255).astype(np.uint8)
    esrgan_path = "results/comparison/ESRGAN_x4.jpg"
    Image.fromarray(esrgan_img).save(esrgan_path)
    
    esrgan_params = sum(p.numel() for p in esrgan.parameters())
    print(f"✓ Temps: {esrgan_time:.3f}s")
    print(f"✓ Paramètres: {esrgan_params:,}")
    print(f"✓ Taille: {esrgan_img.shape[1]}x{esrgan_img.shape[0]}")
    print(f"✓ Sauvegardé: {esrgan_path}")
    
    # Résumé comparatif
    print("\n" + "=" * 70)
    print("📊 RÉSUMÉ COMPARATIF")
    print("=" * 70)
    
    print(f"\n{'Méthode':<20} {'Temps (s)':<12} {'Paramètres':<15} {'Vitesse Relative':<15}")
    print("-" * 70)
    print(f"{'Bicubic':<20} {bicubic_time:>8.3f}      {'N/A':<15} {'Baseline':<15}")
    print(f"{'SRCNN':<20} {srcnn_time:>8.3f}      {srcnn_params:>12,}   {bicubic_time/srcnn_time:>8.1f}x plus lent")
    print(f"{'ESRGAN':<20} {esrgan_time:>8.3f}      {esrgan_params:>12,}   {bicubic_time/esrgan_time:>8.1f}x plus lent")
    
    print("\n" + "=" * 70)
    print("📈 ANALYSE")
    print("=" * 70)
    print(f"\nVitesse:")
    print(f"  • SRCNN est {srcnn_time/bicubic_time:.1f}x plus lent que bicubic")
    print(f"  • ESRGAN est {esrgan_time/srcnn_time:.1f}x plus lent que SRCNN")
    print(f"  • ESRGAN est {esrgan_time/bicubic_time:.1f}x plus lent que bicubic")
    
    print(f"\nComplexité:")
    print(f"  • SRCNN: {srcnn_params:,} paramètres (léger)")
    print(f"  • ESRGAN: {esrgan_params:,} paramètres ({esrgan_params/srcnn_params:.1f}x plus de paramètres)")
    
    print(f"\nQualité attendue (avec checkpoints pré-entraînés):")
    print(f"  • Bicubic: Qualité de base (floue)")
    print(f"  • SRCNN: Amélioration modeste, rapide")
    print(f"  • ESRGAN: Meilleure qualité, plus de détails")
    
    print("\n" + "=" * 70)
    print("✅ Comparaison terminée!")
    print("=" * 70)
    print(f"\nRésultats visuels dans: results/comparison/")
    print(f"  • {bicubic_path}")
    print(f"  • {srcnn_path}")
    print(f"  • {esrgan_path}")
    
    if not os.path.exists(srcnn_checkpoint):
        print("\n⚠️  IMPORTANT: SRCNN utilise des poids aléatoires!")
        print("   Pour de vrais résultats, entraînez SRCNN ou téléchargez un checkpoint.")
        print("   Même sans entraînement, l'architecture est maintenant corrigée.")


if __name__ == "__main__":
    compare_models()
