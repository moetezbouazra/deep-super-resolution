#!/usr/bin/env python3
"""
Script de test pour comparer la qualité des modèles SRCNN et ESRGAN.
"""

import os
import sys
import torch
import time
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import SRCNN, RRDBNet, SwinIR
from inference import SRInference


def test_model_quality():
    """Test la qualité des modèles avec une image de démonstration."""
    
    # Télécharger l'image de test
    print("=" * 60)
    print("Test de Qualité des Modèles SR")
    print("=" * 60)
    
    # Créer l'image de test
    test_img_path = "demo_image.jpg"
    if not os.path.exists(test_img_path):
        import urllib.request
        print("\nTéléchargement de l'image de test...")
        urllib.request.urlretrieve('https://picsum.photos/400/300', test_img_path)
        print(f"✓ Image sauvegardée: {test_img_path}")
    
    # Créer le dossier de résultats
    os.makedirs("results/quality_test", exist_ok=True)
    
    # Liste des modèles à tester
    models_to_test = [
        {
            'name': 'SRCNN',
            'checkpoint': 'checkpoints/pretrained/SRCNN_x4.pth',
            'class': SRCNN,
            'params': {'scale_factor': 4}
        },
        {
            'name': 'ESRGAN',
            'checkpoint': 'checkpoints/pretrained/ESRGAN_x4.pth',
            'class': RRDBNet,
            'params': {
                'num_channels': 3,
                'num_features': 64,
                'num_blocks': 23,
                'num_grow_channels': 32,
                'scale_factor': 4
            }
        },
        {
            'name': 'SwinIR',
            'checkpoint': 'checkpoints/pretrained/SwinIR_lightweight_x4.pth',
            'class': SwinIR,
            'params': {
                'img_size': 64,
                'patch_size': 1,
                'in_channels': 3,
                'embed_dim': 60,
                'depths': [6, 6, 6, 6],
                'num_heads': [6, 6, 6, 6],
                'window_size': 8,
                'mlp_ratio': 2.0,
                'upscale': 4,
                'upsampler': 'pixelshuffle'
            }
        }
    ]
    
    print("\n" + "=" * 60)
    print("Test de chaque modèle")
    print("=" * 60)
    
    results = []
    
    for model_info in models_to_test:
        print(f"\n📊 Test: {model_info['name']}")
        print("-" * 60)
        
        # Vérifier si le checkpoint existe
        if not os.path.exists(model_info['checkpoint']):
            print(f"❌ Checkpoint non trouvé: {model_info['checkpoint']}")
            print(f"   Le modèle {model_info['name']} utilisera des poids aléatoires (résultats médiocres)")
        
        # Créer le modèle
        model = model_info['class'](**model_info['params'])
        
        # Charger les poids si disponibles
        if os.path.exists(model_info['checkpoint']):
            try:
                checkpoint = torch.load(model_info['checkpoint'], map_location='cpu')
                
                # Gérer différents formats de checkpoint
                if 'params_ema' in checkpoint:
                    state_dict = checkpoint['params_ema']
                elif 'params' in checkpoint:
                    state_dict = checkpoint['params']
                elif 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                else:
                    state_dict = checkpoint
                
                model.load_state_dict(state_dict, strict=False)
                print(f"✓ Checkpoint chargé")
            except Exception as e:
                print(f"⚠ Erreur de chargement: {e}")
        
        model.eval()
        
        # Préparer l'image
        img = Image.open(test_img_path).convert('RGB')
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)
        
        # Inférence
        start_time = time.time()
        with torch.no_grad():
            sr_tensor = model(img_tensor)
        inference_time = time.time() - start_time
        
        # Sauvegarder le résultat
        sr_img = sr_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
        sr_img = (sr_img * 255).astype(np.uint8)
        output_path = f"results/quality_test/{model_info['name']}_x4_output.jpg"
        Image.fromarray(sr_img).save(output_path)
        
        # Calculer des statistiques
        num_params = sum(p.numel() for p in model.parameters())
        
        print(f"✓ Traitement terminé")
        print(f"  - Temps d'inférence: {inference_time:.3f}s")
        print(f"  - Paramètres: {num_params:,}")
        print(f"  - Taille sortie: {sr_img.shape[1]}x{sr_img.shape[0]}")
        print(f"  - Sauvegardé: {output_path}")
        
        results.append({
            'model': model_info['name'],
            'time': inference_time,
            'params': num_params,
            'output_size': sr_img.shape,
            'output_path': output_path
        })
    
    # Résumé
    print("\n" + "=" * 60)
    print("📊 RÉSUMÉ DES RÉSULTATS")
    print("=" * 60)
    
    print(f"\n{'Modèle':<15} {'Temps':<12} {'Paramètres':<15} {'Taille Sortie':<15}")
    print("-" * 60)
    for r in results:
        print(f"{r['model']:<15} {r['time']:>8.3f}s    {r['params']:>12,}  {r['output_size'][1]}x{r['output_size'][0]}")
    
    print("\n" + "=" * 60)
    print("✅ Test terminé!")
    print("=" * 60)
    print(f"\nRésultats sauvegardés dans: results/quality_test/")
    print("\nComparaison visuelle:")
    for r in results:
        print(f"  - {r['model']}: {r['output_path']}")


if __name__ == "__main__":
    test_model_quality()
