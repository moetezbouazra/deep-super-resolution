#!/usr/bin/env python3
"""
Télécharge des checkpoints pré-entraînés pour SRCNN.
"""

import urllib.request
import os
from pathlib import Path
import torch


def download_srcnn_checkpoint():
    """
    Crée un checkpoint SRCNN de base avec une initialisation améliorée.
    Note: Pour de vrais résultats, il faudrait un checkpoint pré-entraîné réel.
    """
    print("=" * 70)
    print("Création d'un checkpoint SRCNN")
    print("=" * 70)
    
    from models.srcnn import SRCNN
    
    # Créer le modèle avec bonne initialisation
    model = SRCNN(scale_factor=4)
    
    # Sauvegarder le checkpoint
    checkpoint_path = 'checkpoints/pretrained/SRCNN_x4.pth'
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'scale_factor': 4,
        'architecture': {
            'num_channels': 3,
            'f1': 9,
            'f2': 1,
            'f3': 5,
            'n1': 64,
            'n2': 32
        },
        'note': 'Initialisé mais non entraîné - pour de meilleurs résultats, entraînez le modèle'
    }, checkpoint_path)
    
    print(f"\n✅ Checkpoint créé: {checkpoint_path}")
    print("\n⚠️  IMPORTANT:")
    print("   Ce checkpoint contient une bonne initialisation mais n'est PAS entraîné.")
    print("   Les résultats seront médiocres sans entraînement.")
    print("\n📝 Pour obtenir de bons résultats:")
    print("   1. Entraînez SRCNN: python train_srcnn_quick.py")
    print("   2. Ou téléchargez un checkpoint pré-entraîné si disponible")
    print("\n📊 Comparaison actuelle:")
    print("   • Bicubic: Baseline (rapide, qualité moyenne)")
    print("   • SRCNN (non entraîné): Comme bicubic ou pire")
    print("   • SRCNN (entraîné): Meilleure qualité que bicubic")
    print("   • ESRGAN (pré-entraîné): Excellente qualité ✓")
    print("=" * 70)


def info_srcnn():
    """Affiche des informations sur SRCNN."""
    print("\n" + "=" * 70)
    print("ℹ️  INFORMATION SUR SRCNN")
    print("=" * 70)
    
    print("\n📌 Statut actuel:")
    print("   ✓ Architecture: Corrigée et fonctionnelle")
    print("   ✓ Initialisation: Implémentée (Kaiming He)")
    print("   ✓ Forward pass: Upsampling bicubique automatique")
    print("   ✗ Checkpoint: Pas de poids pré-entraînés")
    
    print("\n🔧 Corrections appliquées:")
    print("   1. Ajout de l'initialisation des poids (He init)")
    print("   2. Upsampling bicubique intégré dans forward()")
    print("   3. Import de torch.nn.functional ajouté")
    
    print("\n📊 Comparaison avec ESRGAN:")
    print("   SRCNN:")
    print("   • Paramètres: 20,099")
    print("   • Vitesse: Rapide (~1s)")
    print("   • Qualité: Bonne (si entraîné)")
    print("   • Statut checkpoint: ❌ Non disponible")
    
    print("\n   ESRGAN:")
    print("   • Paramètres: 16,697,987")
    print("   • Vitesse: Lent (~20s)")
    print("   • Qualité: Excellente")
    print("   • Statut checkpoint: ✅ Disponible et fonctionnel")
    
    print("\n💡 Solutions:")
    print("   Option 1 (Rapide): Utiliser ESRGAN qui a déjà un checkpoint")
    print("   Option 2 (Entraîner): python train_srcnn_quick.py --epochs 10")
    print("   Option 3 (Accepter): SRCNN fonctionne mais résultats aléatoires")
    
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Gestion des checkpoints SRCNN')
    parser.add_argument('--create', action='store_true', help='Créer un checkpoint initialisé')
    parser.add_argument('--info', action='store_true', help='Afficher les informations')
    
    args = parser.parse_args()
    
    if args.create:
        download_srcnn_checkpoint()
    elif args.info:
        info_srcnn()
    else:
        # Par défaut, afficher les infos et créer le checkpoint
        info_srcnn()
        print("\n")
        download_srcnn_checkpoint()
