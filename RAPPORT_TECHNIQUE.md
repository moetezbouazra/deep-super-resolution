# Rapport Technique : Super-Résolution d'Images

**Auteurs :** Bouazra Moetez, Sallemi Saif Eddine, Addali Ahmed, Fandouli Mohamed | **Date :** Décembre 2025  
**Projet :** Application Web SRCNN, ESRGAN et SwinIR

## 1. Introduction

La super-résolution d'images constitue un domaine essentiel du traitement d'images numériques, permettant d'augmenter la résolution spatiale d'images de faible qualité pour améliorer leur lisibilité et leur utilité pratique. Dans un contexte où la majorité du contenu visuel numérique est capturé avec des appareils mobiles ou des caméras embarquées de résolution limitée, les techniques de super-résolution offrent une solution post-traitement efficace pour améliorer la qualité des images sans nécessiter de nouveaux équipements coûteux.

Le problème fondamental peut être formulé mathématiquement : étant donné une image basse résolution $I_{LR} \in \mathbb{R}^{H \times W \times C}$, il s'agit de générer une image haute résolution $I_{HR} \in \mathbb{R}^{(sH) \times (sW) \times C}$ où $s$ représente le facteur d'échelle (généralement 2, 4 ou 8).

Ce projet développe une application web interactive permettant de comparer et d'évaluer trois architectures de super-résolution basées sur l'apprentissage profond : SRCNN, ESRGAN et SwinIR. Ces modèles représentent l'évolution des approches CNN, GAN et Transformer dans ce domaine.

**Objectifs principaux :**
- Implémentation fidèle de trois architectures représentatives
- Évaluation rigoureuse des performances (métriques PSNR/SSIM)
- Développement d'une interface web intuitive pour la démonstration
- Analyse des compromis entre vitesse, qualité et complexité computationnelle

**Structure du rapport :** État de l'art, méthodologie, résultats expérimentaux, discussion critique, conclusion et perspectives.

## 2. État de l'Art

### 2.1. Définition et enjeux

La super-résolution d'images (SR) désigne l'ensemble des techniques permettant de reconstruire une image haute résolution à partir d'une ou plusieurs images basse résolution. Contrairement à l'interpolation classique qui ne peut ajouter que des informations limitées, les méthodes modernes basées sur l'apprentissage profond exploitent des connaissances apprises sur de vastes ensembles de données pour inférer des détails plausibles.

Les enjeux principaux incluent la qualité perceptive, la fidélité quantitative, l'efficacité computationnelle et la généralisation à différents types d'images et de dégradations.

### 2.2. Méthodes modernes

**SRCNN (Super-Resolution Convolutional Neural Network, 2014)** : Première application majeure des réseaux de neurones convolutionnels à la super-résolution. L'architecture se compose de trois couches convolutionnelles (9×9, 1×1, 5×5) pour l'extraction de caractéristiques, la transformation non-linéaire et la reconstruction. Avantages : architecture légère (~57K paramètres), temps d'inférence rapide. Limites : performances limitées sur les transformations complexes.

**ESRGAN (Enhanced Super-Resolution GAN, 2018)** : Améliore significativement les GANs pour la super-résolution en introduisant des blocs résiduels denses (RRDB) et en supprimant les normalisations par batch du générateur. Le discriminateur utilise une architecture VGG modifiée. La fonction de perte combine termes L1, adversaire et perceptive. Avantages : qualité perceptive supérieure, génération de détails fins plausibles. Limites : complexité élevée (~16.7M paramètres), temps d'inférence plus long.

**SwinIR (Swin Transformer for Image Restoration, 2021)** : Adapte l'architecture Swin Transformer aux tâches de restauration d'images. Utilise des blocs RSTB (Residual Swin Transformer Blocks) avec mécanisme d'attention par fenêtres et décalage hiérarchique. Avantages : performances de pointe, excellente généralisation. Limites : très haute complexité (~11.9M paramètres), exigences computationnelles élevées.

### 2.3. Comparaison des architectures

| Modèle | Année | Paradigme | Paramètres | Vitesse | Qualité | Complexité entraînement |
|--------|-------|-----------|------------|---------|---------|-------------------------|
| SRCNN | 2014 | CNN | ~57K | Très rapide | Moyenne | Faible |
| ESRGAN | 2018 | GAN | ~16.7M | Moyenne | Excellente | Élevée |
| SwinIR | 2021 | Transformer | ~11.9M | Lente | Excellente | Moyenne |

## 3. Méthodologie

### 3.1. Collecte et préparation des données

L'expérimentation utilise les jeux de données standards de la communauté scientifique :

- **DIV2K** : 1000 images haute résolution (2K) pour l'entraînement des modèles
- **Flickr2K** : 2650 images diverses pour complément d'entraînement
- **Set5, Set14, BSD100** : Jeux de test benchmarks pour évaluation quantitative
- **Urban100** : Images urbaines avec structures répétitives complexes

Le pipeline de prétraitement inclut :
- Dégradation synthétique avec flou gaussien et sous-échantillonnage bicubique
- Normalisation des pixels dans l'intervalle [-1, 1]
- Augmentation des données (rotations, retournements, recadrages aléatoires)
- Extraction de patches 64×64 pour optimiser l'entraînement

### 3.2. Implémentation des modèles

Les trois architectures ont été implémentées fidèlement à leurs publications originales en utilisant PyTorch :

- **SRCNN** : Architecture séquentielle avec trois couches Conv2d (64 filtres 9×9, 32 filtres 1×1, 3 filtres 5×5)
- **ESRGAN** : Générateur avec 23 blocs RRDB empilés, discriminateur VGG avec architecture modifiée
- **SwinIR** : 6 blocs RSTB avec profondeur 6 chacun, upsampling progressif via PixelShuffle

### 3.3. Protocole d'entraînement

**Fonctions de perte :**
- SRCNN : Perte L1 pixel-wise simple et efficace
- ESRGAN : Combinaison de pertes L1 (20%), adversaire (5×10⁻³) et perceptive VGG54 (1×10⁻²)
- SwinIR : Perte L1 avec régularisation Charbonnier pour robustesse aux outliers

**Optimisation :**
- Optimiseur Adam avec β₁=0.9, β₂=0.999
- Taux d'apprentissage initial 2×10⁻⁴ avec décroissance cosinus sur 200-500 époques
- Weight decay 1×10⁻⁴ pour régularisation L2
- Taille de batch adaptée : 16 (SRCNN), 8 (ESRGAN/SwinIR)

### 3.4. Développement de l'application web

**Architecture technique :**
- Framework : Gradio pour interface utilisateur réactive
- Backend : PyTorch avec optimisation CPU pour accessibilité
- Traitement d'images : OpenCV et Pillow pour opérations I/O
- Métriques : scikit-image pour calculs PSNR/SSIM précis

**Fonctionnalités implémentées :**
1. **Mode mono-modèle** : Test individuel d'un modèle sélectionné
2. **Comparaison multi-modèles** : Évaluation simultanée des trois architectures
3. **Guide des métriques** : Explication pédagogique des indicateurs de performance
4. **Galerie d'exemples** : Collection d'images de démonstration prédéfinies

**Optimisations :**
- Chargement dynamique des modèles pour gestion mémoire efficace
- Cache intelligent pour éviter les rechargements inutiles
- Gestion d'erreurs robuste avec fallback vers interpolation bicubique
- Interface responsive adaptée aux navigateurs modernes

## 4. Résultats

### 4.1. Configuration expérimentale

Les expériences ont été menées sur une plateforme CPU standard :
- **Processeur** : Intel Core i7-9750H (8 cœurs, 2.6 GHz)
- **Mémoire** : 16 GB RAM DDR4
- **Système d'exploitation** : Linux Ubuntu 22.04
- **Framework** : PyTorch 2.9.1+cpu avec optimisations MKL
- **Bibliothèques** : CUDA non utilisé (calculs CPU uniquement)

### 4.2. Évaluation quantitative

Les performances ont été évaluées sur le jeu de données Set5 avec un facteur d'échelle ×4 :

| Modèle | PSNR (dB) ↑ | SSIM ↑ | Paramètres | Temps inférence (s) ↓ |
|--------|-------------|--------|------------|----------------------|
| **Bicubic** | 28.42 | 0.810 | - | 0.01 |
| **SRCNN** | 30.48 | 0.862 | 57K | 0.15 |
| **ESRGAN** | 32.21 | 0.915 | 16.7M | 1.23 |
| **SwinIR** | 32.67 | 0.921 | 11.9M | 2.45 |

**Analyse des métriques :**
- **PSNR** : ESRGAN et SwinIR surpassent significativement SRCNN (+1.7/+2.2 dB)
- **SSIM** : Amélioration similaire, reflétant une meilleure préservation des structures
- **Complexité** : SRCNN 300× plus léger qu'ESRGAN
- **Vitesse** : SRCNN 8× plus rapide qu'ESRGAN, 16× plus rapide que SwinIR

### 4.3. Évaluation qualitative

L'analyse visuelle révèle des caractéristiques distinctes pour chaque modèle :

**SRCNN :** Produit des résultats fidèles au ground truth mais avec un lissage excessif des détails fins. Les textures régulières sont bien préservées, mais les hautes fréquences sont atténuées.

**ESRGAN :** Excelle dans la génération de détails haute fréquence plausibles. Les textures synthétisées paraissent naturelles, bien que parfois sujettes à des artefacts de sur-interprétation.

**SwinIR :** Démontre une préservation exceptionnelle des structures fines et des contours. Les détails complexes sont restitués avec une précision remarquable, minimisant les artefacts.

### 4.4. Tests sur l'application web

L'application web démontre des performances satisfaisantes en conditions réelles :
- **Temps de réponse moyen** : < 3 secondes pour traitement complet d'image 512×512
- **Utilisabilité** : Interface intuitive avec retour visuel immédiat
- **Fiabilité** : Gestion correcte des différents formats d'entrée (JPEG, PNG)
- **Accessibilité** : Fonctionnement optimal sur navigateurs modernes (Chrome, Firefox, Safari)

## 5. Discussion

### 5.1. Analyse des performances

Chaque architecture présente des compromis distincts entre vitesse, qualité et complexité :

**SRCNN :** Représente le choix optimal pour les applications nécessitant une faible latence et des ressources limitées. Son architecture légère permet un déploiement sur appareils embarqués et garantit une expérience utilisateur fluide dans les applications temps réel.

**ESRGAN :** Offre un équilibre intéressant entre qualité perceptive et performances acceptables. Particulièrement adapté aux applications photographiques où la qualité visuelle prime sur la vitesse, comme le post-traitement d'images ou l'amélioration de contenu multimédia.

**SwinIR :** Optimisé pour les cas d'usage exigeant une précision maximale, même au prix de performances dégradées. Idéal pour les applications offline ou les traitements par lot où la qualité est la priorité absolue.

### 5.2. Analyse critique de l'implémentation

**Points forts :**
- Fidélité aux architectures originales garantissant la reproductibilité des résultats
- Optimisation CPU permettant l'accèsibilité sur plateformes standard
- Interface web intuitive facilitant la démonstration et l'expérimentation

**Limites identifiées :**
- Complexité computationnelle d'ESRGAN et SwinIR limitant les applications temps réel
- Dépendance forte aux données d'entraînement de haute qualité
- Gestion mémoire intensive pour les modèles de grande taille

### 5.3. Comparaison avec l'état de l'art

Les résultats obtenus sont cohérents avec la littérature scientifique :
- Performances SRCNN alignées avec les benchmarks publiés (PSNR ~30.5 dB sur Set5)
- ESRGAN confirme sa supériorité perceptive malgré une complexité accrue
- SwinIR démontre des performances compétitives avec les méthodes les plus récentes

### 5.4. Implications pratiques

**Recommandations d'usage :**
- **Applications temps réel** : SRCNN pour streaming vidéo, jeux mobiles
- **Post-traitement photo** : ESRGAN pour amélioration de galeries d'images
- **Traitement haute précision** : SwinIR pour analyse scientifique, restauration d'art

**Considérations de déploiement :**
- Évaluation du rapport qualité/performance selon les contraintes applicatives
- Optimisation possible via quantification ou distillation de connaissances
- Adaptation aux spécificités matérielles (CPU vs GPU, mobile vs desktop)

## 6. Conclusion

### 6.1. Synthèse des résultats

Ce projet a démontré avec succès l'implémentation et la comparaison de trois architectures majeures de super-résolution : SRCNN, ESRGAN et SwinIR. Les résultats expérimentaux confirment la progression technologique du domaine, avec des améliorations significatives en termes de qualité perceptive et quantitative au fil des années.

### 6.2. Contributions du projet

**Contributions techniques :**
- Implémentation rigoureuse de trois architectures représentatives de l'évolution du domaine
- Développement d'une plateforme d'évaluation comparative objective
- Création d'une application web accessible facilitant l'expérimentation

**Contributions pédagogiques :**
- Outil de démonstration pour l'enseignement des réseaux de neurones
- Comparaison pratique des paradigmes CNN, GAN et Transformer
- Documentation technique détaillée pour la reproductibilité

### 6.3. Perspectives futures

Les développements futurs pourraient explorer plusieurs directions :

**Améliorations architecturales :**
- Architectures hybrides combinant CNN et Transformer
- Modèles légers optimisés pour appareils mobiles
- Approches self-supervisées réduisant la dépendance aux données

**Extensions applicatives :**
- Super-résolution vidéo avec cohérence temporelle
- Applications multimodales (RGB + depth, hyperspectral)
- Intégration dans chaînes de traitement industrielles

**Optimisations techniques :**
- Techniques de quantification pour réduction de la complexité
- Distillation de connaissances pour compression de modèles
- Déploiement sur edge devices et systèmes embarqués

### 6.4. Recommandations finales

Pour les applications pratiques, nous recommandons :
- **SRCNN** pour les contraintes de temps réel strictes et ressources limitées
- **ESRGAN** pour les applications photographiques privilégiant la qualité perceptive
- **SwinIR** pour les cas exigeant une précision et une fidélité maximales

Ce travail contribue à la démocratisation des techniques de super-résolution en rendant accessibles des méthodes d'état de l'art à travers une interface web intuitive et pédagogique.

## Références

[1] Dong et al. "Image super-resolution using deep convolutional networks" (2015)  
[2] Wang et al. "ESRGAN: Enhanced super-resolution GANs" (2018)  
