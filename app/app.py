"""
Application Web Professionnelle de Super-Résolution
Démo interactive présentant les modèles SRCNN, ESRGAN et SwinIR
"""

import gradio as gr
import numpy as np
import cv2
from PIL import Image
import torch
from pathlib import Path
import time
from typing import Dict, List, Tuple, Optional

# Import utilities
import sys
sys.path.insert(0, str(Path(__file__).parent))
from utils.model_loader import ModelManager
from utils.inference_utils import (
    load_image, tensor_to_image, upscale_bicubic,
    run_inference, calculate_metrics, apply_preprocessing,
    create_comparison_grid, save_image
)


# Initialize model manager
model_manager = ModelManager(device='cpu')

# Global cache for results
results_cache = {}


def process_single_model(
    input_image: np.ndarray,
    model_name: str,
    scale_factor: int,
    denoise: bool,
    sharpen: bool
) -> Tuple[np.ndarray, Dict, float]:
    """
    Traite l'image avec un seul modèle.
    
    Retourne:
        Tuple de (image_sortie, métriques, temps_inférence)
    """
    try:
        # Apply preprocessing
        processed_img = apply_preprocessing(input_image, denoise, sharpen)
        
        # Load image as tensor
        _, img_tensor = load_image(processed_img, max_size=512)
        
        # Load model
        model = model_manager.load_model(model_name, scale_factor)
        
        # Run inference
        output_img, inference_time = run_inference(model, img_tensor, device='cpu')
        
        # Calculate perceptual metrics (no ground truth available in demo)
        bicubic = upscale_bicubic(processed_img, scale_factor)
        metrics = calculate_metrics(bicubic, output_img, reference_available=False)
        
        return output_img, metrics, inference_time
        
    except Exception as e:
        print(f"Error processing {model_name}: {e}")
        # Return bicubic as fallback
        bicubic = upscale_bicubic(input_image, scale_factor)
        return bicubic, {'sharpness': 0, 'edge_density': 0, 'improvement': 0}, 0.0


def upscale_image(
    input_image: np.ndarray,
    model_selection: str,
    scale_factor: int,
    denoise: bool = False,
    sharpen: bool = False
) -> Tuple[np.ndarray, str]:
    """
    Fonction principale pour agrandir l'image avec le(s) modèle(s) sélectionné(s).
    
    Args:
        input_image: Tableau d'image d'entrée
        model_selection: "SRCNN", "ESRGAN", "SwinIR", ou "Compare All"
        scale_factor: Facteur d'agrandissement (2, 4, ou 8)
        denoise: Appliquer le débruitage
        sharpen: Appliquer la netteté
        
    Returns:
        Tuple de (image_sortie, texte_info)
    """
    if input_image is None:
        return None, "⚠️ Veuillez d'abord télécharger une image."
    
    # Ensure RGB
    if len(input_image.shape) == 2:
        input_image = cv2.cvtColor(input_image, cv2.COLOR_GRAY2RGB)
    
    start_time = time.time()
    
    if model_selection == "Compare All":
        # Process with all models
        results = {}
        info_parts = ["📊 **Résultats de Comparaison**\n"]
        
        # Bicubic baseline
        bicubic = upscale_bicubic(input_image, scale_factor)
        results['Bicubic'] = bicubic
        
        for model_name in ['SRCNN', 'ESRGAN', 'SwinIR']:
            output, metrics, inf_time = process_single_model(
                input_image, model_name, scale_factor, denoise, sharpen
            )
            results[model_name] = output
            
            info_parts.append(
                f"\n**{model_name}**\n"
                f"- Netteté: {metrics['sharpness']:.1f}\n"
                f"- Contours: {metrics['edge_density']:.1f}%\n"
                f"- Amélioration: {metrics['improvement']:.1f}%\n"
                f"- Temps: {inf_time:.2f}s"
            )
        
        # Create comparison grid
        output_image = create_comparison_grid(results)
        total_time = time.time() - start_time
        info_parts.append(f"\n⏱️ Temps total: {total_time:.2f}s")
        
        return output_image, "\n".join(info_parts)
    
    else:
        # Single model
        output, metrics, inf_time = process_single_model(
            input_image, model_selection, scale_factor, denoise, sharpen
        )
        
        info_text = (
            f"✅ **Résultats {model_selection}**\n\n"
            f"📈 **Métriques:**\n"
            f"- Netteté (Laplacian): {metrics['sharpness']:.1f}\n"
            f"- Densité des contours: {metrics['edge_density']:.1f}%\n"
            f"- Amélioration vs Bicubic: {metrics['improvement']:.1f}%\n\n"
            f"⏱️ **Temps d'Inférence:** {inf_time:.2f}s\n\n"
            f"📐 **Entrée:** {input_image.shape[1]}×{input_image.shape[0]}\n"
            f"📐 **Sortie:** {output.shape[1]}×{output.shape[0]}"
        )
        
        return output, info_text


def create_demo_interface():
    """Crée l'interface Gradio."""
    
    # Custom CSS with magnifier functionality
    custom_css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
    }
    .header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .model-info {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .image-container {
        position: relative;
        display: inline-block;
        cursor: crosshair;
    }
    .magnifier {
        position: absolute;
        border: 3px solid #667eea;
        border-radius: 50%;
        cursor: none;
        pointer-events: none;
        display: none;
        background-repeat: no-repeat;
        box-shadow: 0 0 20px rgba(0,0,0,0.5);
        z-index: 1000;
    }
    .source-magnifier {
        border-color: #ff6b6b;
    }
    .result-magnifier {
        border-color: #51cf66;
    }
    .magnifier-label {
        position: absolute;
        bottom: -25px;
        left: 50%;
        transform: translateX(-50%);
        background: rgba(0,0,0,0.8);
        color: white;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 10px;
        white-space: nowrap;
    }
    """
    
    # Load sample images
    samples_dir = Path(__file__).parent / 'assets' / 'samples'
    sample_images = [
        [str(samples_dir / 'sample_landscape.jpg')],
        [str(samples_dir / 'sample_text.jpg')],
        [str(samples_dir / 'sample_pattern.jpg')],
        [str(samples_dir / 'sample_portrait.jpg')]
    ]
    
    with gr.Blocks(css=custom_css, title="Démo Super-Résolution") as demo:
        
        gr.HTML("""
        <div class="header">
            <h1>🎨 Démo de Super-Résolution d'Images</h1>
            <p>Améliorez la qualité d'image avec des modèles d'apprentissage profond de pointe</p>
        </div>
        """)
        
        with gr.Tabs():
            
            # Tab 1: Single Model Inference
            with gr.Tab("🚀 Modèle Unique"):
                gr.Markdown("""
                ### Téléchargez une image et améliorez-la avec le modèle de votre choix
                Comparez différents modèles pour voir lequel fonctionne le mieux pour votre cas d'usage.
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        input_img = gr.Image(
                            label="📤 Image d'Entrée",
                            type="numpy",
                            height=400
                        )
                        
                        model_choice = gr.Radio(
                            choices=["SRCNN", "ESRGAN", "SwinIR"],
                            value="ESRGAN",
                            label="🧠 Sélectionner le Modèle",
                            info="Choisissez le modèle de super-résolution"
                        )
                        
                        scale_choice = gr.Radio(
                            choices=[2, 4],
                            value=4,
                            label="🔍 Facteur d'Agrandissement",
                            info="Plus élevé = sortie plus grande"
                        )
                        
                        with gr.Accordion("⚙️ Options Avancées", open=False):
                            denoise_check = gr.Checkbox(
                                label="Débruitage",
                                value=False,
                                info="Supprimer le bruit avant l'agrandissement"
                            )
                            sharpen_check = gr.Checkbox(
                                label="Netteté",
                                value=False,
                                info="Accentuer les contours (utiliser avec précaution)"
                            )
                        
                        process_btn = gr.Button("✨ Améliorer l'Image", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        output_img = gr.Image(
                            label="📥 Image Améliorée",
                            type="numpy",
                            height=400
                        )
                        info_box = gr.Markdown(label="ℹ️ Résultats")
                
                # Model information cards
                with gr.Accordion("📚 Informations sur les Modèles", open=False):
                    gr.Markdown("""
                    #### SRCNN (Réseau de Neurones Convolutif pour Super-Résolution)
                    - **Vitesse:** ⚡⚡⚡ Très Rapide
                    - **Qualité:** ⭐⭐⭐ Bonne
                    - **Idéal pour:** Traitement rapide, environnements à ressources limitées
                    - **Architecture:** CNN à 3 couches (~57K paramètres)
                    
                    #### ESRGAN (GAN Amélioré pour Super-Résolution)
                    - **Vitesse:** ⚡⚡ Modérée
                    - **Qualité:** ⭐⭐⭐⭐⭐ Excellente
                    - **Idéal pour:** Images naturelles, résultats photo-réalistes
                    - **Architecture:** GAN basé sur RRDB (~16.7M paramètres)
                    
                    #### SwinIR (Swin Transformer pour la Restauration d'Images)
                    - **Vitesse:** ⚡ Lente (sur CPU)
                    - **Qualité:** ⭐⭐⭐⭐⭐ Excellente
                    - **Idéal pour:** Détails fins, texte, textures complexes
                    - **Architecture:** Basée sur Transformer (~11.9M paramètres)
                    """)
                
                process_btn.click(
                    fn=upscale_image,
                    inputs=[input_img, model_choice, scale_choice, denoise_check, sharpen_check],
                    outputs=[output_img, info_box]
                )
            
            # Tab 2: Model Comparison
            with gr.Tab("📊 Comparer Tous les Modèles"):
                gr.Markdown("""
                ### Comparez les résultats des trois modèles côte à côte
                Voyez comment différentes architectures traitent la même image.
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        comp_input_img = gr.Image(
                            label="📤 Image d'Entrée",
                            type="numpy",
                            height=400
                        )
                        
                        comp_scale = gr.Radio(
                            choices=[2, 4],
                            value=4,
                            label="🔍 Facteur d'Agrandissement"
                        )
                        
                        compare_btn = gr.Button("🔬 Comparer Tous les Modèles", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        comp_output_img = gr.Image(
                            label="📊 Grille de Comparaison",
                            type="numpy",
                            height=400
                        )
                        comp_info = gr.Markdown(label="ℹ️ Métriques de Comparaison")
                
                gr.Markdown("""
                **Disposition de la Grille:** Haut-gauche: Bicubique | Haut-droite: SRCNN | Bas-gauche: ESRGAN | Bas-droite: SwinIR
                """)
                
                compare_btn.click(
                    fn=lambda img, scale: upscale_image(img, "Compare All", scale, False, False),
                    inputs=[comp_input_img, comp_scale],
                    outputs=[comp_output_img, comp_info]
                )
            
            # Tab 3: Metrics Explained
            with gr.Tab("📖 Comprendre les Métriques"):
                gr.Markdown("""
                ## Explication des Métriques de Qualité d'Image
                
                ### 🔪 Netteté (Laplacian Variance)
                - **Plage:** 0-∞ (plus élevé = plus net)
                - **Ce qu'elle mesure:** Variation des gradients dans l'image
                - **Interprétation:**
                  - < 100: Image très floue
                  - 100-500: Netteté modérée
                  - 500-2000: Bonne netteté
                  - > 2000: Excellente netteté
                - **Note:** Valeurs absolues varient selon le contenu de l'image
                
                ### 🎨 Densité des Contours
                - **Plage:** 0-100% (pourcentage de pixels formant des contours)
                - **Ce qu'elle mesure:** Quantité de détails/structures détectés
                - **Interprétation:**
                  - < 5%: Peu de détails
                  - 5-15%: Quantité normale de détails
                  - 15-25%: Beaucoup de détails
                  - > 25%: Très riche en détails (ou bruit)
                - **Note:** Plus élevé n'est pas toujours mieux (peut indiquer du bruit)
                
                ### 📊 Amélioration vs Bicubic
                - **Plage:** 0-100% (différence par rapport à l'interpolation bicubique)
                - **Ce qu'elle mesure:** À quel point le modèle diffère du baseline
                - **Interprétation:**
                  - 0-5%: Très similaire au bicubic (peu d'amélioration)
                  - 5-15%: Amélioration modérée
                  - 15-30%: Amélioration significative
                  - > 30%: Transformation majeure
                - **Note:** Plus de différence = plus de traitement par le modèle
                
                ### ℹ️ Pourquoi pas PSNR/SSIM ?
                Ces métriques nécessitent une **image de référence haute résolution**, 
                qui n'est pas disponible lors de l'upscaling d'images réelles. 
                Les métriques affichées ici sont **perceptuelles** et ne nécessitent 
                pas de ground truth.
                
                ### ⏱️ Temps d'Inférence
                - Temps nécessaire pour traiter l'image
                - Dépend de: Complexité du modèle, taille de l'image, matériel
                - **Note:** Ces temps sont sur CPU; GPU serait beaucoup plus rapide
                
                ### 🤔 Pourquoi les Différents Modèles Produisent des Résultats Différents?
                
                1. **Différences d'Architecture:**
                   - SRCNN utilise des convolutions simples (rapide mais limité)
                   - ESRGAN utilise des blocs denses résiduels (meilleure extraction de caractéristiques)
                   - SwinIR utilise des mécanismes d'attention (capture les dépendances à longue portée)
                
                2. **Données d'Entraînement:**
                   - Différents modèles entraînés sur différents ensembles de données
                   - Affecte les motifs qu'ils apprennent
                
                3. **Fonctions Objectif:**
                   - SRCNN: Perte MSE au niveau des pixels
                   - ESRGAN: Perte perceptuelle + adversariale
                   - SwinIR: Combinaison de pertes
                
                4. **Compromis:**
                   - Vitesse vs Qualité
                   - Netteté vs Naturalité
                   - Préservation des détails vs Réduction des artefacts
                """)
            
            # Tab 4: Sample Gallery
            with gr.Tab("🖼️ Images Exemples"):
                gr.Markdown("""
                ### Essayez ces images exemples pour tester les modèles
                Cliquez sur n'importe quel échantillon pour le charger dans l'interface.
                """)
                
                gr.Examples(
                    examples=sample_images,
                    inputs=input_img,
                    label="Images Exemples"
                )
        
        # Footer with improved magnifier script
        gr.HTML("""
        <div style="text-align: center; margin-top: 30px; padding: 20px; background: #f8f9fa; border-radius: 8px;">
            <p><strong>Vitrine des Modèles de Super-Résolution</strong></p>
            <p>Propulsé par PyTorch | SRCNN, ESRGAN, SwinIR</p>
            <p style="color: #666; font-size: 0.9em;">
                💡 Astuce: Pour de meilleurs résultats, utilisez des images claires avec des détails visibles. 
                Les entrées extrêmement floues ou de faible qualité peuvent ne pas s'améliorer de manière significative.
            </p>
            <p style="color: #667eea; font-weight: bold; margin-top: 10px;">
                🔍 Survolez les images résultats pour comparer avec la source en utilisant la loupe (Source=Rouge, Résultat=Vert)
            </p>
        </div>
        
        <script>
        (function() {
            let magnifiers = new Map();
            const MAGNIFIER_SIZE = 150;
            const ZOOM = 3;
            
            function createMagnifiers(resultImg) {
                if (magnifiers.has(resultImg)) return;
                
                // Create container wrapper
                const wrapper = document.createElement('div');
                wrapper.style.position = 'relative';
                wrapper.style.display = 'inline-block';
                
                // Wrap the image
                const parent = resultImg.parentNode;
                parent.insertBefore(wrapper, resultImg);
                wrapper.appendChild(resultImg);
                
                // Create source magnifier (red)
                const sourceMag = document.createElement('div');
                sourceMag.className = 'magnifier source-magnifier';
                Object.assign(sourceMag.style, {
                    position: 'absolute',
                    width: MAGNIFIER_SIZE + 'px',
                    height: MAGNIFIER_SIZE + 'px',
                    border: '3px solid #ff6b6b',
                    borderRadius: '50%',
                    display: 'none',
                    pointerEvents: 'none',
                    backgroundRepeat: 'no-repeat',
                    boxShadow: '0 0 20px rgba(0,0,0,0.5)',
                    zIndex: '9999'
                });
                
                const sourceLabel = document.createElement('div');
                sourceLabel.textContent = 'Source';
                Object.assign(sourceLabel.style, {
                    position: 'absolute',
                    bottom: '-25px',
                    left: '50%',
                    transform: 'translateX(-50%)',
                    background: 'rgba(255,107,107,0.9)',
                    color: 'white',
                    padding: '3px 8px',
                    borderRadius: '4px',
                    fontSize: '11px',
                    fontWeight: 'bold',
                    whiteSpace: 'nowrap'
                });
                sourceMag.appendChild(sourceLabel);
                
                // Create result magnifier (green)
                const resultMag = document.createElement('div');
                resultMag.className = 'magnifier result-magnifier';
                Object.assign(resultMag.style, {
                    position: 'absolute',
                    width: MAGNIFIER_SIZE + 'px',
                    height: MAGNIFIER_SIZE + 'px',
                    border: '3px solid #51cf66',
                    borderRadius: '50%',
                    display: 'none',
                    pointerEvents: 'none',
                    backgroundRepeat: 'no-repeat',
                    boxShadow: '0 0 20px rgba(0,0,0,0.5)',
                    zIndex: '9999'
                });
                
                const resultLabel = document.createElement('div');
                resultLabel.textContent = 'Résultat';
                Object.assign(resultLabel.style, {
                    position: 'absolute',
                    bottom: '-25px',
                    left: '50%',
                    transform: 'translateX(-50%)',
                    background: 'rgba(81,207,102,0.9)',
                    color: 'white',
                    padding: '3px 8px',
                    borderRadius: '4px',
                    fontSize: '11px',
                    fontWeight: 'bold',
                    whiteSpace: 'nowrap'
                });
                resultMag.appendChild(resultLabel);
                
                wrapper.appendChild(sourceMag);
                wrapper.appendChild(resultMag);
                
                magnifiers.set(resultImg, { sourceMag, resultMag, wrapper });
                
                // Mouse events
                resultImg.addEventListener('mouseenter', () => {
                    sourceMag.style.display = 'block';
                    resultMag.style.display = 'block';
                    resultImg.style.cursor = 'none';
                });
                
                resultImg.addEventListener('mouseleave', () => {
                    sourceMag.style.display = 'none';
                    resultMag.style.display = 'none';
                    resultImg.style.cursor = 'default';
                });
                
                resultImg.addEventListener('mousemove', (e) => {
                    const rect = resultImg.getBoundingClientRect();
                    const x = e.clientX - rect.left;
                    const y = e.clientY - rect.top;
                    
                    // Find source image
                    const sourceImg = document.querySelector('img[data-testid*="Input"]') || 
                                    Array.from(document.querySelectorAll('img')).find(img => 
                                        img.alt && (img.alt.includes('Input') || img.alt.includes('📤')));
                    
                    // Position magnifiers
                    const gap = 20;
                    sourceMag.style.left = Math.max(0, x - MAGNIFIER_SIZE - gap) + 'px';
                    sourceMag.style.top = Math.max(0, y - MAGNIFIER_SIZE / 2) + 'px';
                    
                    resultMag.style.left = Math.min(rect.width - MAGNIFIER_SIZE, x + gap) + 'px';
                    resultMag.style.top = Math.max(0, y - MAGNIFIER_SIZE / 2) + 'px';
                    
                    // Update result magnifier
                    const bgX = -(x * ZOOM - MAGNIFIER_SIZE / 2);
                    const bgY = -(y * ZOOM - MAGNIFIER_SIZE / 2);
                    resultMag.style.backgroundImage = `url("${resultImg.src}")`;
                    resultMag.style.backgroundSize = `${resultImg.width * ZOOM}px ${resultImg.height * ZOOM}px`;
                    resultMag.style.backgroundPosition = `${bgX}px ${bgY}px`;
                    
                    // Update source magnifier
                    if (sourceImg && sourceImg.complete && sourceImg.naturalWidth > 0) {
                        const sourceX = x * (sourceImg.naturalWidth / resultImg.width);
                        const sourceY = y * (sourceImg.naturalHeight / resultImg.height);
                        const srcBgX = -(sourceX * ZOOM - MAGNIFIER_SIZE / 2);
                        const srcBgY = -(sourceY * ZOOM - MAGNIFIER_SIZE / 2);
                        
                        sourceMag.style.backgroundImage = `url("${sourceImg.src}")`;
                        sourceMag.style.backgroundSize = `${sourceImg.naturalWidth * ZOOM}px ${sourceImg.naturalHeight * ZOOM}px`;
                        sourceMag.style.backgroundPosition = `${srcBgX}px ${srcBgY}px`;
                    }
                });
            }
            
            function scanAndAttach() {
                const resultImages = document.querySelectorAll('img[alt*="Enhanced"], img[alt*="Result"]');
                resultImages.forEach(img => {
                    if (img.complete && img.naturalWidth > 0 && !magnifiers.has(img)) {
                        createMagnifiers(img);
                    }
                });
            }
            
            // Initial scan
            if (document.readyState === 'loading') {
                document.addEventListener('DOMContentLoaded', scanAndAttach);
            } else {
                scanAndAttach();
            }
            
            // Monitor for new images
            const observer = new MutationObserver(() => {
                setTimeout(scanAndAttach, 300);
            });
            
            observer.observe(document.body, {
                childList: true,
                subtree: true
            });
            
            // Periodic check
            setInterval(scanAndAttach, 2000);
        })();
        </script>
        """)
    
    return demo


if __name__ == "__main__":
    # Create and launch the interface
    demo = create_demo_interface()
    
    print("\n" + "="*70)
    print("🚀 Démarrage de l'Application Web de Super-Résolution")
    print("="*70)
    print("\n📌 Fonctionnalités:")
    print("  ✓ Trois modèles de pointe (SRCNN, ESRGAN, SwinIR)")
    print("  ✓ Multiples facteurs d'agrandissement (2x, 4x)")
    print("  ✓ Mode de comparaison côte à côte")
    print("  ✓ Métriques perceptuelles (Netteté, Contours, Amélioration)")
    print("  ✓ Images exemples incluses")
    print("\n⚠️  Note: Exécution sur CPU (plus lent mais fonctionne sans GPU)")
    print("\n" + "="*70 + "\n")
    
    # Launch with share=False for local only, share=True for public link
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )
