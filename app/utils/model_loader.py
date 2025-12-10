"""
Model loader and manager for super-resolution models.
Handles loading pre-trained weights and model initialization.
"""

import torch
import sys
from pathlib import Path
from typing import Dict, Optional

# Add parent directory to path to import models
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from models import SRCNN, RRDBNet, SwinIR


class ModelManager:
    """Manages loading and caching of super-resolution models."""
    
    MODEL_CONFIGS = {
        'SRCNN': {
            'class': SRCNN,
            'params': {'scale_factor': 4},
            'checkpoint_4x': 'checkpoints/pretrained/SRCNN_x4.pth',
            'checkpoint_2x': 'checkpoints/pretrained/SRCNN_x2.pth',
            'description': 'Fast and lightweight 3-layer CNN. Best for: Quick processing, low-resource environments.',
            'speed': 'Very Fast',
            'quality': 'Good'
        },
        'ESRGAN': {
            'class': RRDBNet,
            'params': {
                'num_channels': 3,
                'num_features': 64,
                'num_blocks': 23,
                'num_grow_channels': 32,
                'scale_factor': 4
            },
            'checkpoint_4x': 'checkpoints/pretrained/ESRGAN_x4.pth',
            'checkpoint_2x': 'checkpoints/pretrained/ESRGAN_x2.pth',
            'description': 'Enhanced SRGAN with perceptual quality. Best for: Natural images, photo-realistic results.',
            'speed': 'Moderate',
            'quality': 'Excellent'
        },
        'SwinIR': {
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
            },
            'checkpoint_4x': 'checkpoints/pretrained/SwinIR_lightweight_x4.pth',
            'checkpoint_2x': 'checkpoints/pretrained/SwinIR_classical_x2.pth',
            'description': 'Transformer-based architecture. Best for: Fine details, text, complex textures.',
            'speed': 'Slow',
            'quality': 'Excellent'
        }
    }
    
    def __init__(self, device='cpu'):
        self.device = device
        self.loaded_models = {}
        self.project_root = Path(__file__).parent.parent.parent
        
    def load_model(self, model_name: str, scale_factor: int = 4) -> torch.nn.Module:
        """
        Load a model with the specified scale factor.
        
        Args:
            model_name: One of 'SRCNN', 'ESRGAN', 'SwinIR'
            scale_factor: Upscaling factor (2, 4, or 8)
            
        Returns:
            Loaded model in eval mode
        """
        cache_key = f"{model_name}_x{scale_factor}"
        
        # Return cached model if available
        if cache_key in self.loaded_models:
            return self.loaded_models[cache_key]
        
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}")
        
        config = self.MODEL_CONFIGS[model_name]
        
        # Update scale factor in params
        params = config['params'].copy()
        if 'scale_factor' in params:
            params['scale_factor'] = scale_factor
        if 'upscale' in params:
            params['upscale'] = scale_factor
        
        # Initialize model
        model = config['class'](**params)
        
        # Load checkpoint if available
        checkpoint_key = f'checkpoint_{scale_factor}x'
        if checkpoint_key in config:
            checkpoint_path = self.project_root / config[checkpoint_key]
            
            if checkpoint_path.exists():
                print(f"Loading {model_name} {scale_factor}x from {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                # Handle different checkpoint formats
                if 'params_ema' in checkpoint:
                    state_dict = checkpoint['params_ema']
                elif 'params' in checkpoint:
                    state_dict = checkpoint['params']
                elif 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                else:
                    state_dict = checkpoint
                
                # Load with strict=False to handle minor architecture differences
                try:
                    model.load_state_dict(state_dict, strict=True)
                except RuntimeError as e:
                    print(f"Warning: Loading with strict=False due to: {e}")
                    model.load_state_dict(state_dict, strict=False)
            else:
                print(f"Warning: Checkpoint not found at {checkpoint_path}")
                print(f"Using randomly initialized {model_name} (results will be poor)")
        
        model.to(self.device)
        model.eval()
        
        # Cache the model
        self.loaded_models[cache_key] = model
        
        return model
    
    def get_model_info(self, model_name: str) -> Dict:
        """Get information about a model."""
        if model_name not in self.MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_name}")
        
        config = self.MODEL_CONFIGS[model_name].copy()
        config.pop('class', None)
        config.pop('params', None)
        return config
    
    def list_available_models(self) -> list:
        """List all available model names."""
        return list(self.MODEL_CONFIGS.keys())
    
    def clear_cache(self):
        """Clear all cached models to free memory."""
        self.loaded_models.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
