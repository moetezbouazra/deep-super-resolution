"""
Model initialization and utility functions.
"""

from .srcnn import SRCNN, build_srcnn
from .esrgan import RRDBNet, VGGDiscriminator, build_esrgan
from .swinir import SwinIR, build_swinir

__all__ = [
    'SRCNN',
    'RRDBNet',
    'VGGDiscriminator',
    'SwinIR',
    'build_srcnn',
    'build_esrgan',
    'build_swinir',
    'build_model'
]


def build_model(config: dict):
    """
    Build model based on configuration.
    
    Args:
        config (dict): Configuration dictionary containing model specifications
        
    Returns:
        Model or tuple of models (for GAN-based approaches)
        
    Raises:
        ValueError: If model name is not recognized
    """
    model_name = config.get('model', {}).get('name', '').lower()
    
    if model_name == 'srcnn':
        return build_srcnn(config)
    elif model_name == 'esrgan':
        return build_esrgan(config)
    elif model_name == 'swinir':
        return build_swinir(config)
    else:
        raise ValueError(f"Unknown model: {model_name}. Supported models: srcnn, esrgan, swinir")
