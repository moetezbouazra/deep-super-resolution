"""
Utility functions for training and evaluation.
"""

import torch
import yaml
import os
import random
import numpy as np
from typing import Dict, Any, Optional
import logging


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        dict: Configuration dictionary
    """
    # TODO: Implement config loading with base config inheritance
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Handle base config inheritance
    if 'base' in config:
        base_path = os.path.join(os.path.dirname(config_path), config['base'])
        base_config = load_config(base_path)
        
        # Merge configs (current config overrides base)
        merged_config = deep_merge(base_config, config)
        return merged_config
    
    return config


def deep_merge(base: Dict, override: Dict) -> Dict:
    """
    Deep merge two dictionaries.
    
    Args:
        base (dict): Base dictionary
        override (dict): Override dictionary
        
    Returns:
        dict: Merged dictionary
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


def save_checkpoint(
    state: Dict[str, Any],
    checkpoint_dir: str,
    filename: str = 'checkpoint.pth'
) -> None:
    """
    Save training checkpoint.
    
    Args:
        state (dict): State dictionary containing model, optimizer, etc.
        checkpoint_dir (str): Directory to save checkpoint
        filename (str): Checkpoint filename
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path (str): Path to checkpoint file
        model (nn.Module): Model to load weights into
        optimizer (Optimizer, optional): Optimizer to load state into
        scheduler (optional): Learning rate scheduler to load state into
        
    Returns:
        dict: Checkpoint state
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load model weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # Load optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scheduler state
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    return checkpoint


def set_random_seed(seed: int, deterministic: bool = False) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed (int): Random seed
        deterministic (bool): Whether to use deterministic algorithms
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def setup_logger(
    log_dir: str,
    log_level: int = logging.INFO,
    log_file: str = 'train.log'
) -> logging.Logger:
    """
    Setup logger for training.
    
    Args:
        log_dir (str): Directory for log files
        log_level (int): Logging level
        log_file (str): Log filename
        
    Returns:
        logging.Logger: Configured logger
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger('SR')
    logger.setLevel(log_level)
    
    # File handler
    fh = logging.FileHandler(os.path.join(log_dir, log_file))
    fh.setLevel(log_level)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(log_level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


class AverageMeter:
    """
    Computes and stores the average and current value.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        Update statistics.
        
        Args:
            val (float): New value
            n (int): Number of samples
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_optimizer(config: Dict, parameters) -> torch.optim.Optimizer:
    """
    Create optimizer from configuration.
    
    Args:
        config (dict): Configuration dictionary
        parameters: Model parameters
        
    Returns:
        torch.optim.Optimizer: Optimizer
    """
    train_cfg = config.get('training', {})
    optimizer_type = train_cfg.get('optimizer', 'Adam').lower()
    lr = train_cfg.get('lr', 1e-4)
    weight_decay = train_cfg.get('weight_decay', 0.0)
    
    if optimizer_type == 'adam':
        beta1 = train_cfg.get('beta1', 0.9)
        beta2 = train_cfg.get('beta2', 0.999)
        optimizer = torch.optim.Adam(
            parameters,
            lr=lr,
            betas=(beta1, beta2),
            weight_decay=weight_decay
        )
    elif optimizer_type == 'adamw':
        beta1 = train_cfg.get('beta1', 0.9)
        beta2 = train_cfg.get('beta2', 0.999)
        optimizer = torch.optim.AdamW(
            parameters,
            lr=lr,
            betas=(beta1, beta2),
            weight_decay=weight_decay
        )
    elif optimizer_type == 'sgd':
        momentum = train_cfg.get('momentum', 0.9)
        optimizer = torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    return optimizer


def get_scheduler(config: Dict, optimizer: torch.optim.Optimizer):
    """
    Create learning rate scheduler from configuration.
    
    Args:
        config (dict): Configuration dictionary
        optimizer (Optimizer): Optimizer
        
    Returns:
        Learning rate scheduler
    """
    train_cfg = config.get('training', {})
    scheduler_type = train_cfg.get('lr_scheduler', 'MultiStepLR')
    
    if scheduler_type == 'MultiStepLR':
        milestones = train_cfg.get('lr_decay_steps', [50, 75])
        gamma = train_cfg.get('lr_decay_gamma', 0.5)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma
        )
    elif scheduler_type == 'StepLR':
        step_size = train_cfg.get('lr_decay_steps', [50])[0]
        gamma = train_cfg.get('lr_decay_gamma', 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
    elif scheduler_type == 'CosineAnnealingLR':
        T_max = train_cfg.get('epochs', 100)
        eta_min = train_cfg.get('lr_min', 1e-7)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=T_max,
            eta_min=eta_min
        )
    else:
        scheduler = None
    
    return scheduler


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert tensor to numpy array.
    
    Args:
        tensor (torch.Tensor): Input tensor (C, H, W) or (B, C, H, W)
        
    Returns:
        np.ndarray: Numpy array (H, W, C) or (B, H, W, C)
    """
    if tensor.dim() == 4:
        # Batch of images
        arr = tensor.detach().cpu().permute(0, 2, 3, 1).numpy()
    else:
        # Single image
        arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    
    return np.clip(arr, 0, 1)


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test AverageMeter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i)
    print(f"Average: {meter.avg}")
    
    # Test random seed
    set_random_seed(42)
    print(f"Random number: {torch.rand(1).item()}")
    
    print("Utilities test completed!")
