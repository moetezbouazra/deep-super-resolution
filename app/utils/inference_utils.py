"""
Inference utilities for super-resolution.
Handles image processing, model inference, and metric calculation.
"""

import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import time
from typing import Dict, Tuple, Optional
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def load_image(image_path_or_array, max_size: int = 512) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Load and preprocess image for inference.
    
    Args:
        image_path_or_array: Path to image or numpy array
        max_size: Maximum dimension size (images larger will be resized)
        
    Returns:
        Tuple of (original_array, preprocessed_tensor)
    """
    # Load image
    if isinstance(image_path_or_array, (str, Path)):
        img = cv2.imread(str(image_path_or_array), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(image_path_or_array, np.ndarray):
        img = image_path_or_array
        if img.shape[-1] == 4:  # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    else:  # PIL Image
        img = np.array(image_path_or_array)
        if img.shape[-1] == 4:  # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    
    # Resize if too large
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # Convert to tensor
    img_float = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(img_float, (2, 0, 1))).float()
    tensor = tensor.unsqueeze(0)  # Add batch dimension
    
    return img, tensor


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert tensor back to numpy array image.
    
    Args:
        tensor: PyTorch tensor (1, C, H, W) or (C, H, W)
        
    Returns:
        Numpy array (H, W, C) in range [0, 255]
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    img = tensor.detach().cpu().float().clamp_(0, 1).numpy()
    img = np.transpose(img, (1, 2, 0))
    img = (img * 255.0).round().astype(np.uint8)
    
    return img


def upscale_bicubic(img: np.ndarray, scale_factor: int) -> np.ndarray:
    """
    Baseline bicubic upscaling.
    
    Args:
        img: Input image array
        scale_factor: Upscaling factor
        
    Returns:
        Upscaled image
    """
    h, w = img.shape[:2]
    new_h, new_w = h * scale_factor, w * scale_factor
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def run_inference(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: str = 'cpu'
) -> Tuple[np.ndarray, float]:
    """
    Run super-resolution inference.
    
    Args:
        model: Loaded SR model
        image_tensor: Preprocessed image tensor
        device: Device to run on
        
    Returns:
        Tuple of (output_image, inference_time)
    """
    model.eval()
    image_tensor = image_tensor.to(device)
    
    start_time = time.time()
    
    with torch.no_grad():
        output = model(image_tensor)
    
    inference_time = time.time() - start_time
    
    output_img = tensor_to_image(output)
    
    return output_img, inference_time


def calculate_metrics(img1: np.ndarray, img2: np.ndarray, reference_available: bool = False) -> Dict[str, float]:
    """
    Calculate image quality metrics.
    
    Args:
        img1: First image (reference or baseline)
        img2: Second image (to evaluate)
        reference_available: If True, calculate PSNR/SSIM. If False, calculate perceptual metrics.
        
    Returns:
        Dictionary with quality metrics
    """
    # Ensure same size
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    if reference_available:
        # Calculate PSNR and SSIM when ground truth is available
        psnr_value = psnr(img1, img2, data_range=255)
        ssim_value = ssim(img1, img2, multichannel=True, channel_axis=2, data_range=255)
        
        return {
            'psnr': round(psnr_value, 2),
            'ssim': round(ssim_value, 4)
        }
    else:
        # Calculate perceptual metrics when no ground truth
        # These indicate quality improvements over baseline
        
        # 1. Sharpness (Laplacian variance - higher is sharper)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
        laplacian = cv2.Laplacian(gray2, cv2.CV_64F)
        sharpness = laplacian.var()
        
        # 2. Edge strength
        edges = cv2.Canny(gray2, 100, 200)
        edge_density = (edges > 0).sum() / edges.size * 100
        
        # 3. Comparison with baseline (how much improvement)
        # SSIM against bicubic baseline (higher means more similar, we want some difference)
        baseline_ssim = ssim(img1, img2, multichannel=True, channel_axis=2, data_range=255)
        improvement = round((1 - baseline_ssim) * 100, 1)  # % different from baseline
        
        return {
            'sharpness': round(sharpness, 1),
            'edge_density': round(edge_density, 1),
            'improvement': improvement
        }


def apply_preprocessing(
    img: np.ndarray,
    denoise: bool = False,
    sharpen: bool = False
) -> np.ndarray:
    """
    Apply optional preprocessing to image.
    
    Args:
        img: Input image
        denoise: Apply denoising
        sharpen: Apply sharpening
        
    Returns:
        Preprocessed image
    """
    result = img.copy()
    
    if denoise:
        result = cv2.fastNlMeansDenoisingColored(result, None, 10, 10, 7, 21)
    
    if sharpen:
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        result = cv2.filter2D(result, -1, kernel)
    
    return result


def create_comparison_grid(
    images: Dict[str, np.ndarray],
    titles: Optional[Dict[str, str]] = None,
    metrics: Optional[Dict[str, Dict]] = None
) -> np.ndarray:
    """
    Create a comparison grid of images.
    
    Args:
        images: Dictionary of {name: image_array}
        titles: Optional custom titles
        metrics: Optional metrics to display
        
    Returns:
        Combined grid image
    """
    if not images:
        return None
    
    # Get all images as list
    img_list = list(images.values())
    names = list(images.keys())
    
    # Ensure all images are same size (use first image dimensions)
    target_h, target_w = img_list[0].shape[:2]
    resized = []
    for img in img_list:
        if img.shape[:2] != (target_h, target_w):
            img = cv2.resize(img, (target_w, target_h))
        resized.append(img)
    
    # Create grid (2x2 for 4 images, adjust as needed)
    n_images = len(resized)
    
    if n_images <= 2:
        grid = np.hstack(resized)
    elif n_images <= 4:
        row1 = np.hstack(resized[:2])
        row2 = np.hstack(resized[2:4]) if len(resized) > 2 else resized[2]
        if len(resized) == 3:
            # Pad with white
            row2 = np.hstack([row2, np.ones_like(resized[0]) * 255])
        grid = np.vstack([row1, row2])
    else:
        # More than 4, create multiple rows
        rows = []
        for i in range(0, n_images, 2):
            if i + 1 < n_images:
                rows.append(np.hstack(resized[i:i+2]))
            else:
                rows.append(np.hstack([resized[i], np.ones_like(resized[0]) * 255]))
        grid = np.vstack(rows)
    
    return grid


def save_image(img: np.ndarray, output_path: str):
    """Save image to file."""
    if img.shape[-1] == 3:  # RGB
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, img_bgr)
    else:
        cv2.imwrite(output_path, img)
