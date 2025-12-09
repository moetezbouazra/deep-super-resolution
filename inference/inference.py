"""
Inference script for super-resolution models.

Supports:
- Single image inference
- Batch processing
- Tiled inference for large images
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import time

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from utils import load_config, load_checkpoint, tensor_to_numpy
from utils.metrics import MetricCalculator


class SRInference:
    """
    Super-resolution inference wrapper.
    
    Args:
        model (nn.Module): Trained SR model
        device (torch.device): Device to run inference on
        scale_factor (int): Upscaling factor
        tile_size (int, optional): Size of tiles for tiled inference (None = no tiling)
        tile_overlap (int): Overlap between tiles
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        scale_factor: int = 4,
        tile_size: int = None,
        tile_overlap: int = 32
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.scale_factor = scale_factor
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
    
    def load_image(self, image_path: str) -> torch.Tensor:
        """
        Load image from file.
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            torch.Tensor: Image tensor (1, C, H, W) in range [0, 1]
        """
        # TODO: Implement image loading
        # 1. Load with PIL
        # 2. Convert to RGB
        # 3. Convert to tensor
        # 4. Normalize to [0, 1]
        
        img = Image.open(image_path).convert('RGB')
        img = np.array(img).astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        
        return img
    
    def save_image(self, tensor: torch.Tensor, save_path: str):
        """
        Save tensor as image.
        
        Args:
            tensor (torch.Tensor): Image tensor (C, H, W) or (1, C, H, W)
            save_path (str): Path to save image
        """
        # TODO: Implement image saving
        if tensor.dim() == 4:
            tensor = tensor.squeeze(0)
        
        # Convert to numpy
        img = tensor_to_numpy(tensor)
        img = (img * 255.0).astype(np.uint8)
        
        # Save
        img_pil = Image.fromarray(img)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img_pil.save(save_path)
    
    @torch.no_grad()
    def inference_single(self, lr_img: torch.Tensor) -> torch.Tensor:
        """
        Perform inference on a single image without tiling.
        
        Args:
            lr_img (torch.Tensor): Low-resolution image (1, C, H, W)
            
        Returns:
            torch.Tensor: Super-resolved image (1, C, H*scale, W*scale)
        """
        lr_img = lr_img.to(self.device)
        sr_img = self.model(lr_img)
        return sr_img
    
    @torch.no_grad()
    def inference_tiled(self, lr_img: torch.Tensor) -> torch.Tensor:
        """
        Perform tiled inference for large images.
        
        Splits image into overlapping tiles, processes each tile,
        and merges results to avoid memory issues.
        
        Args:
            lr_img (torch.Tensor): Low-resolution image (1, C, H, W)
            
        Returns:
            torch.Tensor: Super-resolved image (1, C, H*scale, W*scale)
        """
        # TODO: Implement tiled inference
        # 1. Split image into tiles with overlap
        # 2. Process each tile
        # 3. Merge tiles with proper blending
        
        B, C, H, W = lr_img.shape
        tile_size = self.tile_size
        overlap = self.tile_overlap
        
        # Calculate output size
        output_H = H * self.scale_factor
        output_W = W * self.scale_factor
        output_tile_size = tile_size * self.scale_factor
        output_overlap = overlap * self.scale_factor
        
        # Initialize output
        sr_img = torch.zeros(B, C, output_H, output_W, device=self.device)
        weight_map = torch.zeros(B, 1, output_H, output_W, device=self.device)
        
        # Process tiles
        stride = tile_size - overlap
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                # Extract tile
                y_end = min(y + tile_size, H)
                x_end = min(x + tile_size, W)
                
                tile = lr_img[:, :, y:y_end, x:x_end]
                
                # Pad if necessary
                if tile.shape[2] < tile_size or tile.shape[3] < tile_size:
                    tile = F.pad(
                        tile,
                        (0, tile_size - tile.shape[3], 0, tile_size - tile.shape[2]),
                        mode='reflect'
                    )
                
                # Process tile
                sr_tile = self.model(tile.to(self.device))
                
                # Crop to actual size
                actual_h = (y_end - y) * self.scale_factor
                actual_w = (x_end - x) * self.scale_factor
                sr_tile = sr_tile[:, :, :actual_h, :actual_w]
                
                # Calculate output position
                out_y = y * self.scale_factor
                out_x = x * self.scale_factor
                
                # Add to output with blending weights
                sr_img[:, :, out_y:out_y + actual_h, out_x:out_x + actual_w] += sr_tile
                weight_map[:, :, out_y:out_y + actual_h, out_x:out_x + actual_w] += 1
        
        # Normalize by weight map
        sr_img = sr_img / weight_map
        
        return sr_img
    
    def __call__(self, lr_img: torch.Tensor) -> torch.Tensor:
        """
        Perform inference (automatically selects tiled or non-tiled).
        
        Args:
            lr_img (torch.Tensor): Low-resolution image
            
        Returns:
            torch.Tensor: Super-resolved image
        """
        if self.tile_size is None:
            return self.inference_single(lr_img)
        else:
            return self.inference_tiled(lr_img)
    
    def process_image(
        self,
        input_path: str,
        output_path: str,
        measure_time: bool = False
    ) -> dict:
        """
        Process a single image file.
        
        Args:
            input_path (str): Path to input image
            output_path (str): Path to save output image
            measure_time (bool): Whether to measure inference time
            
        Returns:
            dict: Results including path and optional timing info
        """
        # Load image
        lr_img = self.load_image(input_path)
        
        # Inference
        if measure_time:
            start_time = time.time()
        
        sr_img = self(lr_img)
        
        if measure_time:
            inference_time = time.time() - start_time
        
        # Save result
        self.save_image(sr_img, output_path)
        
        result = {'input': input_path, 'output': output_path}
        if measure_time:
            result['time'] = inference_time
        
        return result
    
    def process_folder(
        self,
        input_dir: str,
        output_dir: str,
        extensions: list = ['.jpg', '.jpeg', '.png', '.bmp']
    ):
        """
        Process all images in a folder.
        
        Args:
            input_dir (str): Input directory
            output_dir (str): Output directory
            extensions (list): List of valid image extensions
        """
        # TODO: Implement batch folder processing
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all images
        image_files = []
        for ext in extensions:
            image_files.extend(input_path.glob(f'*{ext}'))
            image_files.extend(input_path.glob(f'*{ext.upper()}'))
        
        print(f"Found {len(image_files)} images to process")
        
        # Process each image
        for img_file in tqdm(image_files, desc='Processing images'):
            output_file = output_path / f"{img_file.stem}_SR{img_file.suffix}"
            self.process_image(str(img_file), str(output_file))


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Super-resolution inference')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, required=True, help='Output image or directory')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
    parser.add_argument('--tile-size', type=int, default=None, help='Tile size for large images')
    parser.add_argument('--tile-overlap', type=int, default=32, help='Overlap between tiles')
    args = parser.parse_args()
    
    # Load configuration
    print("Loading configuration...")
    config = load_config(args.config)
    
    # Setup device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build model
    print("Building model...")
    model = build_model(config)
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    load_checkpoint(args.checkpoint, model)
    
    # Create inference wrapper
    scale_factor = config.get('model', {}).get('scale_factor', 4)
    sr_inference = SRInference(
        model=model,
        device=device,
        scale_factor=scale_factor,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap
    )
    
    # Process input
    if os.path.isfile(args.input):
        # Single image
        print(f"Processing single image: {args.input}")
        result = sr_inference.process_image(args.input, args.output, measure_time=True)
        print(f"Saved to: {result['output']}")
        if 'time' in result:
            print(f"Inference time: {result['time']:.3f}s")
    elif os.path.isdir(args.input):
        # Directory
        print(f"Processing directory: {args.input}")
        sr_inference.process_folder(args.input, args.output)
        print(f"Results saved to: {args.output}")
    else:
        print(f"Error: {args.input} is neither a file nor a directory")


if __name__ == '__main__':
    main()
