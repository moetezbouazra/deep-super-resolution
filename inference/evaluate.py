"""
Evaluation script for super-resolution models.

Evaluates models on test datasets using PSNR, SSIM, and LPIPS metrics.
"""

import os
import sys
import argparse
import torch
from pathlib import Path
from tqdm import tqdm
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from utils import load_config, load_checkpoint, create_dataloader
from utils.metrics import MetricCalculator
from inference import SRInference


class ModelEvaluator:
    """
    Evaluator for super-resolution models.
    
    Args:
        model (nn.Module): Model to evaluate
        device (torch.device): Device to run evaluation on
        metrics (list): List of metrics to calculate
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        metrics: list = ['psnr', 'ssim', 'lpips']
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.metric_calculator = MetricCalculator(metrics=metrics)
    
    @torch.no_grad()
    def evaluate_dataset(self, dataloader) -> dict:
        """
        Evaluate model on a dataset.
        
        Args:
            dataloader: DataLoader for evaluation
            
        Returns:
            dict: Average metrics across dataset
        """
        # TODO: Implement dataset evaluation
        # 1. Iterate through dataloader
        # 2. Run inference on each batch
        # 3. Calculate metrics
        # 4. Aggregate results
        
        metrics_sum = {metric: 0.0 for metric in self.metric_calculator.metrics}
        num_samples = 0
        
        for lr_imgs, hr_imgs in tqdm(dataloader, desc='Evaluating'):
            lr_imgs = lr_imgs.to(self.device)
            hr_imgs = hr_imgs.to(self.device)
            
            # Inference
            sr_imgs = self.model(lr_imgs)
            
            # Calculate metrics for each image
            for i in range(sr_imgs.size(0)):
                metrics = self.metric_calculator.calculate(sr_imgs[i], hr_imgs[i])
                for key, value in metrics.items():
                    metrics_sum[key] += value
                num_samples += 1
        
        # Average metrics
        avg_metrics = {key: value / num_samples for key, value in metrics_sum.items()}
        
        return avg_metrics
    
    @torch.no_grad()
    def evaluate_images(
        self,
        lr_dir: str,
        hr_dir: str,
        save_sr: bool = False,
        sr_dir: str = None
    ) -> dict:
        """
        Evaluate model on image pairs.
        
        Args:
            lr_dir (str): Directory with low-resolution images
            hr_dir (str): Directory with high-resolution images
            save_sr (bool): Whether to save SR images
            sr_dir (str): Directory to save SR images
            
        Returns:
            dict: Evaluation results
        """
        # TODO: Implement image pair evaluation
        lr_path = Path(lr_dir)
        hr_path = Path(hr_dir)
        
        # Find matching image pairs
        lr_images = sorted(lr_path.glob('*.*'))
        
        metrics_sum = {metric: 0.0 for metric in self.metric_calculator.metrics}
        num_samples = 0
        
        results_per_image = {}
        
        for lr_file in tqdm(lr_images, desc='Evaluating images'):
            # Find corresponding HR image
            hr_file = hr_path / lr_file.name
            
            if not hr_file.exists():
                print(f"Warning: No HR image found for {lr_file.name}")
                continue
            
            # Load images
            from inference import SRInference
            inference = SRInference(self.model, self.device, scale_factor=4)
            lr_img = inference.load_image(str(lr_file))
            hr_img = inference.load_image(str(hr_file))
            
            # Run inference
            sr_img = self.model(lr_img.to(self.device))
            
            # Save SR image if requested
            if save_sr and sr_dir:
                os.makedirs(sr_dir, exist_ok=True)
                sr_save_path = os.path.join(sr_dir, lr_file.name)
                inference.save_image(sr_img, sr_save_path)
            
            # Calculate metrics
            metrics = self.metric_calculator.calculate(sr_img[0], hr_img[0].to(self.device))
            
            results_per_image[lr_file.name] = metrics
            
            for key, value in metrics.items():
                metrics_sum[key] += value
            num_samples += 1
        
        # Average metrics
        avg_metrics = {key: value / num_samples for key, value in metrics_sum.items()}
        
        return {
            'average': avg_metrics,
            'per_image': results_per_image,
            'num_images': num_samples
        }


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate super-resolution model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--lr-dir', type=str, help='Directory with LR images')
    parser.add_argument('--hr-dir', type=str, help='Directory with HR images')
    parser.add_argument('--use-dataloader', action='store_true', help='Use dataloader from config')
    parser.add_argument('--save-sr', action='store_true', help='Save SR images')
    parser.add_argument('--sr-dir', type=str, default='results/sr_images', help='Directory to save SR images')
    parser.add_argument('--output-json', type=str, default='results/evaluation.json', help='Output JSON file')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use')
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
    
    # Create evaluator
    eval_cfg = config.get('evaluation', {})
    metrics = eval_cfg.get('metrics', ['psnr', 'ssim', 'lpips'])
    evaluator = ModelEvaluator(model, device, metrics=metrics)
    
    # Evaluate
    if args.use_dataloader:
        # Use dataloader from config
        print("Creating test dataloader...")
        test_loader = create_dataloader(config, mode='test')
        
        print("Evaluating on test dataset...")
        results = evaluator.evaluate_dataset(test_loader)
        
        results_dict = {
            'average': results,
            'num_images': len(test_loader.dataset)
        }
    else:
        # Use image directories
        if not args.lr_dir or not args.hr_dir:
            print("Error: --lr-dir and --hr-dir required when not using dataloader")
            return
        
        print(f"Evaluating images from {args.lr_dir}...")
        results_dict = evaluator.evaluate_images(
            args.lr_dir,
            args.hr_dir,
            save_sr=args.save_sr,
            sr_dir=args.sr_dir
        )
    
    # Print results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Number of images: {results_dict['num_images']}")
    print("\nAverage Metrics:")
    for metric, value in results_dict['average'].items():
        print(f"  {metric.upper()}: {value:.4f}")
    print("=" * 50)
    
    # Save results to JSON
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"\nResults saved to {args.output_json}")


if __name__ == '__main__':
    main()
