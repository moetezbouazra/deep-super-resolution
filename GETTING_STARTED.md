# Getting Started Guide

Welcome to the Deep Super-Resolution project! This guide will help you get up and running quickly.

## Quick Start (5 minutes)

### 1. Installation

```bash
# Clone or navigate to the project
cd deep-super-resolution

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Setup

```bash
python verify_setup.py
```

This will check that all dependencies are installed and the project structure is correct.

### 3. Test Models

```bash
python test_models_quick.py
```

This runs a quick test to ensure all model architectures work correctly.

## Preparing Your Data

### Option 1: Use Your Own Images

```bash
# Organize your high-resolution images in a folder
# Then split into train/val/test sets:

python prepare_dataset.py --input-dir /path/to/your/images
```

This will create the following structure:
```
data/
├── train/  (80% of images)
├── val/    (10% of images)
└── test/   (10% of images)
```

### Option 2: Download Public Datasets

Popular datasets for super-resolution:

1. **DIV2K** (recommended for beginners)
   - 800 training images, 100 validation images
   - Download from: https://data.vision.ee.ethz.ch/cvl/DIV2K/

2. **Flickr2K**
   - 2650 high-quality images
   - Download from: https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar

3. **Set5, Set14, BSD100** (for testing)
   - Small benchmark datasets
   - Available in many SR repositories

After downloading, place HR images in `data/train/`, `data/val/`, and `data/test/`.

## Training Your First Model

### Start with SRCNN (Fastest)

```bash
# Train SRCNN with default settings
python training/train.py --config configs/srcnn.yaml --gpu 0

# Monitor training with TensorBoard
tensorboard --logdir logs/
```

Training SRCNN typically takes 1-2 hours on a modern GPU.

### Try ESRGAN (Best Visual Quality)

```bash
python training/train_esrgan.py --config configs/esrgan.yaml --gpu 0
```

ESRGAN training is slower (6-12 hours) but produces better visual results.

### Advanced: SwinIR (Best PSNR)

```bash
python training/train.py --config configs/swinir.yaml --gpu 0
```

SwinIR achieves state-of-the-art PSNR but requires more memory and time.

## Running Inference

### Single Image

```bash
python inference/inference.py \
  --config configs/srcnn.yaml \
  --checkpoint checkpoints/SRCNN/best_model.pth \
  --input test_image.jpg \
  --output test_image_SR.jpg
```

### Batch Processing

```bash
python inference/inference.py \
  --config configs/srcnn.yaml \
  --checkpoint checkpoints/SRCNN/best_model.pth \
  --input input_folder/ \
  --output output_folder/
```

### Large Images (Use Tiling)

For images larger than 2K resolution:

```bash
python inference/inference.py \
  --config configs/swinir.yaml \
  --checkpoint checkpoints/SwinIR/best_model.pth \
  --input large_image.jpg \
  --output large_image_SR.jpg \
  --tile-size 128 \
  --tile-overlap 32
```

## Evaluating Models

### On Test Set

```bash
python inference/evaluate.py \
  --config configs/srcnn.yaml \
  --checkpoint checkpoints/SRCNN/best_model.pth \
  --use-dataloader \
  --output-json results/evaluation.json
```

### On Custom Images

```bash
python inference/evaluate.py \
  --config configs/srcnn.yaml \
  --checkpoint checkpoints/SRCNN/best_model.pth \
  --lr-dir data/test_lr/ \
  --hr-dir data/test_hr/ \
  --save-sr \
  --sr-dir results/sr_images/
```

## Customizing Training

### Modify Hyperparameters

Edit the YAML config files in `configs/`:

```yaml
# configs/srcnn.yaml

training:
  epochs: 200        # Increase for better results
  lr: 5.0e-5        # Lower learning rate
  batch_size: 32    # Larger batch if you have memory

degradation:
  blur:
    enabled: true
    sigma: 2.0      # More blur
  noise:
    enabled: true
    sigma: 15       # More noise
```

### Change Scale Factor

```yaml
model:
  scale_factor: 8   # Change from 2/4 to 8x upscaling
```

### Adjust Loss Functions

For ESRGAN:
```yaml
loss:
  perceptual:
    weight: 2.0     # Increase perceptual loss weight
  adversarial:
    weight: 0.01    # Adjust GAN loss weight
```

## Tips for Better Results

### 1. Data Quality
- Use high-quality, sharp images (avoid blurry or compressed images)
- Ensure variety in content (textures, objects, scenes)
- Minimum 500+ training images recommended

### 2. Training
- Start with SRCNN to verify pipeline works
- Use smaller scale factors (2x, 4x) before trying 8x
- Monitor validation metrics - stop if overfitting occurs
- Save checkpoints frequently

### 3. Inference
- Use appropriate scale factor (don't go too high)
- Enable tiling for large images to avoid OOM errors
- Compare multiple models to find best for your use case

### 4. GPU Memory
If you run out of memory:
- Reduce batch size in config
- Use smaller hr_size for patches
- Enable gradient checkpointing (for SwinIR)
- Use mixed precision training (`use_amp: true`)

## Common Issues

### "CUDA out of memory"
```yaml
# Reduce these in your config:
data:
  batch_size: 4      # Reduce from 16
  hr_size: 64        # Reduce from 128
```

### "No images found in data/train"
Make sure you've run `prepare_dataset.py` or manually placed images in the data folders.

### "Checkpoint not found"
Ensure you've completed training and the checkpoint file exists in `checkpoints/<MODEL_NAME>/`.

### Slow training
- Verify GPU is being used (check with `nvidia-smi`)
- Reduce model size (fewer blocks/layers)
- Use mixed precision training
- Ensure data is on SSD, not HDD

## Next Steps

1. **Experiment with configurations**
   - Try different scale factors
   - Adjust degradation settings
   - Tune loss function weights

2. **Compare models**
   - Train all three models
   - Evaluate on same test set
   - Compare PSNR vs visual quality

3. **Optimize for your use case**
   - Real photos? → ESRGAN
   - Medical/scientific? → SwinIR (high PSNR)
   - Fast inference? → SRCNN

4. **Advanced topics**
   - Implement custom models
   - Add new loss functions
   - Experiment with data augmentation
   - Try ensemble methods

## Resources

- **Papers**: See README.md for links to original papers
- **Datasets**: DIV2K, Flickr2K, COCO
- **Pretrained Models**: Coming soon!
- **Benchmarks**: Set5, Set14, BSD100, Urban100

## Getting Help

- Check the README.md for detailed documentation
- Review the code comments (TODO markers indicate extension points)
- Test with `verify_setup.py` if something isn't working
- Run unit tests: `pytest tests/`

Happy super-resolving! 🚀
