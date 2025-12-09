# Deep Super-Resolution

A comprehensive PyTorch implementation of state-of-the-art image super-resolution models for academic research and practical applications.

## 🎯 Project Overview

This project implements and compares three powerful super-resolution architectures:

- **SRCNN** (Dong et al., ECCV 2014): A pioneering CNN-based approach
- **ESRGAN** (Wang et al., ECCVW 2018): GAN-based method for perceptually superior results
- **SwinIR** (Liang et al., ICCVW 2021): Transformer-based architecture for state-of-the-art performance

### Key Features

✅ Multiple upscaling factors (×2, ×4, ×8)  
✅ Flexible degradation pipeline (blur, noise, compression)  
✅ Comprehensive evaluation metrics (PSNR, SSIM, LPIPS)  
✅ Production-ready inference with tiled processing  
✅ Modular architecture for easy extension  
✅ TensorBoard integration for experiment tracking  

## 📁 Project Structure

```
deep-super-resolution/
├── configs/              # Configuration files
│   ├── base_config.yaml
│   ├── srcnn.yaml
│   ├── esrgan.yaml
│   └── swinir.yaml
├── models/               # Model architectures
│   ├── __init__.py
│   ├── srcnn.py
│   ├── esrgan.py
│   └── swinir.py
├── utils/                # Utility modules
│   ├── __init__.py
│   ├── common.py         # Common utilities
│   ├── dataset.py        # Dataset loaders
│   ├── degradation.py    # Degradation functions
│   ├── losses.py         # Loss functions
│   └── metrics.py        # Evaluation metrics
├── training/             # Training scripts
│   ├── train.py          # Generic trainer
│   └── train_esrgan.py   # ESRGAN-specific trainer
├── inference/            # Inference scripts
│   ├── __init__.py
│   ├── inference.py      # Inference engine
│   └── evaluate.py       # Evaluation script
├── data/                 # Data directories
│   ├── train/
│   ├── val/
│   └── test/
├── checkpoints/          # Model checkpoints
├── results/              # Output results
├── logs/                 # Training logs
├── tests/                # Unit tests
├── requirements.txt      # Dependencies
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)
- 8GB+ GPU memory for training

### Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd deep-super-resolution
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### Dataset Preparation

1. **Organize your dataset:**
```
data/
├── train/  # High-resolution training images
├── val/    # High-resolution validation images
└── test/   # High-resolution test images
```

2. **Supported formats:** JPG, PNG, BMP, TIFF, WebP

3. **Recommended dataset structure:**
   - Training: 800+ high-quality images
   - Validation: 100+ images
   - Test: 100+ images

4. **Low-resolution images** are generated automatically during training using the degradation pipeline.

## 📚 Usage

### Training

#### Train SRCNN
```bash
python training/train.py --config configs/srcnn.yaml --gpu 0
```

#### Train ESRGAN
```bash
python training/train_esrgan.py --config configs/esrgan.yaml --gpu 0
```

#### Train SwinIR
```bash
python training/train.py --config configs/swinir.yaml --gpu 0
```

#### Resume Training
```bash
python training/train.py --config configs/srcnn.yaml --resume checkpoints/SRCNN/checkpoint_epoch_50.pth
```

### Inference

#### Single Image
```bash
python inference/inference.py \
  --config configs/srcnn.yaml \
  --checkpoint checkpoints/SRCNN/best_model.pth \
  --input path/to/image.jpg \
  --output path/to/output.jpg
```

#### Batch Processing
```bash
python inference/inference.py \
  --config configs/esrgan.yaml \
  --checkpoint checkpoints/ESRGAN/best_model.pth \
  --input path/to/input_folder/ \
  --output path/to/output_folder/
```

#### Large Images (Tiled Inference)
```bash
python inference/inference.py \
  --config configs/swinir.yaml \
  --checkpoint checkpoints/SwinIR/best_model.pth \
  --input large_image.jpg \
  --output large_image_SR.jpg \
  --tile-size 128 \
  --tile-overlap 32
```

### Evaluation

#### Evaluate on Test Set
```bash
python inference/evaluate.py \
  --config configs/srcnn.yaml \
  --checkpoint checkpoints/SRCNN/best_model.pth \
  --use-dataloader \
  --output-json results/srcnn_evaluation.json
```

#### Evaluate with Image Pairs
```bash
python inference/evaluate.py \
  --config configs/esrgan.yaml \
  --checkpoint checkpoints/ESRGAN/best_model.pth \
  --lr-dir data/test_lr/ \
  --hr-dir data/test_hr/ \
  --save-sr \
  --sr-dir results/esrgan_sr/
```

## ⚙️ Configuration

### Model Configuration

Edit the YAML files in `configs/` to customize:

- **Architecture parameters**: Number of layers, feature dimensions, etc.
- **Training settings**: Learning rate, batch size, epochs
- **Degradation pipeline**: Blur, noise, compression settings
- **Loss functions**: Weights and types
- **Evaluation metrics**: PSNR, SSIM, LPIPS

### Example Configuration (SRCNN)

```yaml
model:
  name: "SRCNN"
  scale_factor: 2
  architecture:
    num_channels: 3
    f1: 9
    f2: 1
    f3: 5
    n1: 64
    n2: 32

training:
  epochs: 100
  lr: 1.0e-4
  batch_size: 16
  
loss:
  type: "MSE"
```

## 📊 Models Comparison

| Model | Parameters | PSNR (×4) | Training Time | Inference Speed |
|-------|-----------|-----------|---------------|-----------------|
| SRCNN | ~57K | ~30 dB | Fast | Very Fast |
| ESRGAN | ~16.7M | ~28 dB* | Slow | Medium |
| SwinIR | ~11.9M | ~32 dB | Medium | Medium |

*ESRGAN optimizes for perceptual quality rather than PSNR

## 🔬 Implemented Features

### Models
- [x] SRCNN with customizable architecture
- [x] ESRGAN with RRDB blocks and RaGAN
- [x] SwinIR with Swin Transformer blocks
- [ ] Additional models (EDSR, RCAN, etc.) - TODO

### Data Processing
- [x] Gaussian blur degradation
- [x] Gaussian noise addition
- [x] JPEG compression simulation
- [x] Bicubic downsampling
- [x] Data augmentation (flip, rotation)

### Training
- [x] Generic trainer for pixel-based models
- [x] GAN trainer with two-stage training
- [x] Mixed precision training (AMP)
- [x] Gradient clipping
- [x] Learning rate scheduling
- [x] TensorBoard logging
- [ ] Weights & Biases integration - TODO

### Evaluation
- [x] PSNR (Peak Signal-to-Noise Ratio)
- [x] SSIM (Structural Similarity Index)
- [x] LPIPS (Learned Perceptual Image Patch Similarity)
- [x] Per-image metrics
- [x] JSON export of results

### Inference
- [x] Single image processing
- [x] Batch processing
- [x] Tiled inference for large images
- [x] Speed optimization
- [ ] ONNX export - TODO
- [ ] TensorRT optimization - TODO

## 🛠️ Development

### Code Organization

- **models/**: Self-contained model definitions
- **utils/**: Reusable utilities (datasets, losses, metrics)
- **training/**: Training loops and trainers
- **inference/**: Inference and evaluation scripts
- **configs/**: YAML configuration files

### Adding a New Model

1. Create model file in `models/your_model.py`
2. Implement model class with `forward()` method
3. Add `build_your_model()` function
4. Register in `models/__init__.py`
5. Create configuration file in `configs/`
6. (Optional) Create custom trainer if needed

### Running Tests

```bash
python -m pytest tests/
```

## 📈 Monitoring Training

View training progress in TensorBoard:

```bash
tensorboard --logdir logs/
```

Access at `http://localhost:6006`

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

This implementation is based on the following papers:

- SRCNN: [Image Super-Resolution Using Deep Convolutional Networks](https://arxiv.org/abs/1501.00092)
- ESRGAN: [ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks](https://arxiv.org/abs/1809.00219)
- SwinIR: [SwinIR: Image Restoration Using Swin Transformer](https://arxiv.org/abs/2108.10257)

## 📧 Contact

For questions or issues, please open an issue on GitHub.

## 🔮 Future Work

- [ ] Implement additional models (EDSR, RCAN, RealESRGAN)
- [ ] Add support for video super-resolution
- [ ] Implement model quantization
- [ ] Add model compression techniques
- [ ] Create web demo interface
- [ ] Add pre-trained model zoo
- [ ] Support for real-world degradation
- [ ] Implement progressive training
- [ ] Add adversarial robustness

---

**Happy Super-Resolving! 🚀**
