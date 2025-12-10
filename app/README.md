# 🎨 Super-Resolution Web Application

A professional, interactive web application showcasing three state-of-the-art super-resolution models: **SRCNN**, **ESRGAN**, and **SwinIR**.

## ✨ Features

### 🚀 Interactive Interface
- **Drag-and-drop file upload** for easy image input
- **Multiple model selection**: Choose between SRCNN, ESRGAN, SwinIR, or compare all
- **Flexible upscaling**: 2x, 4x, and 8x upscaling factors
- **Side-by-side comparison**: View results from all models simultaneously
- **Real-time metrics**: PSNR, SSIM, and inference time for each result

### 🎯 Advanced Features
- **Image preprocessing options**: Denoising and sharpening
- **Sample images**: 4 pre-loaded test images to try immediately
- **Zoom functionality**: Inspect fine details in results
- **Educational content**: Detailed explanations of metrics and models
- **Responsive design**: Works on desktop and mobile devices

### 🧠 Supported Models

| Model | Speed | Quality | Best For |
|-------|-------|---------|----------|
| **SRCNN** | ⚡⚡⚡ Very Fast | ⭐⭐⭐ Good | Quick processing, low resources |
| **ESRGAN** | ⚡⚡ Moderate | ⭐⭐⭐⭐⭐ Excellent | Natural images, photo-realistic |
| **SwinIR** | ⚡ Slow (CPU) | ⭐⭐⭐⭐⭐ Excellent | Fine details, text, textures |

## 📋 Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)
- Pre-trained model checkpoints (downloaded via `download_pretrained.py`)

## 🚀 Quick Start

### 1. Install Dependencies

From the project root directory:

```bash
# Activate your virtual environment
source venv/bin/activate

# Install web app dependencies
pip install -r app/requirements_app.txt
```

### 2. Download Pre-trained Models

If you haven't already downloaded the models:

```bash
# Download all models (recommended)
python download_pretrained.py --all

# Or download specific models
python download_pretrained.py --model esrgan_x4
python download_pretrained.py --model swinir_lightweight_x4
```

### 3. Launch the Web Application

```bash
# From the project root
cd app
python app.py
```

The application will start and display:
```
🚀 Starting Super-Resolution Web Application
======================================================================

📌 Features:
  ✓ Three state-of-the-art models (SRCNN, ESRGAN, SwinIR)
  ✓ Multiple upscaling factors (2x, 4x)
  ✓ Side-by-side comparison mode
  ✓ Quality metrics (PSNR, SSIM)
  ✓ Sample images included

⚠️  Note: Running on CPU (slower but works without GPU)

======================================================================

Running on local URL:  http://127.0.0.1:7860
```

### 4. Open in Browser

Navigate to: **http://127.0.0.1:7860**

## 📱 Usage Guide

### Single Model Mode

1. Click **"🚀 Single Model"** tab
2. Upload an image or select from samples
3. Choose your model (SRCNN, ESRGAN, or SwinIR)
4. Select upscaling factor (2x or 4x)
5. (Optional) Enable preprocessing options
6. Click **"✨ Enhance Image"**
7. View results with metrics and download if desired

### Comparison Mode

1. Click **"📊 Compare All Models"** tab
2. Upload an image
3. Select upscaling factor
4. Click **"🔬 Compare All Models"**
5. View a 2x2 grid showing:
   - Top-left: Bicubic baseline
   - Top-right: SRCNN result
   - Bottom-left: ESRGAN result
   - Bottom-right: SwinIR result

### Understanding Metrics

Click the **"📖 Understanding Metrics"** tab for detailed explanations of:
- **PSNR** (Peak Signal-to-Noise Ratio)
- **SSIM** (Structural Similarity Index)
- **Inference Time**
- Why different models produce different results

## 🎨 Sample Images

The app includes 4 sample images in `app/assets/samples/`:

1. **sample_landscape.jpg** - Landscape with gradients and shapes
2. **sample_text.jpg** - Text and sharp edges
3. **sample_pattern.jpg** - Patterns and textures
4. **sample_portrait.jpg** - Simple portrait illustration

## ⚙️ Configuration

### Change Server Settings

Edit `app.py` at the bottom:

```python
demo.launch(
    server_name="127.0.0.1",  # Change to "0.0.0.0" for network access
    server_port=7860,          # Change port if needed
    share=False,               # Set True for public Gradio link
    show_error=True
)
```

### Enable Public Access

For a temporary public URL (useful for demos):

```python
demo.launch(share=True)
```

This creates a 72-hour shareable link.

### Adjust Image Size Limit

In `utils/inference_utils.py`, modify `max_size`:

```python
def load_image(image_path_or_array, max_size: int = 512):
    # Increase to 1024 for larger images (slower)
    # Decrease to 256 for faster processing
```

## 🔧 Troubleshooting

### Models Not Loading

**Issue:** "Warning: Checkpoint not found"

**Solution:**
```bash
# Download missing models
python download_pretrained.py --list
python download_pretrained.py --model <model_name>
```

### Out of Memory Error

**Issue:** Process killed or memory error

**Solutions:**
1. Reduce `max_size` in `inference_utils.py`
2. Use only one model at a time (avoid "Compare All")
3. Close other applications to free memory
4. Use smaller upscaling factor (2x instead of 4x)

### Slow Processing

**Issue:** Inference takes very long

**Expected behavior:**
- SRCNN: ~1-3 seconds
- ESRGAN: ~5-15 seconds
- SwinIR: ~10-30 seconds (CPU)

**Tips:**
- Reduce input image size
- Use SRCNN for fastest results
- Consider GPU if available (requires torch with CUDA)

### Import Errors

**Issue:** "ModuleNotFoundError"

**Solution:**
```bash
# Ensure all dependencies installed
pip install -r app/requirements_app.txt

# Also ensure main dependencies installed
pip install -r requirements.txt
```

### Port Already in Use

**Issue:** "Address already in use"

**Solution:**
```bash
# Change port in app.py or kill process
lsof -ti:7860 | xargs kill -9
```

## 📊 Performance Notes

### CPU Performance (Expected)

| Model | Image Size | 2x Upscale | 4x Upscale |
|-------|------------|------------|------------|
| SRCNN | 128x128 | ~1s | ~2s |
| ESRGAN | 128x128 | ~6s | ~10s |
| SwinIR | 128x128 | ~12s | ~20s |

### GPU Performance (If Available)

10-50x faster depending on GPU. To use GPU:

1. Install PyTorch with CUDA:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

2. Modify `app.py`:
   ```python
   # Change device from 'cpu' to 'cuda'
   model_manager = ModelManager(device='cuda')
   ```

## 🎓 Educational Use

This application is perfect for:
- **Demonstrations**: Show how different SR models work
- **Research presentations**: Compare model architectures
- **Teaching**: Explain metrics and model differences
- **Portfolio projects**: Showcase ML/CV skills

## 📁 Project Structure

```
app/
├── app.py                      # Main Gradio application
├── requirements_app.txt        # Web app dependencies
├── README.md                   # This file
├── generate_samples.py         # Script to create sample images
├── utils/
│   ├── __init__.py
│   ├── model_loader.py        # Model management and loading
│   └── inference_utils.py     # Image processing and metrics
└── assets/
    └── samples/                # Sample images
        ├── sample_landscape.jpg
        ├── sample_text.jpg
        ├── sample_pattern.jpg
        └── sample_portrait.jpg
```

## 🔗 Integration with Main Project

This web app integrates with the main super-resolution project:

- **Models**: Uses models from `../models/` directory
- **Checkpoints**: Loads weights from `../checkpoints/pretrained/`
- **Shared code**: Can import training utilities if needed

## 🚀 Deployment Options

### Local Development
```bash
python app.py
# Access at http://127.0.0.1:7860
```

### Local Network Access
```python
# In app.py
demo.launch(server_name="0.0.0.0")
# Access from other devices: http://<your-ip>:7860
```

### Cloud Deployment

**Hugging Face Spaces** (Free):
1. Create account at huggingface.co
2. Create new Space (Gradio)
3. Upload app files
4. Set Python version and requirements

**Google Colab**:
1. Upload notebook with app.py
2. Run with `share=True`
3. Use provided public URL

## 📝 License

This application is part of the super-resolution project. See main project README for license information.

## 🤝 Contributing

Suggestions and improvements welcome! Areas for enhancement:
- Additional models (Real-ESRGAN, HAT, etc.)
- Batch processing
- Video super-resolution
- Advanced preprocessing options
- Export to different formats

## 📞 Support

For issues:
1. Check troubleshooting section
2. Verify all dependencies installed
3. Ensure models downloaded
4. Check console output for errors

## 🎯 Next Steps

After running the app:
1. Try all sample images
2. Upload your own images
3. Compare different models
4. Experiment with preprocessing
5. Read the metrics explanation
6. Share results from your project!

---

**Enjoy exploring super-resolution models! 🎨✨**
