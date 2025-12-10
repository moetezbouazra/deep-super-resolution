#!/bin/bash
# Quick launch script for the Super-Resolution Web App

echo "🚀 Launching Super-Resolution Web Application..."
echo ""

# Activate virtual environment
source ../venv/bin/activate

# Check if models are downloaded
if [ ! -f "../checkpoints/pretrained/ESRGAN_x4.pth" ]; then
    echo "⚠️  Pre-trained models not found!"
    echo "📥 Downloading ESRGAN model..."
    python ../download_pretrained.py --model esrgan_x4
fi

# Launch app
python app.py
