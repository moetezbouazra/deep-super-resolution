#!/bin/bash
# Quick setup script for Deep Super-Resolution project

set -e  # Exit on error

echo "=========================================="
echo "Deep Super-Resolution - Quick Setup"
echo "=========================================="
echo ""

# Check Python version
echo "📋 Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed!"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

PYTHON_VERSION=$(python3 --version)
echo "✓ Found: $PYTHON_VERSION"
echo ""

# Create virtual environment
echo "🔧 Creating virtual environment..."
if [ -d "venv" ]; then
    echo "⚠️  Virtual environment already exists. Skipping creation."
else
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi
echo ""

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
echo "✓ pip upgraded"
echo ""

# Install dependencies
echo "📦 Installing dependencies..."
echo "This may take a few minutes..."
pip install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✓ All dependencies installed successfully"
else
    echo "❌ Failed to install some dependencies"
    echo "You may need to install them manually"
fi
echo ""

# Run verification
echo "🔍 Running setup verification..."
python3 verify_setup.py

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Setup completed successfully!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo ""
    echo "1. Download pre-trained models (recommended):"
    echo "   python download_pretrained.py --list"
    echo "   python download_pretrained.py --model esrgan_x4"
    echo ""
    echo "2. Try inference with a test image:"
    echo "   python quick_demo.py --image your_image.jpg"
    echo ""
    echo "3. Or prepare your own dataset and train:"
    echo "   python prepare_dataset.py --input-dir /path/to/images"
    echo "   python training/train.py --config configs/srcnn.yaml"
    echo ""
    echo "To activate the environment in future sessions:"
    echo "   source venv/bin/activate"
    echo "=========================================="
else
    echo ""
    echo "⚠️  Setup completed with warnings"
    echo "Please check the errors above"
fi
