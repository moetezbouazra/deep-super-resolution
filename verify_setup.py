"""
Quick start script for testing the project setup.

This script verifies that all dependencies are installed
and the project structure is correct.
"""

import sys
import os

def check_imports():
    """Check if all required packages are installed."""
    print("Checking dependencies...")
    
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'yaml': 'PyYAML',
        'tqdm': 'tqdm',
        'scipy': 'SciPy',
        'cv2': 'OpenCV'
    }
    
    missing = []
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT FOUND")
            missing.append(name)
    
    return missing


def check_structure():
    """Check if project structure is correct."""
    print("\nChecking project structure...")
    
    required_dirs = [
        'models',
        'utils',
        'training',
        'inference',
        'configs',
        'data',
        'checkpoints',
        'results',
        'logs'
    ]
    
    missing = []
    for dir_name in required_dirs:
        if os.path.isdir(dir_name):
            print(f"  ✓ {dir_name}/")
        else:
            print(f"  ✗ {dir_name}/ - NOT FOUND")
            missing.append(dir_name)
    
    return missing


def check_configs():
    """Check if configuration files exist."""
    print("\nChecking configuration files...")
    
    config_files = [
        'configs/base_config.yaml',
        'configs/srcnn.yaml',
        'configs/esrgan.yaml',
        'configs/swinir.yaml'
    ]
    
    missing = []
    for config in config_files:
        if os.path.isfile(config):
            print(f"  ✓ {config}")
        else:
            print(f"  ✗ {config} - NOT FOUND")
            missing.append(config)
    
    return missing


def test_imports():
    """Test importing project modules."""
    print("\nTesting project imports...")
    
    try:
        from models import build_model
        print("  ✓ models")
    except Exception as e:
        print(f"  ✗ models - {e}")
        return False
    
    try:
        from utils import load_config, create_dataloader
        print("  ✓ utils")
    except Exception as e:
        print(f"  ✗ utils - {e}")
        return False
    
    return True


def main():
    print("=" * 60)
    print("Deep Super-Resolution - Setup Verification")
    print("=" * 60)
    
    # Check dependencies
    missing_deps = check_imports()
    
    # Check structure
    missing_dirs = check_structure()
    
    # Check configs
    missing_configs = check_configs()
    
    # Test imports
    imports_ok = test_imports()
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    all_ok = True
    
    if missing_deps:
        print(f"\n⚠️  Missing dependencies: {', '.join(missing_deps)}")
        print("   Install with: pip install -r requirements.txt")
        all_ok = False
    else:
        print("\n✓ All dependencies installed")
    
    if missing_dirs:
        print(f"\n⚠️  Missing directories: {', '.join(missing_dirs)}")
        all_ok = False
    else:
        print("✓ Project structure correct")
    
    if missing_configs:
        print(f"\n⚠️  Missing configurations: {', '.join(missing_configs)}")
        all_ok = False
    else:
        print("✓ All configuration files present")
    
    if not imports_ok:
        print("\n⚠️  Project imports failed")
        all_ok = False
    else:
        print("✓ Project imports working")
    
    print()
    
    if all_ok:
        print("🎉 Setup verification passed! You're ready to start.")
        print("\nNext steps:")
        print("  1. Prepare your dataset: python prepare_dataset.py --input-dir <your_images>")
        print("  2. Start training: python training/train.py --config configs/srcnn.yaml")
        print("  3. Run inference: python inference/inference.py --config configs/srcnn.yaml --checkpoint <path> --input <image>")
    else:
        print("⚠️  Setup verification failed. Please fix the issues above.")
        return 1
    
    print("=" * 60)
    return 0


if __name__ == '__main__':
    sys.exit(main())
