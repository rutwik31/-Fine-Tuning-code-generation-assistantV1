"""
Setup script to verify installation and environment
"""
import sys
import subprocess
import importlib

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("   ❌ Python 3.8+ required")
        return False
    print("   ✅ Python version OK")
    return True

def check_packages():
    """Check if required packages are installed"""
    print("\n📦 Checking required packages...")
    
    required = [
        'torch',
        'transformers',
        'datasets',
        'peft',
        'accelerate',
        'bitsandbytes',
    ]
    
    missing = []
    for package in required:
        try:
            importlib.import_module(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} - NOT INSTALLED")
            missing.append(package)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        return False
    
    print("   ✅ All packages installed")
    return True

def check_cuda():
    """Check CUDA availability"""
    print("\n🖥️  Checking CUDA...")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✅ CUDA available")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("   ⚠️  CUDA not available - will use CPU (slow)")
            print("   Consider using Google Colab for GPU access")
            return False
    except:
        print("   ❌ Cannot check CUDA")
        return False

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    import os
    dirs = ['data', 'output', 'output/logs']
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"   ✅ {d}/")
    
    return True

def test_model_access():
    """Test if we can access HuggingFace models"""
    print("\n🌐 Testing HuggingFace access...")
    
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        print("   ✅ HuggingFace access OK")
        return True
    except Exception as e:
        print(f"   ⚠️  Issue with HuggingFace: {e}")
        print("   This might work fine, or you may need HF_TOKEN")
        return True

def main():
    """Run all checks"""
    print("=" * 60)
    print("🔍 VERIFYING PROJECT SETUP")
    print("=" * 60)
    
    checks = [
        check_python_version(),
        check_packages(),
        check_cuda(),
        create_directories(),
        test_model_access(),
    ]
    
    print("\n" + "=" * 60)
    if all(checks[:2]):  # Python and packages are critical
        print("✅ SETUP COMPLETE!")
        print("=" * 60)
        print("\n📝 Next steps:")
        print("   1. Run: python data_preparation.py")
        print("   2. Run: python train.py")
        print("   3. Run: python inference.py")
        print("\n💡 Tip: Check README.md for detailed instructions")
    else:
        print("❌ SETUP INCOMPLETE")
        print("=" * 60)
        print("\nPlease fix the issues above and run this script again.")
    
    print()

if __name__ == "__main__":
    main()
