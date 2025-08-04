#!/usr/bin/env python3
"""
Installation script for the Emotion Classifier application.
This script sets up the environment and downloads necessary models.
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    
    directories = [
        "models",
        "data",
        "output",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"   ✅ Created {directory}/")

def download_models():
    """Download pre-trained models."""
    print("🤖 Downloading models...")
    
    # This would download actual models in a real implementation
    # For now, we'll create placeholder files
    model_files = [
        "models/confidence_model.pkl",
        "models/confidence_scaler.pkl"
    ]
    
    for model_file in model_files:
        if not os.path.exists(model_file):
            # Create placeholder file
            with open(model_file, 'w') as f:
                f.write("# Placeholder model file\n")
            print(f"   ✅ Created {model_file}")

def check_system_requirements():
    """Check system requirements."""
    print("🔍 Checking system requirements...")
    
    # Check available memory
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        print(f"   Memory: {memory_gb:.1f} GB")
        
        if memory_gb < 4:
            print("   ⚠️  Warning: Less than 4GB RAM detected")
        else:
            print("   ✅ Sufficient memory available")
    except ImportError:
        print("   ℹ️  psutil not available, skipping memory check")
    
    # Check for GPU
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✅ GPU available: {torch.cuda.get_device_name(0)}")
        else:
            print("   ℹ️  No GPU detected, will use CPU")
    except ImportError:
        print("   ℹ️  PyTorch not available, skipping GPU check")

def test_installation():
    """Test the installation."""
    print("🧪 Testing installation...")
    
    try:
        # Test imports
        import cv2
        import numpy as np
        import librosa
        import mediapipe
        import deepface
        
        print("   ✅ All core libraries imported successfully")
        
        # Test basic functionality
        from video_analyzer import VideoAnalyzer
        from audio_analyzer import AudioAnalyzer
        from confidence_assessor import ConfidenceAssessor
        
        print("   ✅ All modules imported successfully")
        
        # Test initialization
        video_analyzer = VideoAnalyzer()
        audio_analyzer = AudioAnalyzer()
        confidence_assessor = ConfidenceAssessor()
        
        print("   ✅ All components initialized successfully")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Installation test failed: {e}")
        return False

def create_sample_script():
    """Create a sample usage script."""
    print("📝 Creating sample script...")
    
    sample_script = '''#!/usr/bin/env python3
"""
Sample usage of the Emotion Classifier.
"""

from main import EmotionClassifier

def main():
    # Initialize the classifier
    classifier = EmotionClassifier()
    
    # Example: Analyze a video file
    # report = classifier.analyze_video_file("path/to/your/video.mp4")
    # classifier.print_report(report)
    
    # Example: Live analysis
    # report = classifier.analyze_live_video(camera_index=0, duration=30)
    # classifier.print_report(report)
    
    print("🎭 Emotion Classifier is ready to use!")
    print("📖 Check the README.md for usage examples.")

if __name__ == "__main__":
    main()
'''
    
    with open("sample_usage.py", "w") as f:
        f.write(sample_script)
    
    print("   ✅ Created sample_usage.py")

def main():
    """Main installation function."""
    print("🎭 Emotion Classifier Installation")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check system requirements
    check_system_requirements()
    
    # Install dependencies
    if not install_dependencies():
        return False
    
    # Create directories
    create_directories()
    
    # Download models
    download_models()
    
    # Test installation
    if not test_installation():
        return False
    
    # Create sample script
    create_sample_script()
    
    print("\n🎉 Installation completed successfully!")
    print("\n📋 Next steps:")
    print("   1. Run 'python demo.py' to see the demo")
    print("   2. Run 'streamlit run app.py' for the web interface")
    print("   3. Run 'python test_emotion_classifier.py' to run tests")
    print("   4. Check README.md for detailed usage instructions")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 