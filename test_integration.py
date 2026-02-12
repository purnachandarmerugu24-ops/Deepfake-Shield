"""
Test script to verify the integrated system works
"""
import os
import sys

print("Testing Production Deepfake Detection System Integration")
print("="*70)

# Test 1: Import enhanced models
print("\n1. Testing enhanced model imports...")
try:
    from ml.torch_models_enhanced import EnhancedAudioCNN, EnhancedVideoCNNLSTM, MultimodalFusionNet
    print("✓ Enhanced models imported successfully")
except ImportError as e:
    print(f"✗ Enhanced models import failed: {e}")

# Test 2: Import lip-sync detector
print("\n2. Testing lip-sync detector import...")
try:
    from ml.lipsync_detector import LipSyncDetector
    print("✓ Lip-sync detector imported successfully")
    print("  Note: Requires MediaPipe to function")
except ImportError as e:
    print(f"✗ Lip-sync detector import failed: {e}")

# Test 3: Import production datasets
print("\n3. Testing production dataset loaders...")
try:
    from ml.datasets_production import DeepfakeVideoDataset, DeepfakeAudioDataset
    print("✓ Production datasets imported successfully")
except ImportError as e:
    print(f"✗ Production datasets import failed: {e}")

# Test 4: Import augmentation
print("\n4. Testing augmentation modules...")
try:
    from ml.augmentation import VideoAugmentation, AudioAugmentation
    print("✓ Augmentation modules imported successfully")
except ImportError as e:
    print(f"✗ Augmentation import failed: {e}")

# Test 5: Test FakeDetector initialization
print("\n5. Testing FakeDetector initialization...")
try:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from ml.model import FakeDetector
    
    detector = FakeDetector(use_enhanced=True)
    print("✓ FakeDetector initialized successfully")
    
    if detector.audio_model:
        print(f"  - Audio model: Loaded (type: {type(detector.audio_model).__name__})")
    else:
        print("  - Audio model: Not loaded (will use heuristics)")
    
    if detector.video_model:
        print(f"  - Video model: Loaded (type: {type(detector.video_model).__name__})")
    else:
        print("  - Video model: Not loaded (will use heuristics)")
    
    if detector.lipsync_detector:
        print("  - Lip-sync detector: Available")
    else:
        print("  - Lip-sync detector: Not available")
    
    if detector.fusion_model:
        print("  - Fusion model: Loaded")
    else:
        print("  - Fusion model: Not loaded (will use simple average)")
        
except Exception as e:
    print(f"✗ FakeDetector initialization failed: {e}")

# Test 6: Check for trained models
print("\n6. Checking for trained model files...")
models_dir = "models"
model_files = {
    "audio_enhanced.pth": "Enhanced audio model",
    "video_enhanced.pth": "Enhanced video model",
    "audio_final.pth": "Simple audio model",
    "video_final.pth": "Simple video model",
    "fusion.pth": "Fusion model"
}

for filename, description in model_files.items():
    path = os.path.join(models_dir, filename)
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"✓ {description}: Found ({size_mb:.1f} MB)")
    else:
        print(f"○ {description}: Not found (needs training)")

# Test 7: Test on dummy data if available
print("\n7. Testing inference on dummy data...")
dummy_video = "dummy_video_data/real/real_0.mp4"
if os.path.exists(dummy_video):
    try:
        from ml.model import FakeDetector
        detector = FakeDetector(use_enhanced=False)  # Use simple model for test
        
        print(f"  Testing on: {dummy_video}")
        score, stats = detector.predict_video(dummy_video)
        print(f"✓ Video inference successful: Score = {score:.4f}")
        print(f"  Model type: {stats.get('model_type', 'unknown')}")
    except Exception as e:
        print(f"✗ Inference test failed: {e}")
else:
    print(f"  Skipping (no dummy data at {dummy_video})")

print("\n" + "="*70)
print("System Check Complete!")
print("\nNext Steps:")
print("1. Train models using: python ml/train_production.py")
print("2. Copy trained models to models/ directory")
print("3. Restart web app to load new models")
print("4. Test multimodal API: /api/multimodal/<file_id>")
