
from typing import Dict, Any, Tuple, Optional
import os
import torch
import numpy as np
import cv2
import librosa
from analysis import analyze_audio_full, analyze_video_full
from .onnx_infer import load_onnx, run_onnx

# Try to import enhanced models, fallback to simple models
try:
    from .torch_models_enhanced import EnhancedAudioCNN, EnhancedVideoCNNLSTM, MultimodalFusionNet
    ENHANCED_MODELS_AVAILABLE = True
except ImportError:
    ENHANCED_MODELS_AVAILABLE = False
    print("Enhanced models not available, using simple models")

from .torch_models import AudioCNN, VideoCNNLSTM

# Try to import lip-sync detector
try:
    from .lipsync_detector import LipSyncDetector
    LIPSYNC_AVAILABLE = True
except ImportError:
    LIPSYNC_AVAILABLE = False
    print("Lip-sync detector not available")

# Helper functions for preprocessing
def preprocess_audio(path, n_mfcc=40, max_len=200):
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        if mfcc.shape[1] < max_len:
            pad = max_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0,0),(0,pad)), mode="edge")
        else:
            mfcc = mfcc[:, :max_len]
        return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0)
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def preprocess_video_simple(path, frames=32, size=128):
    """Process video for simple grayscale model"""
    try:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0: total = frames
        idxs = np.linspace(0, max(total-1,0), frames).astype(np.int32)
        seq = []
        cur = 0
        i = 0
        while cap.isOpened() and i < frames:
            ret, frame = cap.read()
            if not ret: break
            if cur == idxs[i]:
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                g = cv2.resize(g, (size, size))
                g = g.astype(np.float32) / 255.0
                seq.append(g)
                i += 1
            cur += 1
        cap.release()
        if len(seq) < frames:
            while len(seq) < frames:
                seq.append(seq[-1] if len(seq)>0 else np.zeros((size,size), dtype=np.float32))
        x = np.stack(seq, axis=0)
        return torch.tensor(x, dtype=torch.float32).unsqueeze(1).unsqueeze(0)
    except Exception as e:
        print(f"Error processing video: {e}")
        return None

def preprocess_video_rgb(path, frames=16, size=224):
    """Process video for enhanced RGB model (ResNet)"""
    try:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0: total = frames
        idxs = np.linspace(0, max(total-1,0), frames).astype(np.int32)
        seq = []
        cur = 0
        i = 0
        while cap.isOpened() and i < frames:
            ret, frame = cap.read()
            if not ret: break
            if cur == idxs[i]:
                # RGB for ResNet
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (size, size))
                frame = frame.astype(np.float32) / 255.0
                seq.append(frame)
                i += 1
            cur += 1
        cap.release()
        if len(seq) < frames:
            while len(seq) < frames:
                seq.append(seq[-1] if len(seq)>0 else np.zeros((size,size,3), dtype=np.float32))
        x = np.stack(seq, axis=0)
        # (T, H, W, C) -> (T, C, H, W)
        x = np.transpose(x, (0, 3, 1, 2))
        return torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # Add batch dim
    except Exception as e:
        print(f"Error processing video (RGB): {e}")
        return None

class FakeDetector:
    def __init__(self, use_enhanced=True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_enhanced = use_enhanced and ENHANCED_MODELS_AVAILABLE
        
        self.audio_model = None
        self.video_model = None
        self.fusion_model = None
        self.lipsync_detector = None
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # Load enhanced models if available
        if self.use_enhanced:
            print("Loading enhanced models...")
            
            # Audio model
            audio_enhanced_path = os.path.join(base_dir, "models", "audio_enhanced.pth")
            if os.path.exists(audio_enhanced_path):
                try:
                    self.audio_model = EnhancedAudioCNN().to(self.device)
                    state = torch.load(audio_enhanced_path, map_location=self.device)
                    self.audio_model.load_state_dict(state)
                    self.audio_model.eval()
                    print(f"Loaded enhanced audio model from {audio_enhanced_path}")
                except Exception as e:
                    print(f"Failed to load enhanced audio model: {e}")
                    self.audio_model = None
            
            # Video model
            video_enhanced_path = os.path.join(base_dir, "models", "video_enhanced.pth")
            if os.path.exists(video_enhanced_path):
                try:
                    self.video_model = EnhancedVideoCNNLSTM(pretrained=False).to(self.device)
                    state = torch.load(video_enhanced_path, map_location=self.device)
                    self.video_model.load_state_dict(state)
                    self.video_model.eval()
                    print(f"Loaded enhanced video model from {video_enhanced_path}")
                except Exception as e:
                    print(f"Failed to load enhanced video model: {e}")
                    self.video_model = None
            
            # Fusion model
            fusion_path = os.path.join(base_dir, "models", "fusion.pth")
            if os.path.exists(fusion_path):
                try:
                    self.fusion_model = MultimodalFusionNet().to(self.device)
                    state = torch.load(fusion_path, map_location=self.device)
                    self.fusion_model.load_state_dict(state)
                    self.fusion_model.eval()
                    print(f"Loaded fusion model from {fusion_path}")
                except Exception as e:
                    print(f"Failed to load fusion model: {e}")
        
        # Fallback to simple models
        if self.audio_model is None:
            audio_path = os.path.join(base_dir, "models", "audio_final.pth")
            if os.path.exists(audio_path):
                try:
                    self.audio_model = AudioCNN().to(self.device)
                    state = torch.load(audio_path, map_location=self.device)
                    self.audio_model.load_state_dict(state)
                    self.audio_model.eval()
                    print(f"Loaded simple audio model from {audio_path}")
                except Exception as e:
                    print(f"Failed to load audio model: {e}")
        
        if self.video_model is None:
            video_path = os.path.join(base_dir, "models", "video_final.pth")
            if os.path.exists(video_path):
                try:
                    self.video_model = VideoCNNLSTM().to(self.device)
                    state = torch.load(video_path, map_location=self.device)
                    self.video_model.load_state_dict(state)
                    self.video_model.eval()
                    print(f"Loaded simple video model from {video_path}")
                except Exception as e:
                    print(f"Failed to load video model: {e}")
        
        # Initialize lip-sync detector
        if LIPSYNC_AVAILABLE:
            try:
                self.lipsync_detector = LipSyncDetector()
                print("Lip-sync detector initialized")
            except Exception as e:
                print(f"Failed to initialize lip-sync detector: {e}")
        
        # Fallback to ONNX models
        self.audio_sess = None
        self.video_sess = None
        if os.environ.get("AUDIO_ONNX"):
            self.audio_sess = load_onnx(os.environ["AUDIO_ONNX"])
        if os.environ.get("VIDEO_ONNX"):
            self.video_sess = load_onnx(os.environ["VIDEO_ONNX"])

    def predict_audio(self, path: str) -> Tuple[float, Dict[str, Any]]:
        score, stats = analyze_audio_full(path)
        
        # Try PyTorch Model
        if self.audio_model:
            inp = preprocess_audio(path)
            if inp is not None:
                with torch.no_grad():
                    pred = self.audio_model(inp.to(self.device))
                    score = pred.item()
                    stats['model_type'] = 'enhanced' if self.use_enhanced else 'simple'
                    
        # Fallback to ONNX
        elif self.audio_sess:
            feats = [
                stats.get("duration", 0.0),
                stats.get("mfcc_mean", 0.0),
                stats.get("zcr_mean", 0.0),
                stats.get("centroid_mean", 0.0),
                stats.get("rolloff_mean", 0.0),
                stats.get("chroma_var", 0.0)
            ]
            pred = run_onnx(self.audio_sess, feats)
            if pred is not None:
                score = pred
                stats['model_type'] = 'onnx'
        else:
            stats['model_type'] = 'heuristic'
                
        return float(score), stats

    def predict_video(self, path: str) -> Tuple[float, Dict[str, Any]]:
        score, stats = analyze_video_full(path)
        
        # Try PyTorch Model
        if self.video_model:
            # Use RGB for enhanced, grayscale for simple
            if self.use_enhanced:
                inp = preprocess_video_rgb(path, frames=16, size=224)
            else:
                inp = preprocess_video_simple(path, frames=32, size=128)
                
            if inp is not None:
                with torch.no_grad():
                    pred = self.video_model(inp.to(self.device))
                    score = pred.item()
                    stats['model_type'] = 'enhanced' if self.use_enhanced else 'simple'
                    
        # Fallback to ONNX
        elif self.video_sess:
            feats = [
                stats.get("frames", 0.0),
                stats.get("blur_mean", 0.0),
                stats.get("hf_mean", 0.0),
                stats.get("color_diff_mean", 0.0),
                stats.get("faces_total", 0.0),
                stats.get("faces_frame_ratio", 0.0)
            ]
            pred = run_onnx(self.video_sess, feats)
            if pred is not None:
                score = pred
                stats['model_type'] = 'onnx'
        else:
            stats['model_type'] = 'heuristic'
                
        return float(score), stats
    
    def predict_lipsync(self, path: str) -> Tuple[float, Dict[str, Any]]:
        """Compute lip-sync score for video"""
        if self.lipsync_detector:
            try:
                score, lipsync_stats = self.lipsync_detector.analyze_lipsync(path)
                return score, lipsync_stats
            except Exception as e:
                print(f"Lip-sync analysis failed: {e}")
                return 0.5, {"error": str(e)}
        else:
            # Fallback to simple heuristic
            from .lipsync import lip_sync_score
            score = lip_sync_score(path)
            return score, {"method": "simple"}
    
    def predict_multimodal(self, video_path: str, audio_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Full multimodal prediction with all modalities
        Returns detailed breakdown
        """
        if audio_path is None:
            audio_path = video_path
        
        # Get individual scores
        audio_score, audio_stats = self.predict_audio(audio_path)
        video_score, video_stats = self.predict_video(video_path)
        lipsync_score, lipsync_stats = self.predict_lipsync(video_path)
        
        # Fusion
        if self.fusion_model:
            # Use learned fusion
            with torch.no_grad():
                a = torch.tensor([[audio_score]], dtype=torch.float32).to(self.device)
                v = torch.tensor([[video_score]], dtype=torch.float32).to(self.device)
                l = torch.tensor([[lipsync_score]], dtype=torch.float32).to(self.device)
                
                final_score, confidence, weights = self.fusion_model(a, v, l)
                final_score = final_score.item()
                confidence = confidence.item()
                weights = weights.cpu().numpy()[0]
        else:
            # Simple weighted average 
            final_score = (audio_score * 0.35 + video_score * 0.45 + lipsync_score * 0.20)
            confidence = 0.7  # Default confidence
            weights = [0.35, 0.45, 0.20]
        
        return {
            'final_score': float(final_score),
            'confidence': float(confidence),
            'audio_score': float(audio_score),
            'video_score': float(video_score),
            'lipsync_score': float(lipsync_score),
            'fusion_weights': {
                'audio': float(weights[0]),
                'video': float(weights[1]),
                'lipsync': float(weights[2])
            },
            'audio_stats': audio_stats,
            'video_stats': video_stats,
            'lipsync_stats': lipsync_stats,
            'model_version': 'enhanced' if self.use_enhanced else 'simple'
        }
