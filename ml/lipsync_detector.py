import cv2
import numpy as np
import mediapipe as mp
import torch
import librosa
from typing import Tuple, Optional

class LipSyncDetector:
    """MediaPipe-based lip-sync detection using mouth landmarks and audio correlation"""
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Lip landmark indices (MediaPipe face mesh)
        self.LIPS_INDICES = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
            291, 308, 324, 318, 402, 317, 14, 87, 178, 88,
            95, 78, 191, 80, 81, 82, 13, 312, 311, 310,
            415, 308, 324, 318, 402, 317, 14, 87, 178, 88
        ]
        
    def extract_mouth_landmarks(self, video_path: str, fps_sample=10) -> Optional[np.ndarray]:
        """Extract mouth landmarks from video frames"""
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_skip = max(1, fps // fps_sample)
        
        landmarks_sequence = []
        frame_idx = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_skip == 0:
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process frame
                results = self.face_mesh.process(rgb_frame)
                
                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0]
                    
                    # Extract lip landmarks
                    h, w = frame.shape[:2]
                    lip_coords = []
                    for idx in self.LIPS_INDICES:
                        landmark = face_landmarks.landmark[idx]
                        lip_coords.append([landmark.x * w, landmark.y * h])
                    
                    landmarks_sequence.append(lip_coords)
                else:
                    # No face detected, use zeros
                    landmarks_sequence.append(np.zeros((len(self.LIPS_INDICES), 2)))
            
            frame_idx += 1
        
        cap.release()
        
        if len(landmarks_sequence) == 0:
            return None
            
        return np.array(landmarks_sequence)
    
    def compute_mouth_motion(self, landmarks: np.ndarray) -> np.ndarray:
        """Compute mouth opening/closing motion over time"""
        # Compute vertical mouth opening (distance between upper and lower lips)
        # Indices for upper and lower lip centers
        upper_lip = landmarks[:, 13, :]  # Index 13 in LIPS_INDICES
        lower_lip = landmarks[:, 14, :]  # Index 14 in LIPS_INDICES
        
        mouth_opening = np.linalg.norm(upper_lip - lower_lip, axis=1)
        
        # Normalize
        mouth_opening = (mouth_opening - mouth_opening.mean()) / (mouth_opening.std() + 1e-8)
        
        return mouth_opening
    
    def extract_audio_envelope(self, audio_path: str, target_length: int) -> Optional[np.ndarray]:
        """Extract audio amplitude envelope"""
        try:
            y, sr = librosa.load(audio_path, sr=None)
            
            # Compute amplitude envelope
            envelope = np.abs(librosa.stft(y))
            envelope = envelope.mean(axis=0)
            
            # Resample to match video length
            from scipy.signal import resample
            envelope_resampled = resample(envelope, target_length)
            
            # Normalize
            envelope_resampled = (envelope_resampled - envelope_resampled.mean()) / (envelope_resampled.std() + 1e-8)
            
            return envelope_resampled
        except Exception as e:
            print(f"Error extracting audio envelope: {e}")
            return None
    
    def compute_correlation(self, mouth_motion: np.ndarray, audio_envelope: np.ndarray) -> float:
        """Compute correlation between mouth motion and audio"""
        # Ensure same length
        min_len = min(len(mouth_motion), len(audio_envelope))
        mouth_motion = mouth_motion[:min_len]
        audio_envelope = audio_envelope[:min_len]
        
        # Compute cross-correlation
        correlation = np.correlate(mouth_motion, audio_envelope, mode='valid')[0]
        
        # Normalize to [0, 1] range (higher = better sync)
        correlation_norm = (correlation + 1) / 2
        
        return float(np.clip(correlation_norm, 0, 1))
    
    def analyze_lipsync(self, video_path: str, audio_path: Optional[str] = None) -> Tuple[float, dict]:
        """
        Analyze lip-sync quality of a video
        Returns: (sync_score, stats_dict)
        sync_score: 0-1, where 1 means perfect sync
        """
        # Extract mouth landmarks
        landmarks = self.extract_mouth_landmarks(video_path)
        
        if landmarks is None:
            return 0.5, {"error": "No face detected"}
        
        # Compute mouth motion
        mouth_motion = self.compute_mouth_motion(landmarks)
        
        # If audio path not provided, try to extract from video
        if audio_path is None:
            audio_path = video_path
        
        # Extract audio envelope
        audio_envelope = self.extract_audio_envelope(audio_path, len(mouth_motion))
        
        if audio_envelope is None:
            return 0.5, {"error": "No audio detected"}
        
        # Compute correlation
        sync_score = self.compute_correlation(mouth_motion, audio_envelope)
        
        stats = {
            "sync_score": sync_score,
            "num_frames": len(landmarks),
            "mouth_motion_mean": float(mouth_motion.mean()),
            "mouth_motion_std": float(mouth_motion.std()),
            "audio_envelope_mean": float(audio_envelope.mean()),
            "audio_envelope_std": float(audio_envelope.std())
        }
        
        return sync_score, stats


def lip_sync_score(video_path: str, audio_path: Optional[str] = None) -> float:
    """
    Legacy wrapper function for backward compatibility
    Returns normalized lip-sync score (0-1)
    """
    detector = LipSyncDetector()
    score, _ = detector.analyze_lipsync(video_path, audio_path)
    return score
