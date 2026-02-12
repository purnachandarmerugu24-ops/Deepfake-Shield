import os
import cv2
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from glob import glob
from typing import List, Tuple
import json

class DeepfakeVideoDataset(Dataset):
    """
    Production dataset for deepfake videos
    Supports FaceForensics++, DFDC, and custom datasets
    Expected structure:
        root/
            real/
                video1.mp4
                video2.mp4
            fake/
                video1.mp4
                video2.mp4
    """
    def __init__(self, root: str, frames=32, size=224, transform=None, grayscale=False):
        self.root = root
        self.frames = frames
        self.size = size
        self.transform = transform
        self.grayscale = grayscale
        self.items = []
        
        # Load dataset
        for label, name in [(0, "real"), (1, "fake")]:
            label_dir = os.path.join(root, name)
            if not os.path.isdir(label_dir):
                continue
            for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"):
                for video_path in glob(os.path.join(label_dir, ext)):
                    self.items.append((video_path, label))
        
        print(f"Loaded {len(self.items)} videos from {root}")
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        video_path, label = self.items[idx]
        
        # Load video frames
        frames = self._load_video(video_path)
        
        if frames is None:
            # Return dummy data if video fails to load
            if self.grayscale:
                frames = torch.zeros(self.frames, 1, self.size, self.size)
            else:
                frames = torch.zeros(self.frames, 3, self.size, self.size)
            return frames, torch.tensor(label, dtype=torch.float32)
        
        # Apply transforms if provided
        if self.transform:
            frames = self.transform(frames)
        
        return frames, torch.tensor(label, dtype=torch.float32)
    
    def _load_video(self, path: str):
        """Load and preprocess video frames"""
        cap = cv2.VideoCapture(path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            cap.release()
            return None
        
        # Sample frames uniformly
        frame_indices = np.linspace(0, total_frames - 1, self.frames, dtype=int)
        
        frames = []
        current_idx = 0
        target_idx = 0
        
        while cap.isOpened() and target_idx < self.frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if current_idx == frame_indices[target_idx]:
                # Resize
                frame = cv2.resize(frame, (self.size, self.size))
                
                if self.grayscale:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame = frame.astype(np.float32) / 255.0
                    frames.append(frame)
                else:
                    # Convert BGR to RGB
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = frame.astype(np.float32) / 255.0
                    frames.append(frame)
                
                target_idx += 1
            
            current_idx += 1
        
        cap.release()
        
        # Pad if necessary
        while len(frames) < self.frames:
            if len(frames) > 0:
                frames.append(frames[-1])
            else:
                if self.grayscale:
                    frames.append(np.zeros((self.size, self.size), dtype=np.float32))
                else:
                    frames.append(np.zeros((self.size, self.size, 3), dtype=np.float32))
        
        # Convert to tensor
        frames = np.array(frames)
        if self.grayscale:
            # (T, H, W) -> (T, 1, H, W)
            frames_tensor = torch.tensor(frames, dtype=torch.float32).unsqueeze(1)
        else:
            # (T, H, W, C) -> (T, C, H, W)
            frames_tensor = torch.tensor(frames, dtype=torch.float32).permute(0, 3, 1, 2)
        
        return frames_tensor


class DeepfakeAudioDataset(Dataset):
    """
    Production dataset for deepfake audio
    Supports ASVspoof, DeepfakeTIMIT, and custom datasets
    Expected structure:
        root/
            real/
                audio1.wav
                audio2.wav
            fake/
                audio1.wav
                audio2.wav
    """
    def __init__(self, root: str, n_mfcc=40, max_len=200, sample_rate=16000, transform=None):
        self.root = root
        self.n_mfcc = n_mfcc
        self.max_len = max_len
        self.sample_rate = sample_rate
        self.transform = transform
        self.items = []
        
        # Load dataset
        for label, name in [(0, "real"), (1, "fake")]:
            label_dir = os.path.join(root, name)
            if not os.path.isdir(label_dir):
                continue
            for ext in ("*.wav", "*.mp3", "*.ogg", "*.flac", "*.m4a"):
                for audio_path in glob(os.path.join(label_dir, ext)):
                    self.items.append((audio_path, label))
        
        print(f"Loaded {len(self.items)} audio files from {root}")
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        audio_path, label = self.items[idx]
        
        # Load audio
        mfcc = self._load_audio(audio_path)
        
        if mfcc is None:
            # Return dummy data
            mfcc = torch.zeros(self.n_mfcc, self.max_len)
            return mfcc, torch.tensor(label, dtype=torch.float32)
        
        # Apply transforms if provided
        if self.transform:
            mfcc = self.transform(mfcc)
        
        return mfcc, torch.tensor(label, dtype=torch.float32)
    
    def _load_audio(self, path: str):
        """Load and extract MFCC features"""
        try:
            # Load audio
            y, sr = librosa.load(path, sr=self.sample_rate, mono=True)
            
            # Extract MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
            
            # Pad or trim
            if mfcc.shape[1] < self.max_len:
                pad_width = self.max_len - mfcc.shape[1]
                mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='edge')
            else:
                mfcc = mfcc[:, :self.max_len]
            
            return torch.tensor(mfcc, dtype=torch.float32)
        
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None


class MultimodalDeepfakeDataset(Dataset):
    """
    Combined dataset for videos with corresponding audio
    For training the full multimodal system
    """
    def __init__(self, root: str, frames=32, video_size=224, n_mfcc=40, audio_len=200):
        self.root = root
        self.video_dataset = DeepfakeVideoDataset(root, frames, video_size)
        self.audio_dataset = DeepfakeAudioDataset(root, n_mfcc, audio_len)
        
        # Ensure both datasets have same items
        assert len(self.video_dataset) == len(self.audio_dataset), \
            "Video and audio datasets must have same number of samples"
    
    def __len__(self):
        return len(self.video_dataset)
    
    def __getitem__(self, idx):
        video_frames, video_label = self.video_dataset[idx]
        audio_mfcc, audio_label = self.audio_dataset[idx]
        
        # Labels should match
        assert video_label == audio_label
        
        return {
            'video': video_frames,
            'audio': audio_mfcc,
            'label': video_label
        }


def create_dataset_splits(root: str, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Create train/val/test splits from a dataset
    Returns: (train_indices, val_indices, test_indices)
    """
    from sklearn.model_selection import train_test_split
    
    # Get all items
    items = []
    for label, name in [(0, "real"), (1, "fake")]:
        label_dir = os.path.join(root, name)
        if not os.path.isdir(label_dir):
            continue
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            items.extend(glob(os.path.join(label_dir, ext)))
    
    indices = list(range(len(items)))
    
    # First split: train vs (val + test)
    train_idx, temp_idx = train_test_split(
        indices, 
        test_size=(val_ratio + test_ratio), 
        random_state=seed
    )
    
    # Second split: val vs test
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=seed
    )
    
    return train_idx, val_idx, test_idx
