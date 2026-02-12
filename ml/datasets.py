import os
import numpy as np
import cv2
import librosa
import torch
from torch.utils.data import Dataset
from glob import glob

class AudioDataset(Dataset):
    def __init__(self, root, n_mfcc=40, max_len=200):
        self.items = []
        self.n_mfcc = n_mfcc
        self.max_len = max_len
        for label, name in [(0, "real"), (1, "fake")]:
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            for ext in ("*.wav","*.mp3","*.ogg"):
                for p in glob(os.path.join(d, ext)):
                    self.items.append((p, label))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        path, label = self.items[idx]
        y, sr = librosa.load(path, sr=None, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
        m = mfcc
        if m.shape[1] < self.max_len:
            pad = self.max_len - m.shape[1]
            m = np.pad(m, ((0,0),(0,pad)), mode="edge")
        else:
            m = m[:, :self.max_len]
        x = torch.tensor(m, dtype=torch.float32)
        return x, torch.tensor(label, dtype=torch.float32)

class VideoDataset(Dataset):
    def __init__(self, root, frames=32, size=128):
        self.items = []
        self.frames = frames
        self.size = size
        for label, name in [(0, "real"), (1, "fake")]:
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            for ext in ("*.mp4","*.avi","*.mov","*.mkv"):
                for p in glob(os.path.join(d, ext)):
                    self.items.append((p, label))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        path, label = self.items[idx]
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or self.frames
        idxs = np.linspace(0, max(total-1,0), self.frames).astype(np.int32)
        seq = []
        cur = 0
        i = 0
        while cap.isOpened() and i < self.frames:
            ret, frame = cap.read()
            if not ret:
                break
            if cur == idxs[i]:
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                g = cv2.resize(g, (self.size, self.size))
                g = g.astype(np.float32) / 255.0
                seq.append(g)
                i += 1
            cur += 1
        cap.release()
        if len(seq) < self.frames:
            while len(seq) < self.frames:
                seq.append(seq[-1] if len(seq)>0 else np.zeros((self.size,self.size), dtype=np.float32))
        x = np.stack(seq, axis=0)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
        return x, torch.tensor(label, dtype=torch.float32)
