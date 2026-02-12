"""
Data augmentation strategies for deepfake detection
"""
import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np
import random

class VideoAugmentation:
    """Augmentation for video frames"""
    def __init__(self, training=True):
        self.training = training
        
        if training:
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=10),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                T.RandomGrayscale(p=0.1),
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            ])
        else:
            self.transform = None
    
    def __call__(self, frames):
        """
        Apply augmentations to video frames
        frames: (T, C, H, W)
        """
        if not self.training or self.transform is None:
            return frames
        
        # Apply same transform to all frames in sequence
        augmented = []
        for frame in frames:
            frame_aug = self.transform(frame)
            augmented.append(frame_aug)
        
        return torch.stack(augmented)


class AudioAugmentation:
    """Augmentation for audio MFCC features"""
    def __init__(self, training=True):
        self.training = training
    
    def __call__(self, mfcc):
        """
        Apply augmentations to MFCC
        mfcc: (n_mfcc, time)
        """
        if not self.training:
            return mfcc
        
        mfcc_aug = mfcc.clone()
        
        # Time masking (mask random time segments)
        if random.random() < 0.3:
            t_mask_len = random.randint(1, mfcc.shape[1] // 10)
            t_mask_start = random.randint(0, mfcc.shape[1] - t_mask_len)
            mfcc_aug[:, t_mask_start:t_mask_start + t_mask_len] = 0
        
        # Frequency masking (mask random frequency bins)
        if random.random() < 0.3:
            f_mask_len = random.randint(1, mfcc.shape[0] // 4)
            f_mask_start = random.randint(0, mfcc.shape[0] - f_mask_len)
            mfcc_aug[f_mask_start:f_mask_start + f_mask_len, :] = 0
        
        # Add Gaussian noise
        if random.random() < 0.5:
            noise = torch.randn_like(mfcc_aug) * 0.01
            mfcc_aug = mfcc_aug + noise
        
        # Time stretching simulation (simple interpolation)
        if random.random() < 0.2:
            stretch_factor = random.uniform(0.9, 1.1)
            new_len = int(mfcc_aug.shape[1] * stretch_factor)
            mfcc_aug = torch.nn.functional.interpolate(
                mfcc_aug.unsqueeze(0), 
                size=new_len, 
                mode='linear',
                align_corners=False
            ).squeeze(0)
            
            # Pad or trim to original length
            if mfcc_aug.shape[1] < mfcc.shape[1]:
                pad_len = mfcc.shape[1] - mfcc_aug.shape[1]
                mfcc_aug = torch.nn.functional.pad(mfcc_aug, (0, pad_len), mode='constant')
            else:
                mfcc_aug = mfcc_aug[:, :mfcc.shape[1]]
        
        return mfcc_aug


class MixupAugmentation:
    """Mixup augmentation for improved generalization"""
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def __call__(self, data, labels):
        """
        Apply mixup
        data: batch of samples
        labels: batch of labels
        """
        if self.alpha <= 0:
            return data, labels
        
        batch_size = data.shape[0]
        lam = np.random.beta(self.alpha, self.alpha, batch_size)
        
        # Create random permutation
        index = torch.randperm(batch_size)
        
        # Mix data
        lam_tensor = torch.tensor(lam, dtype=data.dtype, device=data.device).view(-1, *([1] * (data.ndim - 1)))
        mixed_data = lam_tensor * data + (1 - lam_tensor) * data[index]
        
        # Mix labels
        lam_labels = torch.tensor(lam, dtype=labels.dtype, device=labels.device).view(-1, 1)
        mixed_labels = lam_labels * labels + (1 - lam_labels) * labels[index]
        
        return mixed_data, mixed_labels


class CutMixAugmentation:
    """CutMix augmentation for video frames"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    
    def __call__(self, frames, labels):
        """
        Apply CutMix to video frames
        frames: (B, T, C, H, W)
        labels: (B, 1)
        """
        if self.alpha <= 0:
            return frames, labels
        
        batch_size = frames.shape[0]
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Random permutation
        index = torch.randperm(batch_size)
        
        # Get random box
        _, _, _, h, w = frames.shape
        cut_ratio = np.sqrt(1.0 - lam)
        cut_h, cut_w = int(h * cut_ratio), int(w * cut_ratio)
        
        # Random position
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        
        # Mix frames
        frames_mixed = frames.clone()
        frames_mixed[:, :, :, bby1:bby2, bbx1:bbx2] = frames[index, :, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda to actual box size
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        
        # Mix labels
        labels_mixed = lam * labels + (1 - lam) * labels[index]
        
        return frames_mixed, labels_mixed
