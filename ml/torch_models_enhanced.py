import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class SelfAttention(nn.Module):
    """Self-attention mechanism for temporal feature enhancement"""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim ** -0.5
        
    def forward(self, x):
        # x: (batch, seq_len, dim)
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, v)
        return out

class EnhancedAudioCNN(nn.Module):
    """Enhanced Audio CNN with multi-scale processing and attention"""
    def __init__(self, n_mfcc=40):
        super().__init__()
        self.n_mfcc = n_mfcc
        
        # Multi-scale convolution paths
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_mfcc, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=7, padding=3),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.Sigmoid()
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: (batch, n_mfcc, time)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)  # (batch, 512, 1)
        
        # Apply attention
        x_flat = x.squeeze(-1)  # (batch, 512)
        attn_weights = self.attention(x_flat)
        x_flat = x_flat * attn_weights
        
        # Classify
        out = self.classifier(x_flat.unsqueeze(-1))
        return out

class EnhancedVideoCNNLSTM(nn.Module):
    """Enhanced Video CNN-LSTM with ResNet backbone and attention"""
    def __init__(self, pretrained=True):
        super().__init__()
        
        # Use ResNet18 as backbone (lighter than ResNet50)
        resnet = models.resnet18(pretrained=pretrained)
        # Remove the final FC layer
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])
        
        # Adaptive pooling to get fixed size features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(512, 256, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
        
        # Self-attention on LSTM outputs
        self.attention = SelfAttention(512)  # 256 * 2 (bidirectional)
        
        # Final classifier
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: (batch, time, channels, height, width)
        batch_size, time_steps, c, h, w = x.shape
        
        # Process each frame through CNN
        x = x.view(batch_size * time_steps, c, h, w)
        x = self.cnn(x)
        x = self.pool(x)
        x = x.view(batch_size, time_steps, -1)  # (batch, time, 512)
        
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, time, 512)
        
        # Apply self-attention
        attn_out = self.attention(lstm_out)  # (batch, time, 512)
        
        # Take the last timestep after attention
        final_features = attn_out[:, -1, :]  # (batch, 512)
        
        # Classify
        out = self.fc(final_features)
        return out

class LipSyncScorer(nn.Module):
    """Neural network to score lip-sync quality from extracted features"""
    def __init__(self, input_dim=68):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.fc(x)

class MultimodalFusionNet(nn.Module):
    """Enhanced fusion network with learnable weights and confidence estimation"""
    def __init__(self):
        super().__init__()
        
        # Learnable fusion with attention
        self.fusion_attention = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
            nn.Softmax(dim=1)
        )
        
        # Final prediction layer
        self.predictor = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
        # Confidence estimator
        self.confidence = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )
        
    def forward(self, audio_score, video_score, lipsync_score):
        # Combine scores
        scores = torch.stack([audio_score.view(-1), video_score.view(-1), lipsync_score.view(-1)], dim=1)
        
        # Apply attention weights
        weights = self.fusion_attention(scores)
        weighted_scores = scores * weights
        
        # Final prediction
        prediction = self.predictor(weighted_scores)
        confidence = self.confidence(scores)
        
        return prediction, confidence, weights

# Backward compatibility - keep original simple models for comparison
class AudioCNN(nn.Module):
    """Original simple audio CNN (for backward compatibility)"""
    def __init__(self, n_mfcc=40):
        super().__init__()
        self.n_mfcc = n_mfcc
        self.features = nn.Sequential(
            nn.Conv1d(n_mfcc, 64, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class VideoCNNLSTM(nn.Module):
    """Original simple video CNN-LSTM (for backward compatibility)"""
    def __init__(self, in_channels=1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        x = self.cnn(x)
        x = x.view(b, t, 128)
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x

class FusionNet(nn.Module):
    """Original simple fusion (for backward compatibility)"""
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(3, 1),
            nn.Sigmoid()
        )
    def forward(self, a, v, l):
        s = torch.stack([a.view(-1), v.view(-1), l.view(-1)], dim=1)
        return self.fc(s)
