"""
Production training script for multimodal deepfake detection
Supports: GPU, mixed precision, data augmentation, checkpointing, Tensorboard
"""
import os
import argparse
import json
import time
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Import our modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.torch_models_enhanced import EnhancedAudioCNN, EnhancedVideoCNNLSTM, MultimodalFusionNet
from ml.datasets_production import DeepfakeAudioDataset, DeepfakeVideoDataset, create_dataset_splits
from ml.augmentation import AudioAugmentation, VideoAugmentation, MixupAugmentation

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def save_checkpoint(state, filepath):
    """Save checkpoint"""
    torch.save(state, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(filepath, model, optimizer=None, scaler=None):
    """Load checkpoint"""
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    epoch = checkpoint['epoch']
    best_acc = checkpoint.get('best_acc', 0.0)
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scaler and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    print(f"Checkpoint loaded: {filepath} (epoch {epoch}, best_acc {best_acc:.4f})")
    return epoch, best_acc

def train_one_epoch(model, loader, criterion, optimizer, device, scaler, use_mixup=False, mixup_alpha=0.2):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    accuracies = AverageMeter()
    
    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs = inputs.to(device)
        labels = labels.to(device).view(-1, 1)
        
        # Mixup augmentation (optional)
        if use_mixup:
            from ml.augmentation import MixupAugmentation
            mixup = MixupAugmentation(alpha=mixup_alpha)
            inputs, labels = mixup(inputs, labels)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        
        # Backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Metrics
        predicted = (outputs > 0.5).float()
        accuracy = (predicted == labels).float().mean()
        
        losses.update(loss.item(), inputs.size(0))
        accuracies.update(accuracy.item(), inputs.size(0))
    
    return losses.avg, accuracies.avg

def validate(model, loader, criterion, device):
    """Validation loop"""
    model.eval()
    
    losses = AverageMeter()
    accuracies = AverageMeter()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device).view(-1, 1)
            
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            predicted = (outputs > 0.5).float()
            accuracy = (predicted == labels).float().mean()
            
            losses.update(loss.item(), inputs.size(0))
            accuracies.update(accuracy.item(), inputs.size(0))
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Compute additional metrics
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return losses.avg, accuracies.avg, precision, recall, f1

def train_model(args, model_type='video'):
    """Main training function"""
    device = get_device()
    print(f"Using device: {device}")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"{model_type}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Tensorboard
    writer = SummaryWriter(os.path.join(output_dir, 'tensorboard'))
    
    # Load dataset
    print(f"\nLoading {model_type} dataset from {args.data_root}...")
    if model_type == 'audio':
        dataset = DeepfakeAudioDataset(
            args.data_root, 
            n_mfcc=args.n_mfcc, 
            max_len=args.audio_len,
            transform=AudioAugmentation(training=True)
        )
        model = EnhancedAudioCNN(n_mfcc=args.n_mfcc).to(device)
    else:  # video
        dataset = DeepfakeVideoDataset(
            args.data_root,
            frames=args.num_frames,
            size=args.frame_size,
            transform=VideoAugmentation(training=True),
            grayscale=False  # Use RGB for ResNet
        )
        model = EnhancedVideoCNNLSTM(pretrained=args.pretrained).to(device)
    
    # Create train/val splits
    train_idx, val_idx, _ = create_dataset_splits(args.data_root, seed=args.seed)
    
    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader)
    )
    
    # Mixed precision scaler
    scaler = GradScaler()
    
    # Resume from checkpoint if provided
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        start_epoch, best_acc = load_checkpoint(args.resume, model, optimizer, scaler)
        start_epoch += 1
    
    # Training loop
    print("\n" + "="*80)
    print("Starting training...")
    print("="*80 + "\n")
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            use_mixup=args.use_mixup, mixup_alpha=args.mixup_alpha
        )
        
        # Validate
        val_loss, val_acc, val_precision, val_recall, val_f1 = validate(
            model, val_loader, criterion, device
        )
        
        epoch_time = time.time() - epoch_start
        
        # Logging
        print(f"Epoch [{epoch+1}/{args.epochs}] - {epoch_time:.2f}s")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(f"  Val Precision: {val_precision:.4f}, Recall: {val_recall:.4f}, F1: {val_f1:.4f}")
        print()
        
        # Tensorboard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('Metrics/precision', val_precision, epoch)
        writer.add_scalar('Metrics/recall', val_recall, epoch)
        writer.add_scalar('Metrics/f1', val_f1, epoch)
        writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
        
        # Save checkpoint
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_acc': best_acc,
            'args': vars(args)
        }
        
        # Save latest checkpoint
        save_checkpoint(checkpoint, os.path.join(output_dir, 'latest.pth'))
        
        # Save best checkpoint
        if is_best:
            save_checkpoint(checkpoint, os.path.join(output_dir, 'best.pth'))
            print(f"*** New best model! Accuracy: {best_acc:.4f} ***\n")
        
        # Learning rate schedule
        if not args.use_onecycle:
            scheduler.step()
    
    # Save final model
    final_path = os.path.join(output_dir, f'{model_type}_final.pth')
    torch.save(model.state_dict(), final_path)
    print(f"\nTraining complete! Final model saved to: {final_path}")
    print(f"Best validation accuracy: {best_acc:.4f}")
    
    writer.close()
    
    return output_dir, best_acc

def main():
    parser = argparse.ArgumentParser(description='Train deepfake detection models (production)')
    
    # Data
    parser.add_argument('--data_root', type=str, required=True, help='Path to dataset root')
    parser.add_argument('--type', type=str, required=True, choices=['audio', 'video'], help='Model type')
    
    # Model
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained ResNet backbone (video only)')
    parser.add_argument('--n_mfcc', type=int, default=40, help='Number of MFCC coefficients (audio)')
    parser.add_argument('--audio_len', type=int, default=200, help='Audio sequence length (audio)')
    parser.add_argument('--num_frames', type=int, default=16, help='Number of frames (video)')
    parser.add_argument('--frame_size', type=int, default=224, help='Frame size (video)')
    
    # Training
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--use_onecycle', action='store_true', help='Use OneCycleLR scheduler')
    
    # Augmentation
    parser.add_argument('--use_mixup', action='store_true', help='Use Mixup augmentation')
    parser.add_argument('--mixup_alpha', type=float, default=0.2, help='Mixup alpha parameter')
    
    # System
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output_dir', type=str, default='checkpoints', help='Output directory')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Train
    output_dir, best_acc = train_model(args, model_type=args.type)
    
    print(f"\nResults saved to: {output_dir}")

if __name__ == "__main__":
    main()
