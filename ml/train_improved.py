
import os
import json
import argparse
import time
import csv
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.datasets import AudioDataset, VideoDataset
from ml.torch_models import AudioCNN, VideoCNNLSTM, FusionNet

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_checkpoint(model, optimizer, epoch, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)

def load_checkpoint(path, model, optimizer=None):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device).view(-1, 1)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        predicted = (outputs > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device).view(-1, 1)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    val_loss = running_loss / total
    val_acc = correct / total
    return val_loss, val_acc

def train_model(model_cls, dataset_cls, data_root, epochs, batch_size, out_dir, model_name, resume_path=None):
    device = get_device()
    print(f"Using device: {device}")
    
    os.makedirs(out_dir, exist_ok=True)
    log_file = os.path.join(out_dir, f"{model_name}_log.csv")
    
    # Dataset
    print(f"Loading dataset from {data_root}...")
    ds = dataset_cls(data_root)
    n = len(ds)
    if n == 0:
        print("No data found!")
        return
        
    n_val = max(int(0.2 * n), 1)
    n_train = n - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0) # num_workers=0 for stability on Windows
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Dataset size: {n} (Train: {n_train}, Val: {n_val})")
    
    # Model
    model = model_cls().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()
    
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}...")
        start_epoch = load_checkpoint(resume_path, model, optimizer) + 1
    
    # Logging header
    if not os.path.exists(log_file):
        with open(log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'time'])

    print("Starting training...")
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        dt = time.time() - t0
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Time: {dt:.2f}s")
        
        # Log metrics
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, train_loss, train_acc, val_loss, val_acc, dt])
            
        # Save checkpoint
        ckpt_path = os.path.join(out_dir, f"{model_name}_ckpt_latest.pth")
        save_checkpoint(model, optimizer, epoch, ckpt_path)
        
        # Save best model based on val loss
        # (Could implement logic here, for now just saving latest)

    # Save final model
    final_path = os.path.join(out_dir, f"{model_name}_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"Training complete. Model saved to {final_path}")
    
    # Export to ONNX
    dummy_input = None
    if model_name == 'audio':
        dummy_input = torch.randn(1, 40, 200).to(device)
        input_names = ["mfcc"]
    elif model_name == 'video':
        dummy_input = torch.randn(1, 32, 1, 128, 128).to(device) # dynamic axes might be needed for batch/time
        input_names = ["frames"]
        
    if dummy_input is not None:
        onnx_path = os.path.join(out_dir, f"{model_name}_deep.onnx")
        try:
           torch.onnx.export(model, dummy_input, onnx_path, input_names=input_names, output_names=["prob"], opset_version=12, 
                             dynamic_axes={input_names[0]: {0: 'batch'}} if model_name == 'video' else None) # simple dynamic axes
           print(f"Exported to ONNX: {onnx_path}")
        except Exception as e:
            print(f"Failed to export ONNX: {e}")

def main():
    parser = argparse.ArgumentParser(description="Train deepfake detection models.")
    parser.add_argument("--type", type=str, required=True, choices=['audio', 'video'], help="Model type to train")
    parser.add_argument("--data_root", type=str, required=True, help="Path to dataset root directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--out_dir", type=str, default="models", help="Output directory for models and logs")
    parser.add_argument("--resume", type=str, help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    if args.type == 'audio':
        train_model(AudioCNN, AudioDataset, args.data_root, args.epochs, args.batch_size, args.out_dir, 'audio', args.resume)
    elif args.type == 'video':
        train_model(VideoCNNLSTM, VideoDataset, args.data_root, args.epochs, args.batch_size, args.out_dir, 'video', args.resume)

if __name__ == "__main__":
    main()
