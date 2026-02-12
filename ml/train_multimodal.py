import os
import json
import argparse
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from ml.datasets import AudioDataset, VideoDataset
from ml.torch_models import AudioCNN, VideoCNNLSTM, FusionNet
from ml.lipsync import lip_sync_score

def train_audio(data_root, epochs, batch, out_path, device):
    ds = AudioDataset(data_root)
    n = len(ds)
    n_val = max(int(0.2 * n), 1)
    n_train = n - n_val
    tr, va = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    model = AudioCNN().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCELoss()
    for e in range(epochs):
        model.train()
        for x,y in DataLoader(tr, batch_size=batch, shuffle=True):
            x = x.to(device)
            y = y.to(device).view(-1,1)
            p = model(x)
            l = lossf(p, y)
            opt.zero_grad()
            l.backward()
            opt.step()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    d = torch.randn(1, 40, 200).to(device)
    torch.onnx.export(model, d, out_path, input_names=["mfcc"], output_names=["prob"], opset_version=12)
    return out_path

def train_video(data_root, epochs, batch, out_path, device):
    ds = VideoDataset(data_root)
    n = len(ds)
    n_val = max(int(0.2 * n), 1)
    n_train = n - n_val
    tr, va = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    model = VideoCNNLSTM().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCELoss()
    for e in range(epochs):
        model.train()
        for x,y in DataLoader(tr, batch_size=batch, shuffle=True):
            x = x.to(device)
            y = y.to(device).view(-1,1)
            p = model(x)
            l = lossf(p, y)
            opt.zero_grad()
            l.backward()
            opt.step()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    d = torch.randn(1, 32, 1, 128, 128).to(device)
    torch.onnx.export(model, d, out_path, input_names=["frames"], output_names=["prob"], opset_version=12, dynamic_axes={"frames":{0:"batch",1:"time"}})
    return out_path

def train_fusion(audio_scores, video_scores, lipsync_scores, labels, out_path, device):
    a = torch.tensor(audio_scores, dtype=torch.float32).view(-1,1).to(device)
    v = torch.tensor(video_scores, dtype=torch.float32).view(-1,1).to(device)
    l = torch.tensor(lipsync_scores, dtype=torch.float32).view(-1,1).to(device)
    y = torch.tensor(labels, dtype=torch.float32).view(-1,1).to(device)
    model = FusionNet().to(device)
    opt = optim.Adam(model.parameters(), lr=5e-3)
    lossf = nn.BCELoss()
    for _ in range(500):
        p = model(a, v, l)
        loss = lossf(p, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    d = torch.randn(1,1).to(device)
    torch.onnx.export(model, (d,d,d), out_path, input_names=["audio","video","lipsync"], output_names=["risk"], opset_version=12)
    return out_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_data")
    ap.add_argument("--video_data")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out_dir", default="models")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    res = {}
    if args.audio_data:
        res["audio_onnx"] = train_audio(args.audio_data, args.epochs, args.batch, os.path.join(args.out_dir,"audio_deep.onnx"), device)
    if args.video_data:
        res["video_onnx"] = train_video(args.video_data, args.epochs, args.batch, os.path.join(args.out_dir,"video_deep.onnx"), device)
    with open(os.path.join(args.out_dir,"train_result.json"), "w") as f:
        json.dump(res, f)
    print(res)

if __name__ == "__main__":
    main()
