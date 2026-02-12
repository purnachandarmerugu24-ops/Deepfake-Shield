
import os
import argparse
import torch
import cv2
import librosa
import numpy as np
import onnxruntime as ort

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.torch_models import AudioCNN, VideoCNNLSTM

def preprocess_audio(path, n_mfcc=40, max_len=200):
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        if mfcc.shape[1] < max_len:
            pad = max_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0,0),(0,pad)), mode="edge")
        else:
            mfcc = mfcc[:, :max_len]
        return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0) # Batch dim
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def preprocess_video(path, frames=32, size=128):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = frames # Fallback
        
    idxs = np.linspace(0, max(total-1,0), frames).astype(np.int32)
    seq = []
    cur = 0
    i = 0
    while cap.isOpened() and i < frames:
        ret, frame = cap.read()
        if not ret:
            break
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
    return torch.tensor(x, dtype=torch.float32).unsqueeze(1).unsqueeze(0) # Batch, Time, Channel, H, W

def run_inference(model_path, input_path, model_type, device='cpu'):
    print(f"Loading model from {model_path}...")
    
    # Check if ONNX
    if model_path.endswith('.onnx'):
        session = ort.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
        
        if model_type == 'audio':
            data = preprocess_audio(input_path).numpy()
        else:
            data = preprocess_video(input_path).numpy()
            
        pred = session.run(None, {input_name: data})[0]
        prob = pred[0][0]
        
    else:
        # PyTorch
        if model_type == 'audio':
            model = AudioCNN()
            data = preprocess_audio(input_path)
        else:
            model = VideoCNNLSTM()
            data = preprocess_video(input_path)

        state_dict = torch.load(model_path, map_location=device)
        # Handle checkpoint format if necessary
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
            
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        
        with torch.no_grad():
            data = data.to(device)
            pred = model(data)
            prob = pred.item()

    label = "FAKE" if prob > 0.5 else "REAL"
    print(f"Result: {label} (Probability: {prob:.4f})")
    return prob

def main():
    parser = argparse.ArgumentParser(description="Run inference on a single file.")
    parser.add_argument("--model", required=True, help="Path to trained model (.pth or .onnx)")
    parser.add_argument("--input", required=True, help="Path to input audio/video file")
    parser.add_argument("--type", required=True, choices=['audio', 'video'], help="Model type")
    parser.add_argument("--device", default="cpu", help="Device to use (cpu or cuda)")
    
    args = parser.parse_args()
    
    run_inference(args.model, args.input, args.type, args.device)

if __name__ == "__main__":
    main()
