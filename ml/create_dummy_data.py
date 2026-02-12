
import os
import numpy as np
import cv2
import soundfile as sf
import random

def create_dummy_audio(root, count=10):
    for label in ["real", "fake"]:
        d = os.path.join(root, label)
        os.makedirs(d, exist_ok=True)
        for i in range(count):
            # Generate random noise as audio
            sr = 16000
            duration = 2.0
            y = np.random.uniform(-1, 1, int(sr * duration))
            sf.write(os.path.join(d, f"{label}_{i}.wav"), y, sr)

def create_dummy_video(root, count=10):
    for label in ["real", "fake"]:
        d = os.path.join(root, label)
        os.makedirs(d, exist_ok=True)
        for i in range(count):
            path = os.path.join(d, f"{label}_{i}.mp4")
            # Generate a video with random noise frames
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(path, fourcc, 10.0, (128, 128))
            for _ in range(20):
                frame = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
                out.write(frame)
            out.release()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--type", required=True, choices=["audio", "video"])
    args = parser.parse_args()
    
    if args.type == "audio":
        create_dummy_audio(args.out)
    else:
        create_dummy_video(args.out)
    print(f"Created dummy {args.type} dataset at {args.out}")
