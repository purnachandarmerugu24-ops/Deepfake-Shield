import os
import argparse
import subprocess

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_data")
    ap.add_argument("--video_data")
    ap.add_argument("--out_dir", default="models")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.audio_data:
        subprocess.check_call(["python","-m","ml.train_audio","--data",args.audio_data,"--out",os.path.join(args.out_dir,"audio_model.onnx")])
    if args.video_data:
        subprocess.check_call(["python","-m","ml.train_video","--data",args.video_data,"--out",os.path.join(args.out_dir,"video_model.onnx")])
    print({"audio_model": os.path.join(args.out_dir,"audio_model.onnx"), "video_model": os.path.join(args.out_dir,"video_model.onnx")})

if __name__ == "__main__":
    main()
