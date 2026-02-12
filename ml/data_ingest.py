import os
import csv
import json
import subprocess
from typing import List, Tuple
from glob import glob

def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def download_youtube(url: str, out_dir: str, audio_only: bool = False) -> str:
    _ensure_dir(out_dir)
    try:
        import yt_dlp
    except Exception:
        raise RuntimeError("yt-dlp not installed. Add to requirements and pip install.")
    ydl_opts = {
        "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
        "quiet": True,
    }
    if audio_only:
        ydl_opts.update({"format": "bestaudio/best"})
    else:
        ydl_opts.update({"format": "bestvideo*+bestaudio/best"})
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)

def extract_audio_ffmpeg(input_path: str, out_path: str) -> str:
    _ensure_dir(os.path.dirname(out_path))
    cmd = ["ffmpeg","-y","-i",input_path,"-vn","-ac","1","-ar","16000","-acodec","pcm_s16le",out_path]
    try:
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path
    except Exception:
        return out_path

def from_csv(csv_path: str) -> List[Tuple[str, str]]:
    links = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            url = (row.get("url") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if url and label in ("real","fake"):
                links.append((url, label))
    return links

def build_dataset(csv_path: str, out_root: str, audio_only=False) -> dict:
    _ensure_dir(out_root)
    stats = {"downloaded": 0, "errors": 0}
    for url, label in from_csv(csv_path):
        try:
            target_dir = os.path.join(out_root, label)
            _ensure_dir(target_dir)
            media_path = download_youtube(url, target_dir, audio_only=audio_only)
            base, ext = os.path.splitext(media_path)
            if not audio_only and ext.lower() not in (".wav",".mp3",".ogg",".m4a",".aac",".flac"):
                wav_out = base + ".wav"
                extract_audio_ffmpeg(media_path, wav_out)
            stats["downloaded"] += 1
        except Exception:
            stats["errors"] += 1
    with open(os.path.join(out_root, "ingest_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def scan_dataset(root_dir: str):
    stats = {}
    total_files = 0
    
    if not os.path.isdir(root_dir):
        print(f"Directory not found: {root_dir}")
        return

    print(f"Scanning dataset at {root_dir}...")
    
    for label in os.listdir(root_dir):
        label_dir = os.path.join(root_dir, label)
        if os.path.isdir(label_dir):
            count = 0
            for _, _, files in os.walk(label_dir):
                count += len(files)
            stats[label] = count
            total_files += count
            
    print("-" * 30)
    print(f"{'Label':<15} | {'Count':<10}")
    print("-" * 30)
    for label, count in stats.items():
        print(f"{label:<15} | {count:<10}")
    print("-" * 30)
    print(f"{'Total':<15} | {total_files:<10}")
    print("-" * 30)
    return stats

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    subparsers = ap.add_subparsers(dest="command", help="Command to run")
    
    # Build command
    build_parser = subparsers.add_parser("build", help="Download and build dataset")
    build_parser.add_argument("--csv", required=True, help="CSV with columns: url,label (real|fake)")
    build_parser.add_argument("--out", required=True, help="Output dataset root")
    build_parser.add_argument("--audio_only", action="store_true", help="Download audio only")
    
    # Scan command
    scan_parser = subparsers.add_parser("scan", help="Scan existing dataset statistics")
    scan_parser.add_argument("--root", required=True, help="Dataset root directory")
    
    args = ap.parse_args()
    
    if args.command == "build":
        res = build_dataset(args.csv, args.out, audio_only=args.audio_only)
        print(res)
    elif args.command == "scan":
        scan_dataset(args.root)
    else:
        ap.print_help()
