"""
Dataset Download Guide and Scripts for Production Deepfake Detection

This script provides instructions and automation for downloading major deepfake datasets.
"""

import os
import sys
import argparse

# Dataset information and download links
DATASETS_INFO = {
    "FaceForensics++": {
        "description": "Large-scale video dataset with various manipulation methods",
        "size": "~500GB",
        "url": "https://github.com/ondyari/FaceForensics",
        "registration_required": True,
        "instructions": """
FaceForensics++ Dataset Download:

1. Visit: https://github.com/ondyari/FaceForensics
2. Fill out the Google Form to request access
3. You will receive download scripts via email
4. Use their provided Python script:
   python download-FaceForensics.py <output_path> -d original -c c40 -t videos
5. Download both 'original' and 'DeepFakes' categories

Expected structure:
  FaceForensics++/
    original/
      videos/
        000.mp4
        001.mp4
        ...
    DeepFakes/
      videos/
        000.mp4
        001.mp4
        ...

Then organize into real/fake:
  python scripts/organize_faceforensics.py <FaceForensics++_path> <output_path>
        """
    },
    
    "DFDC": {
        "description": "Deepfake Detection Challenge dataset from Facebook/Meta",
        "size": "~470GB (full), ~40GB (preview)",
        "url": "https://ai.meta.com/datasets/dfdc/",
        "registration_required": True,
        "instructions": """
DFDC Dataset Download:

1. Visit: https://ai.meta.com/datasets/dfdc/
2. Accept the terms and conditions
3. Download the preview dataset (recommended for testing):
   Direct link: https://dfdc.ai/dataset (use Kaggle API)
4. Or use Kaggle API:
   kaggle competitions download -c deepfake-detection-challenge
5. Extract the files

Expected structure:
  DFDC/
    train/
      <video_id>.mp4
      ...
    metadata.json (contains labels)

Then organize:
  python scripts/organize_dfdc.py <DFDC_path> <output_path>
        """
    },
    
    "ASVspoof": {
        "description": "Audio spoofing and deepfake detection dataset",
        "size": "~15GB",
        "url": "https://www.asvspoof.org/",
        "registration_required": False,
        "instructions": """
ASVspoof2019 Dataset Download:

1. Visit: https://www.asvspoof.org/index2019.html
2. Download LA (Logical Access) partition:
   - Training: LA.zip
   - Development: LA_dev.zip
   - Evaluation: LA_eval.zip
3. Extract all files

Expected structure:
  ASVspoof2019/
    LA/
      ASVspoof2019_LA_train/
        flac/*.flac
      ASVspoof2019_LA_dev/
        flac/*.flac
      ASVspoof2019_LA_protocols/
        ASVspoof2019.LA.cm.train.trn.txt
        ASVspoof2019.LA.cm.dev.trl.txt

Then organize:
  python scripts/organize_asvspoof.py <ASVspoof2019_path> <output_root>
        """
    },
    
    "DeepfakeTIMIT": {
        "description": "Audio-visual deepfake dataset based on VidTIMIT",
        "size": "~13GB",
        "url": "https://www.idiap.ch/dataset/deepfaketimit",
        "registration_required": True,
        "instructions": """
DeepfakeTIMIT Dataset Download:

1. Visit: https://www.idiap.ch/dataset/deepfaketimit
2. Register and request access
3. Download the dataset files
4. Extract to a directory

Expected structure:
  DeepfakeTIMIT/
    higher_quality/
      real/
      fake/
    lower_quality/
      real/
      fake/

Recommended: Use higher_quality for training
Already organized in real/fake folders!
        """
    }
}

def print_dataset_info(dataset_name=None):
    """Print information about datasets"""
    if dataset_name:
        if dataset_name not in DATASETS_INFO:
            print(f"Unknown dataset: {dataset_name}")
            print(f"Available datasets: {', '.join(DATASETS_INFO.keys())}")
            return
        
        info = DATASETS_INFO[dataset_name]
        print(f"\n{'='*80}")
        print(f"{dataset_name}")
        print(f"{'='*80}")
        print(f"Description: {info['description']}")
        print(f"Size: {info['size']}")
        print(f"URL: {info['url']}")
        print(f"Registration Required: {'Yes' if info['registration_required'] else 'No'}")
        print(f"\n{info['instructions']}")
        print(f"{'='*80}\n")
    else:
        print("\n" + "="*80)
        print("AVAILABLE DATASETS FOR DEEPFAKE DETECTION")
        print("="*80 + "\n")
        for name, info in DATASETS_INFO.items():
            print(f"{name}:")
            print(f"  - {info['description']}")
            print(f"  - Size: {info['size']}")
            print(f"  - Registration: {'Required' if info['registration_required'] else 'Not required'}")
            print()

def create_directory_structure(output_path):
    """Create expected directory structure for datasets"""
    os.makedirs(os.path.join(output_path, "real"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "fake"), exist_ok=True)
    print(f"Created directory structure at: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Dataset Download Guide for Deepfake Detection")
    parser.add_argument('--dataset', type=str, help='Show instructions for specific dataset')
    parser.add_argument('--create-structure', type=str, help='Create directory structure at path')
    
    args = parser.parse_args()
    
    if args.create_structure:
        create_directory_structure(args.create_structure)
    elif args.dataset:
        print_dataset_info(args.dataset)
    else:
        print_dataset_info()


if __name__ == "__main__":
    main()


# Quick reference for combining datasets
QUICK_START_GUIDE = """
QUICK START GUIDE - 100K Dataset Preparation
===========================================

For ~100k balanced dataset, recommended combination:

1. FaceForensics++ (videos): ~10k real + ~40k fake = 50k
2. DFDC (videos): ~10k real + ~10k fake = 20k
3. ASVspoof (audio): ~15k real + ~15k fake = 30k

Total: ~100k samples

PREPARATION STEPS:

1. Download datasets following instructions above
2. Organize each into real/fake structure
3. Combine into single dataset directory:

   final_dataset/
     video_data/
       real/
       fake/
     audio_data/
       real/
       fake/

4. Train models:
   # Video model
   python ml/train_production.py --type video --data_root final_dataset/video_data \
       --epochs 50 --batch_size 16 --pretrained --use_mixup

   # Audio model
   python ml/train_production.py --type audio --data_root final_dataset/audio_data \
       --epochs 50 --batch_size 32 --use_mixup

RECOMMENDED: Start with smaller subsets to verify pipeline, then scale up.
"""

if __name__ == "__main__":
    print(QUICK_START_GUIDE)
    main()
