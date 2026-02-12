import os
import argparse
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from analysis.video import analyze_video_full

def collect_features(root):
    X = []
    y = []
    for label, name in [(0, "real"), (1, "fake")]:
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        for ext in ("*.mp4","*.avi","*.mov","*.mkv"):
            for p in glob(os.path.join(d, ext)):
                score, stats = analyze_video_full(p)
                feats = [
                    float(stats.get("frames", 0.0)),
                    float(stats.get("blur_mean", 0.0)),
                    float(stats.get("hf_mean", 0.0)),
                    float(stats.get("color_diff_mean", 0.0)),
                    float(stats.get("faces_total", 0.0)),
                    float(stats.get("faces_frame_ratio", 0.0)),
                ]
                X.append(feats)
                y.append(label)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=os.path.join("models","video_model.onnx"))
    args = ap.parse_args()
    X, y = collect_features(args.data)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)
    clf = GradientBoostingClassifier()
    clf.fit(Xtr, ytr)
    pr = clf.predict_proba(Xte)[:,1]
    acc = accuracy_score(yte, clf.predict(Xte)) if len(np.unique(y))>1 else 1.0
    auc = roc_auc_score(yte, pr) if len(np.unique(y))>1 else 1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    onnx_model = convert_sklearn(clf, initial_types=[("input", FloatTensorType([None, X.shape[1]]))])
    with open(args.out, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print({"samples": int(X.shape[0]), "features": int(X.shape[1]), "acc": float(acc), "auc": float(auc), "onnx": args.out})

if __name__ == "__main__":
    main()
