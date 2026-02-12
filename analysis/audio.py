import numpy as np
import librosa

def analyze_audio_full(path):
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
        duration = len(y) / float(sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        zcr = librosa.feature.zero_crossing_rate(y=y)
        spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        stats = {
            "duration": float(duration),
            "mfcc_mean": float(np.mean(np.abs(mfcc))),
            "zcr_mean": float(np.mean(zcr)),
            "centroid_mean": float(np.mean(spec_centroid)),
            "rolloff_mean": float(np.mean(rolloff)),
            "chroma_var": float(np.var(chroma)),
        }
        score = np.mean([
            stats["mfcc_mean"] / 120.0,
            stats["zcr_mean"] * 5.0,
            stats["centroid_mean"] / 4000.0,
            stats["rolloff_mean"] / 6000.0,
            min(stats["chroma_var"], 5.0) / 5.0
        ])
        return min(float(score), 1.0), stats
    except Exception:
        stats = {
            "duration": 0.0,
            "mfcc_mean": 0.0,
            "zcr_mean": 0.0,
            "centroid_mean": 0.0,
            "rolloff_mean": 0.0,
            "chroma_var": 0.0,
        }
        return 0.0, stats

def stream_audio_progress(path, steps=20):
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
        total = len(y)
        chunk = max(total // steps, 1)
        collected = []
        for i in range(0, total, chunk):
            seg = y[i:i+chunk]
            if len(seg) == 0:
                continue
            mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
            z = librosa.feature.zero_crossing_rate(y=seg)
            val = float(np.mean(np.abs(mfcc))) / 120.0 + float(np.mean(z)) * 5.0
            collected.append(val)
            yield {
                "progress": min(int((i + len(seg)) * 100 / total), 100),
                "partial_score": min(val, 1.0)
            }
        final = float(np.mean(collected)) if collected else 0.3
        yield {"progress": 100, "final_score": min(final, 1.0)}
    except Exception:
        yield {"progress": 100, "final_score": 0.3}
