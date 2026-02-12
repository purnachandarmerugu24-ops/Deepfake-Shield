import numpy as np
import cv2

def analyze_video_full(path, max_frames=60):
    cap = cv2.VideoCapture(path)
    scores = []
    prev_gray = None
    count = 0
    hf_energy = []
    color_diff = []
    faces_total = 0
    frames_with_faces = 0
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            diff_score = float(np.mean(diff))
        else:
            diff_score = 0.0
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        hf = np.mean(np.abs(fshift))
        hf_energy.append(float(hf))
        b, g, r = cv2.split(frame)
        cd = float(np.mean(np.abs(r.astype(np.float32) - g.astype(np.float32))) + np.mean(np.abs(r.astype(np.float32) - b.astype(np.float32))))
        color_diff.append(cd)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        faces_total += len(faces)
        if len(faces) > 0:
            frames_with_faces += 1
        combined = (blur * 0.6) + (diff_score * 0.4)
        scores.append(combined)
        prev_gray = gray
        count += 1
    cap.release()
    if not scores:
        return 0.3, {"frames": 0}
    avg = float(np.mean(scores))
    hf_mean = float(np.mean(hf_energy)) if hf_energy else 0.0
    color_mean = float(np.mean(color_diff)) if color_diff else 0.0
    stats = {
        "frames": count,
        "blur_mean": float(np.mean(scores)),
        "hf_mean": hf_mean,
        "color_diff_mean": color_mean,
        "faces_total": int(faces_total),
        "faces_frame_ratio": float(frames_with_faces / count) if count else 0.0
    }
    score = np.mean([avg / 150.0, hf_mean / 1e6, color_mean / 200.0])
    return min(float(score), 1.0), stats

def stream_video_progress(path, max_frames=60):
    cap = cv2.VideoCapture(path)
    prev_gray = None
    processed = 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    collected = []
    while cap.isOpened() and processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            diff_score = float(np.mean(diff))
        else:
            diff_score = 0.0
        val = (blur * 0.6) + (diff_score * 0.4)
        collected.append(val / 150.0)
        prev_gray = gray
        processed += 1
        prog_base = total if total > 0 else max_frames
        yield {
            "progress": min(int(processed * 100 / prog_base), 100),
            "partial_score": min(float(val / 150.0), 1.0)
        }
    cap.release()
    final = float(np.mean(collected)) if collected else 0.3
    yield {"progress": 100, "final_score": min(final, 1.0)}
