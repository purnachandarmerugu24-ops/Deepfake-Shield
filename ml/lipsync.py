import numpy as np
import cv2
import librosa
import mediapipe as mp

def lip_sync_score(video_path, audio_path=None, frames=64):
    cap = cv2.VideoCapture(video_path)
    mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
    mouth_series = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or frames
    idxs = np.linspace(0, max(total-1,0), frames).astype(np.int32)
    cur = 0
    i = 0
    while cap.isOpened() and i < frames:
        ret, frame = cap.read()
        if not ret:
            break
        if cur == idxs[i]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mp_face.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                top = lm[13]
                bottom = lm[14]
                d = np.sqrt((top.x-bottom.x)**2 + (top.y-bottom.y)**2)
                mouth_series.append(d)
            else:
                mouth_series.append(0.0)
            i += 1
        cur += 1
    cap.release()
    mp_face.close()
    mouth = np.array(mouth_series, dtype=np.float32)
    mouth = (mouth - mouth.mean()) / (mouth.std() + 1e-6)
    if audio_path:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        env = librosa.feature.rms(y=y).ravel()
    else:
        env = mouth
    env = (env - env.mean()) / (env.std() + 1e-6)
    if len(env) < len(mouth):
        pad = len(mouth) - len(env)
        env = np.pad(env, (0,pad), mode="edge")
    else:
        env = env[:len(mouth)]
    c = float(np.clip(np.corrcoef(mouth, env)[0,1], -1.0, 1.0))
    return max(0.0, min((c + 1.0) / 2.0, 1.0))
