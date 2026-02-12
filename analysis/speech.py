import os

def get_transcript(path):
    try:
        import vosk, json, wave
    except Exception:
        return None
    model_dir = os.environ.get("VOSK_MODEL_DIR", os.path.join("models", "vosk"))
    if not os.path.isdir(model_dir):
        return None
    try:
        wf = wave.open(path, "rb")
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            return None
        model = vosk.Model(model_dir)
        rec = vosk.KaldiRecognizer(model, wf.getframerate())
        text_parts = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                res = rec.Result()
                j = json.loads(res)
                if "text" in j:
                    text_parts.append(j["text"])
        final = rec.FinalResult()
        j = json.loads(final)
        if "text" in j:
            text_parts.append(j["text"])
        transcript = " ".join([t for t in text_parts if t])
        return transcript if transcript.strip() else None
    except Exception:
        return None

def letters_count(text):
    if not text:
        return 0
    return sum(1 for c in text if c.isalpha())
