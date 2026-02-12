import os
import numpy as np

def load_onnx(path):
    try:
        import onnxruntime as ort
    except Exception:
        return None
    if not os.path.isfile(path):
        return None
    try:
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        return sess
    except Exception:
        return None

def run_onnx(sess, features):
    try:
        inputs = {}
        in_name = sess.get_inputs()[0].name
        arr = np.asarray(features, dtype=np.float32).reshape(1, -1)
        inputs[in_name] = arr
        out = sess.run(None, inputs)
        val = float(out[0].ravel()[0])
        return max(0.0, min(val, 1.0))
    except Exception:
        return None
