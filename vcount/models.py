"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort
import psutil

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    """Resolve thread count (defaulting to physical cores) and configure OpenCV threads."""
    n = num_threads if num_threads > 0 else (psutil.cpu_count(logical=False) or os.cpu_count() or 4)
    cv2.setNumThreads(n)
    return n


def _session_options(num_threads):
    """Configure ORT for sequential execution with physical-core intra-op parallelism."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return so


def _session(path, num_threads):
    return ort.InferenceSession(str(path), sess_options=_session_options(num_threads),
                                providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"],
                        sess_options=_session_options(n))
    embedder = Embedder(_session(cfg["models"]["recognizer"], n))
    return detector, embedder
