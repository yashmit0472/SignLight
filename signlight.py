"""Paths, preprocessing, and the inference format shared by Signlight."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DETECTOR_PATH = ARTIFACTS / "hand_landmarker.task"
MODEL_PATH = ARTIFACTS / "classifier.json"
DATA_PATH = PROCESSED / "landmarks.npz"
LABELS = tuple("ABCDEFGHIKLMNOPQRSTUVWXY")
FEATURE_COUNT = 63
FEATURE_VERSION = "wrist-palm-handedness-v1"

DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/grassknoted/asl-alphabet?datasetVersionNumber=1"
EVALUATION_URL = "https://www.kaggle.com/api/v1/datasets/download/danrasband/asl-alphabet-test?datasetVersionNumber=1"


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, checksum):
    if destination.is_file() and (checksum is None or md5(destination) == checksum):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "Signlight/1.0"})
    print(f"Downloading {destination.name}…", flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        if checksum is not None and md5(temporary) != checksum:
            raise ValueError(f"Checksum mismatch for {destination.name}")
        temporary.replace(destination)


def ensure_detector():
    download(DETECTOR_URL, DETECTOR_PATH, "15318430ea3851670fe9914116a9cfad")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, allow_nan=False, separators=(",", ":"))
        except Exception:
            handle.close()
            temporary.unlink()
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def make_detector():
    import mediapipe as mp

    return mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(DETECTOR_PATH)),
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
        )
    )


def detect_hand(detector, rgb_frame):
    import mediapipe as mp

    height, width = rgb_frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(image)
    if not result.hand_landmarks or not result.handedness:
        return None, None
    points = np.asarray(
        [(p.x, p.y, p.z) for p in result.hand_landmarks[0]], dtype=np.float32
    )
    handedness = result.handedness[0][0].category_name
    return points, normalize(points, width, height, handedness)


def normalize(points, width, height, handedness):
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return None
    centered = (points - points[0]) * np.array([1, height / width, 1], dtype=np.float32)
    palm_size = float(np.linalg.norm(centered[[5, 9, 13, 17]], axis=1).mean())
    if palm_size < 0.005:
        return None
    if handedness == "Left":
        centered[:, 0] *= -1
    return (centered / palm_size).reshape(FEATURE_COUNT)


class Classifier:
    def __init__(self, payload):
        if payload["feature_version"] != FEATURE_VERSION or payload["labels"] != list(LABELS):
            raise ValueError("Classifier uses an incompatible feature format")
        self.mean = np.asarray(payload["mean"], dtype=np.float32)
        self.scale = np.asarray(payload["scale"], dtype=np.float32)
        self.layers = [
            (np.asarray(layer["weights"], dtype=np.float32), np.asarray(layer["bias"], dtype=np.float32))
            for layer in payload["layers"]
        ]
        incoming = FEATURE_COUNT
        for weights, bias in self.layers:
            if bias.ndim != 1 or weights.shape != (incoming, bias.size):
                raise ValueError("Invalid classifier layer dimensions")
            incoming = bias.size
        if (
            not self.layers or incoming != len(LABELS)
            or self.mean.shape != (FEATURE_COUNT,) or self.scale.shape != (FEATURE_COUNT,)
            or np.any(self.scale <= 0)
            or not all(np.isfinite(values).all() for pair in self.layers for values in pair)
            or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all()
        ):
            raise ValueError("Invalid classifier parameters")

    def probabilities(self, features):
        activations = (features - self.mean) / self.scale
        for weights, bias in self.layers[:-1]:
            activations = np.maximum(activations @ weights + bias, 0)
        weights, bias = self.layers[-1]
        logits = activations @ weights + bias
        exponentials = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exponentials / exponentials.sum(axis=-1, keepdims=True)

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding="utf-8")))
