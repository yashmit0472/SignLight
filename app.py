"""Local webcam inference and the Signlight web interface."""

import argparse
import threading

import cv2
import numpy as np
from flask import Flask, abort, jsonify, make_response, render_template, request

import unisign
from sentence_features import (
    FACE_PATH, FEATURE_DIM, MAX_FRAMES, MIN_FRAMES, POSE_PATH, SENTENCE_MODEL, WebcamLandmarks, resample,
    webcam_hand_motion,
)
from signlight import DETECTOR_PATH, LABELS, MODEL_PATH, Classifier, detect_hand, make_detector


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500_000
lock = threading.Lock()
detector = None
classifier = None
model_revision = None
model_error = None
tracking_lock = threading.Lock()
translation_lock = threading.Lock()
sentence_tracker = None
sentence_revision = None
sentence_checkpoint = None
use_unisign = False
sentence_warming = False


def current_model():
    global classifier, model_revision, model_error
    try:
        revision = MODEL_PATH.stat().st_mtime_ns
    except FileNotFoundError:
        classifier = model_revision = model_error = None
        return None
    if revision != model_revision:
        try:
            classifier = Classifier.load(MODEL_PATH)
            model_error = None
        except (ValueError, OSError, TypeError, KeyError):
            classifier = None
            model_error = "The classifier could not be loaded. Re-run train.py."
        model_revision = revision
    return classifier


@app.after_request
def prevent_api_caching(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def oversized_frame(_error):
    return jsonify(error="Camera frame is too large."), 413


@app.get("/")
def index():
    return render_template("index.html", labels=LABELS)


@app.get("/api/status")
def status():
    with lock:
        ready = current_model() is not None
        return jsonify(detector=DETECTOR_PATH.is_file(), model=ready, error=model_error,
                       sentence_model=use_unisign or SENTENCE_MODEL.is_file(),
                       sentence_detector=sentence_detectors_ready(),
                       sentence_engine="unisign" if use_unisign else "legacy")


def camera_frame():
    if request.mimetype != "image/jpeg":
        abort(make_response(jsonify(error="Expected a JPEG camera frame."), 415))
    frame_bytes = request.get_data(cache=False)
    if not frame_bytes or not frame_bytes.startswith(b"\xff\xd8\xff"):
        abort(make_response(jsonify(error="Camera frame could not be read."), 400))
    frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2]) > 1280:
        abort(make_response(jsonify(error="Camera frame could not be read."), 400))
    return frame


@app.post("/api/predict")
def predict():
    global detector
    rgb = cv2.cvtColor(camera_frame(), cv2.COLOR_BGR2RGB)
    if not DETECTOR_PATH.is_file():
        return jsonify(error="Hand tracking is unavailable. Run prepare.py first."), 503
    with lock:
        if detector is None:
            detector = make_detector()
        model = current_model()
        points, features = detect_hand(detector, rgb)
        probabilities = model.probabilities(features) if model is not None and features is not None else None
        return jsonify(
            landmarks=points[:, :2].tolist() if features is not None else [],
            scores=probabilities.tolist() if probabilities is not None else [],
            labels=LABELS,
            model=model is not None,
        )


def sentence_detectors_ready():
    return use_unisign or all(path.is_file() for path in (DETECTOR_PATH, POSE_PATH, FACE_PATH))


def uni_translator():
    global sentence_checkpoint
    if sentence_checkpoint is None:
        sentence_checkpoint = unisign.Translator()
    return sentence_checkpoint


def warm_unisign():
    try:
        with translation_lock:
            uni_translator()
    except (ImportError, ValueError, RuntimeError, OSError):
        app.logger.exception("Could not warm up Uni-Sign")


@app.post("/api/sentence/frame")
def sentence_frame():
    global sentence_tracker, sentence_warming
    frame = camera_frame()
    if not sentence_detectors_ready():
        return jsonify(error="Sentence tracking assets are missing. Run prepare_sentences.py."), 503
    with tracking_lock:
        if use_unisign:
            try:
                if sentence_tracker is None:
                    sentence_tracker = unisign.PoseTracker()
                points = sentence_tracker.detect(frame)
            except Exception:
                app.logger.exception("Uni-Sign pose tracking failed")
                return jsonify(error="Sentence tracking could not process this frame."), 503
            if not sentence_warming:
                sentence_warming = True
                threading.Thread(target=warm_unisign, daemon=True).start()
            body = bool(np.all(points[[5, 6], 2] > .35))
            shoulder_y = points[[5, 6], 1].mean()
            shoulder_width = abs(points[5, 0] - points[6, 0]) * frame.shape[1] / frame.shape[0]
            tracked = [points[part] for part in unisign.HANDS if points[part, 2].mean() > .35]
            active = body and any(hand[0, 1] < shoulder_y + 1.35 * shoulder_width for hand in tracked)
            return jsonify(features=points.reshape(-1).tolist(), hands=[hand[:, :2].tolist() for hand in tracked],
                           active=active, body=body, model=True, minimum_frames=6)
        if sentence_tracker is None:
            sentence_tracker = WebcamLandmarks(DETECTOR_PATH)
        values, hands, active, body = sentence_tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return jsonify(features=values.round(4).tolist(), hands=hands, active=active,
                   body=body, model=SENTENCE_MODEL.is_file(), minimum_frames=MIN_FRAMES)


@app.post("/api/sentence/translate")
def sentence_translate():
    global sentence_checkpoint, sentence_revision
    if request.mimetype != "application/octet-stream":
        return jsonify(error="Expected a binary landmark clip."), 415
    raw = request.get_data(cache=False)
    features = unisign.FEATURE_DIM if use_unisign else FEATURE_DIM
    minimum = 6 if use_unisign else MIN_FRAMES
    row_size = 4 * (features + 1)
    if len(raw) % row_size or not minimum <= len(raw) // row_size <= MAX_FRAMES:
        return jsonify(error="The landmark clip has an invalid length."), 400
    clip = np.frombuffer(raw, dtype="<f4").reshape(-1, features + 1)
    times = clip[:, 0]
    if not np.isfinite(clip).all() or times[0] != 0 or np.any(np.diff(times) <= 0) or times[-1] > 19:
        return jsonify(error="The landmark clip has invalid timestamps or features."), 400
    if use_unisign:
        frames = unisign.resample_poses(clip[:, 1:].reshape(-1, unisign.POSE_POINTS, 3), times)
        if times[-1] < .8 or unisign.visible_hands(frames).mean() < .35:
            return jsonify(error="Keep your hands and shoulders in view for at least a second."), 422
        if unisign.hand_motion(frames) < .10:
            return jsonify(error="No clear signing motion was detected. Try the phrase again."), 422
        with translation_lock:
            try:
                text = uni_translator().translate(frames)
            except (ImportError, ValueError, RuntimeError, OSError):
                app.logger.exception("Uni-Sign could not translate the clip")
                return jsonify(error="Translation failed. Check the Uni-Sign setup or try a shorter phrase."), 503
        return jsonify(text=text)
    frames = resample(clip[:, 1:], times)
    visible = frames.reshape(len(frames), -1, 3)[:, [9, 30], 2].any(axis=1)
    if len(frames) < MIN_FRAMES or visible.mean() < .35:
        return jsonify(error="Keep your hands and shoulders in view for at least a second."), 422
    if webcam_hand_motion(frames) < .10:
        return jsonify(error="No clear signing motion was detected. Try the phrase again."), 422
    with translation_lock:
        if not SENTENCE_MODEL.is_file():
            return jsonify(error="Train the sentence model before translating clips."), 503
        from sentence_model import load_checkpoint, translate_clip
        import torch

        revision = SENTENCE_MODEL.stat().st_mtime_ns
        if sentence_revision != revision:
            try:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                if device == "cpu":
                    torch.set_num_threads(min(torch.get_num_threads(), 4))
                sentence_checkpoint = load_checkpoint(SENTENCE_MODEL, device)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                return jsonify(error="The sentence model could not be loaded. Re-run train_sentences.py."), 503
            sentence_revision = revision
        text = translate_clip(*sentence_checkpoint, frames)
    return jsonify(text=text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=18080, type=int)
    parser.add_argument("--sentence-engine", choices=("legacy", "unisign"), default="legacy")
    args = parser.parse_args()
    use_unisign = args.sentence_engine == "unisign"
    if use_unisign and not unisign.available():
        parser.error("Uni-Sign assets are missing. Run setup_unisign.py first.")
    app.run(host="127.0.0.1", port=args.port, debug=False)
