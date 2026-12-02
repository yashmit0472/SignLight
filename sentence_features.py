"""Shared video landmark representation for How2Sign and the webcam."""

import numpy as np

from signlight import ARTIFACTS


FACE_POINTS = (1, 2, 4, 5, 6, 14, 17, 33, 55, 61, 63, 65, 66, 70, 78, 84, 87, 88,
               91, 95, 105, 107, 133, 144, 146, 153, 158, 160, 178, 181, 263, 285, 291,
               293, 295, 296, 300, 308, 314, 317, 318, 321, 324, 334, 336, 362, 373,
               375, 380, 385, 387, 402, 405)
SELECTED = np.r_[0, 11:17, 23:25, 33:128]
FEATURE_DIM = len(SELECTED) * 3
FPS = 10
MIN_FRAMES = 10
MAX_FRAMES = 180
SCHEMA = "how2sign-body-hands-face-10hz-v1"
POSE_PATH = ARTIFACTS / "pose_landmarker_lite.task"
FACE_PATH = ARTIFACTS / "face_landmarker.task"
SENTENCE_MODEL = ARTIFACTS / "sentences.pt"


def features(points, mask, width, height):
    """Map normalized image coordinates to shoulder-relative xy and a visibility bit."""
    xy = np.asarray(points[..., :2], dtype=np.float32).copy()
    visible = np.asarray(mask, dtype=bool) & np.isfinite(xy).all(axis=-1)
    xy[~visible] = 0
    xy[..., 1] *= height / width
    center = (xy[..., 11, :] + xy[..., 12, :]) / 2
    scale = np.linalg.norm(xy[..., 11, :] - xy[..., 12, :], axis=-1)
    valid_body = visible[..., 11] & visible[..., 12] & (scale > 0.025)
    relative = (xy[..., SELECTED, :] - center[..., None, :]) / np.maximum(scale[..., None, None], .025)
    have = visible[..., SELECTED] & valid_body[..., None]
    result = np.concatenate((np.where(have[..., None], relative.clip(-5, 5), 0), have[..., None]), axis=-1)
    return result.reshape(*xy.shape[:-2], FEATURE_DIM).astype(np.float32)


def resample(values, times):
    """Sample at a fixed rate with a missing-data frame during camera dropouts."""
    seconds = np.asarray(times, dtype=np.float64)
    targets = np.arange(seconds[0], seconds[-1] + 1e-6, 1 / FPS)[:MAX_FRAMES]
    right = np.searchsorted(seconds, targets).clip(0, len(seconds) - 1)
    left = (right - 1).clip(0, len(seconds) - 1)
    indices = np.where(targets - seconds[left] <= seconds[right] - targets, left, right)
    frames = values[indices].copy()
    frames[np.abs(seconds[indices] - targets) > .22] = 0
    return frames


def landmark_motion(points):
    """Return robust travel over time for at least six visible observations."""
    travel = 0.0
    for point in points.transpose(1, 0, 2):
        valid = point[:, 2] > .35
        if valid.sum() >= 6:
            low, high = np.percentile(point[valid, :2], [10, 90], axis=0)
            travel = max(travel, float(np.linalg.norm(high - low)))
    return travel


def webcam_hand_motion(frames):
    tips = [0, 4, 8, 12, 16, 20]
    tracks = frames.reshape(len(frames), -1, 3)
    return landmark_motion(tracks[:, [start + tip for start in (9, 30) for tip in tips]])


class WebcamLandmarks:
    def __init__(self, hand_path):
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=base(model_asset_path=str(POSE_PATH)))
        )
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=base(model_asset_path=str(hand_path)), num_hands=2)
        )
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(base_options=base(model_asset_path=str(FACE_PATH)))
        )

    def detect(self, rgb):
        mp = self.mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        points = np.zeros((128, 3), dtype=np.float32)
        visible = np.zeros(128, dtype=bool)
        pose = self.pose.detect(image).pose_landmarks
        if pose:
            points[:33] = [(p.x, p.y, p.z) for p in pose[0]]
            visible[:33] = [(p.visibility or 0) >= .5 for p in pose[0]]
        hands = self.hands.detect(image)
        slots = {}
        for hand, categories in zip(hands.hand_landmarks, hands.handedness):
            wrist = np.array([hand[0].x, hand[0].y])
            side = categories[0].category_name
            if visible[15] and visible[16]:
                side = min(("Left", "Right"), key=lambda name:
                           np.linalg.norm(wrist - points[15 if name == "Left" else 16, :2]))
            slot = 33 if side == "Left" else 54
            if slot in slots:
                slot = 54 if slot == 33 else 33
            slots[slot] = hand
            points[slot:slot + 21] = [(p.x, p.y, p.z) for p in hand]
            visible[slot:slot + 21] = True
        face = self.face.detect(image).face_landmarks if pose else []
        if face:
            points[75:] = [(face[0][i].x, face[0][i].y, face[0][i].z) for i in FACE_POINTS]
            visible[75:] = True
        height, width = rgb.shape[:2]
        frame = features(points, visible, width, height)
        triples = frame.reshape(-1, 3)
        wrists = triples[[9, 30]]
        active = bool(np.any((wrists[:, 2] > 0) & (wrists[:, 1] < 1.3)))
        found = [points[start:start + 21, :2].tolist() for start in slots]
        return frame, found, active, bool(triples[1, 2])
