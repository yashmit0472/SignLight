"""Selective whole-phrase recognition for a fixed, documented ASL vocabulary."""

import numpy as np

from signlight import ARTIFACTS


PHRASE_MODEL = ARTIFACTS / "known_phrases.npz"
TIMESTEPS = 32
POINTS = 48


def epee_points(clip):
    """Read the upper body and verified anatomical left/right hands from Épée."""
    xy = clip[:, [*range(42, 48), *range(42)], :2].copy()
    valid = np.isfinite(xy).all(axis=-1) & (np.abs(xy).sum(axis=-1) > 1e-7)
    xy[..., 1] *= .5625
    return np.concatenate((np.where(valid[..., None], xy, 0), valid[..., None]), axis=-1)


def webcam_points(clip):
    tracks = clip.reshape(len(clip), -1, 3)
    return tracks[:, [*range(1, 7), *range(9, 51)]]


def normalize_points(points):
    pose = points.astype(np.float32, copy=True)
    left, right = pose[:, 0], pose[:, 1]
    widths = np.linalg.norm(left[:, :2] - right[:, :2], axis=1)
    seen = (left[:, 2] > .35) & (right[:, 2] > .35) & (widths > .03)
    if seen.sum() < 4:
        return None
    length = float(np.median(widths[seen]))
    center = (left[:, :2] + right[:, :2]) / 2
    center[~seen] = np.median(center[seen], axis=0)
    pose[..., :2] = (pose[..., :2] - center[:, None]) / length
    pose[..., :2] = (pose[..., :2] * (pose[..., 2:] > .35)).clip(-4, 4)
    return pose


def describe(points):
    """Normalize signer size and retain both wrist placement and handshape."""
    pose = normalize_points(points)
    if pose is None:
        return None
    active = ((pose[:, [6, 27], 2] > .35) & (pose[:, [6, 27], 1] < 1.15)).any(axis=1)
    if active.sum() < 5:
        return None
    indices = np.flatnonzero(active)
    pose = pose[indices[0]:indices[-1] + 1]
    target = np.linspace(0, len(pose) - 1, TIMESTEPS)
    lo, hi = target.astype(int), np.ceil(target).astype(int)
    weight = (target - lo).astype(np.float32)[:, None, None]
    pose = pose[lo] * (1 - weight) + pose[hi] * weight
    return pose


def mirror(pose):
    order = [1, 0, 3, 2, 5, 4, *range(27, 48), *range(6, 27)]
    result = pose[..., order, :].copy()
    result[..., 0] *= -1
    return result


def motion_vectors(pose, placement, handshape):
    body = pose[..., :6, :].copy()
    body[..., :2] *= placement
    body[..., 2] *= .15
    samples = [body.reshape(*body.shape[:-2], -1)]
    for start in (6, 27):
        hand = pose[..., start:start + 21, :]
        wrist = hand[..., 0, :]
        palm = np.linalg.norm(hand[..., [5, 9, 13, 17], :2] - wrist[..., None, :2], axis=-1).mean(axis=-1)
        shape = (hand[..., 1:, :2] - wrist[..., None, :2]) / np.maximum(palm[..., None, None], .11)
        visible = (hand[..., 1:, 2:] > .45) & (wrist[..., None, 2:] > .45)
        shape = np.where(visible, shape.clip(-2.5, 2.5), 0)
        samples.append(wrist * [2 * placement, 2 * placement, .45])
        samples.append((shape * handshape).reshape(*shape.shape[:-2], -1))
        samples.append(visible[..., 0] * (.2 * handshape))
    return np.concatenate(samples, axis=-1).astype(np.float32)


def time_warp(query, templates):
    """Compare each query with templates while allowing different signing speeds."""
    square = (templates ** 2).sum(axis=-1)[..., None] + (query ** 2).sum(axis=-1)[None, None, :]
    costs = np.maximum(square - 2 * (templates @ query.T), 0)
    costs = np.sqrt(costs / query.shape[-1])
    count, steps, _ = costs.shape
    grid = np.full((count, steps + 1, steps + 1), np.inf, dtype=np.float32)
    grid[:, 0, 0] = 0
    for row in range(1, steps + 1):
        for column in range(max(1, row - 7), min(steps, row + 7) + 1):
            previous = np.minimum(grid[:, row - 1, column], grid[:, row, column - 1]) + .025
            grid[:, row, column] = costs[:, row - 1, column - 1] + np.minimum(
                previous, grid[:, row - 1, column - 1]
            )
    return grid[:, -1, -1] / steps


class PhraseRecognizer:
    def __init__(self, templates, labels, captions, placement, handshape, distance=np.inf, margin=0):
        self.templates = motion_vectors(np.concatenate((templates, mirror(templates))), placement, handshape)
        self.labels = np.tile(labels, 2)
        self.captions = captions
        self.placement = placement
        self.handshape = handshape
        self.distance = distance
        self.margin = margin

    def rank(self, pose):
        if pose is None:
            return -1, float("inf"), 0.0
        query = motion_vectors(pose, self.placement, self.handshape)
        distances = time_warp(query, self.templates)
        by_label = np.full(len(self.captions), np.inf)
        np.minimum.at(by_label, self.labels, distances)
        first, second = np.argsort(by_label)[:2]
        distance = float(by_label[first])
        gap = float((by_label[second] - distance) / max(distance, .0001))
        return int(first), distance, gap

    def recognize(self, frames):
        label, distance, margin = self.rank(describe(webcam_points(frames)))
        return self.captions[label] if label >= 0 and distance <= self.distance and margin >= self.margin else ""

    @classmethod
    def load(cls, path=PHRASE_MODEL):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["templates"], data["labels"], data["captions"].tolist(), float(data["placement"]),
                       float(data["handshape"]), float(data["distance"]), float(data["margin"]))
