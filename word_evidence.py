"""Predict English content words present in a signed clip."""

import re

import numpy as np
import torch
from torch import nn

from sentence_features import FEATURE_DIM, SCHEMA, features
from signlight import ARTIFACTS


EVIDENCE_PATH = ARTIFACTS / "sentence_word_evidence.pt"
FRAMES = 16
STOP_WORDS = frozenset((
    "about above after again all also an and any are as at be been before being but by can could didn't do does "
    "doing don't down each for from get go going got had has have having here how i i'm if in into is it it's just "
    "let like little make may me might more most much must my need no not now of off okay on once one only or other "
    "our out over really said same say see shall she should so some still take tell than that that's the their them "
    "then there these they thing things think this those through to too under up us use using very want was we we're "
    "were what when where which while who will with would you you're your".split()
))


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold())


def content_words(text):
    return {word for word in words(text) if len(word) >= 3 and word not in STOP_WORDS}


def sample_frames(clip):
    """Average frames in equal-duration windows and retain landmark visibility."""
    frames = np.asarray(clip, dtype=np.float32).reshape(-1, FEATURE_DIM // 3, 3)
    boundaries = np.linspace(0, len(frames), FRAMES + 1, dtype=int)
    features = np.empty((FRAMES, FEATURE_DIM), dtype=np.float32)
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        window = frames[start:max(start + 1, end)]
        summed = window.sum(axis=0)
        summed[:, :2] /= np.maximum(summed[:, 2:], 1)
        summed[:, 2] /= len(window)
        features[i] = summed.ravel()
    return features


def from_wholebody(clip, aspect):
    """Map COCO WholeBody landmarks to the pose and hand inputs used in training."""
    pose = np.zeros((len(clip), 128, 3), dtype=np.float32)
    mask = np.zeros(pose.shape[:2], dtype=bool)
    source_points = [0, *range(5, 13), *range(91, 133)]
    target_points = [0, *range(11, 17), 23, 24, *range(33, 75)]
    pose[:, target_points, :2] = clip[:, source_points, :2]
    mask[:, target_points] = clip[:, source_points, 2] > .35
    return features(pose, mask, 1.0, aspect)


class WordEvidence(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.input = nn.Linear(FEATURE_DIM, 96)
        self.temporal = nn.Sequential(
            nn.Conv1d(96, 96, 3, padding=1), nn.GELU(),
            nn.Conv1d(96, 96, 3, padding=1), nn.GELU()
        )
        self.output = nn.Sequential(nn.Linear(192, 192), nn.GELU(), nn.Dropout(.25), nn.Linear(192, vocabulary))

    def forward(self, frames):
        state = nn.functional.gelu(self.input(frames).transpose(1, 2))
        state = state + self.temporal(state)
        return self.output(torch.cat((state.amax(dim=2), state.mean(dim=2)), dim=1))


class EvidenceScorer:
    def __init__(self, path=EVIDENCE_PATH):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["schema"] != SCHEMA:
            raise ValueError("Word evidence uses another feature schema.")
        self.positions = {word: i for i, word in enumerate(checkpoint["words"])}
        self.network = WordEvidence(len(self.positions))
        self.network.load_state_dict(checkpoint["state"])
        self.network.eval()
        self.prior = checkpoint["prior"]

    @torch.inference_mode()
    def predict(self, clip):
        sample = torch.from_numpy(sample_frames(clip)).unsqueeze(0)
        return (self.network(sample)[0] - self.prior).clamp(-3, 3)

    def score(self, evidence, candidates):
        result = []
        for caption in candidates:
            indices = sorted(self.positions[word] for word in content_words(caption) if word in self.positions)
            result.append(float(evidence[indices].sum()) / (len(indices) + 1) if indices else 0.0)
        return result
