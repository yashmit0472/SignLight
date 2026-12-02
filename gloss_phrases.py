"""Recognize supported phrases with a sequence model trained on individual ASL signs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from known_phrases import motion_vectors, normalize_points, webcam_points
from signlight import ARTIFACTS


GLOSS_MODEL = ARTIFACTS / "known_phrases_gloss.pt"
RATE = 15
WIDTH = 96


def sequence(pose):
    vectors = motion_vectors(pose, 1.25, .65)
    # Keep the signer's wrist placement, handshapes and the change between samples.
    return np.concatenate((vectors, np.diff(vectors, axis=0, prepend=vectors[:1]) * .5), axis=1)


class GlossNetwork(nn.Module):
    def __init__(self, inputs, vocabulary):
        super().__init__()
        self.input = nn.Conv1d(inputs, WIDTH, 3, padding=1)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.GELU(), nn.Conv1d(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation),
                          nn.Dropout(.18))
            for dilation in (1, 2, 4)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in self.layers)
        self.output = nn.Conv1d(WIDTH, vocabulary, 1)

    def forward(self, samples):
        hidden = self.input(samples.transpose(1, 2))
        for norm, layer in zip(self.norms, self.layers):
            hidden = hidden + layer(norm(hidden.transpose(1, 2)).transpose(1, 2))
        return self.output(F.gelu(hidden)).transpose(1, 2)


class GlossPhrases:
    def __init__(self, model, captions, variants, costs=None):
        self.network = model.eval()
        self.captions = captions
        self.labels = np.asarray([label for label, _ in variants])
        self.lengths = torch.tensor([len(target) for _, target in variants], dtype=torch.long)
        self.tokens = torch.tensor([token for _, target in variants for token in target], dtype=torch.long)
        self.costs = costs

    @torch.inference_mode()
    def rank(self, vectors):
        if vectors is None or len(vectors) < 8:
            return -1, float("inf"), 0.0
        features = torch.from_numpy(vectors).unsqueeze(0)
        output = self.network(features).log_softmax(-1)[0]
        emissions = output[:, None].expand(-1, len(self.lengths), -1).contiguous()
        values = F.ctc_loss(emissions, self.tokens, torch.full_like(self.lengths, len(output)),
                            self.lengths, reduction="none")
        scores = (values / self.lengths.pow(.65)).numpy()
        by_label = np.full(len(self.captions), np.inf)
        np.minimum.at(by_label, self.labels, scores)
        best, second = np.argsort(by_label)[:2]
        if not np.isfinite(by_label[best]):
            return -1, float("inf"), 0.0
        return int(best), float(by_label[best]), float(by_label[second] - by_label[best])

    def recognize(self, frames):
        pose = normalize_points(webcam_points(frames))
        if pose is None:
            return ""
        indices = np.rint(np.linspace(0, len(pose) - 1, round(len(pose) * 1.5))).astype(int)
        label, cost, gap = self.rank(sequence(pose[indices]))
        threshold, margin = self.costs
        return self.captions[label] if label >= 0 and cost <= threshold and gap >= margin else ""

    @classmethod
    def load(cls, path=GLOSS_MODEL):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = GlossNetwork(saved["inputs"], saved["vocabulary"])
        model.load_state_dict(saved["state"])
        return cls(model, saved["captions"], saved["variants"], saved["costs"])
