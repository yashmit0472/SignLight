"""Train and validate whole-phrase recognition using timestamped sign labels."""

import argparse
import json
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from gloss_phrases import GLOSS_MODEL, RATE, GlossNetwork, GlossPhrases, sequence
from known_phrases import epee_points, mirror, normalize_points
from prepare_known_phrases import ROOT
from signlight import ARTIFACTS, write_json
from train_known_phrases import metrics
from train_sentences import BatchProgress


def read_pose(clip, step):
    points = np.load(ROOT / "keypoints" / f"{clip}.npy", allow_pickle=False)
    return normalize_points(epee_points(points[::step]))


def supervised(rows, vocabulary):
    clips = []
    for row in rows:
        pose = read_pose(row["clip_id"], max(1, round(row["fps"] / RATE)))
        if pose is None:
            continue
        segments = [item for item in row["segments"] if item["end"] > item["start"]]
        if not segments:
            continue
        first = max(0, int(segments[0]["start"] * RATE) - 6)
        end = min(len(pose), round(segments[-1]["end"] * RATE) + 7)
        if end - first < 8:
            continue
        frames = np.zeros(end - first, dtype=np.int64)
        tokens = []
        for item in segments:
            token = vocabulary.get(item["gloss"], 1)
            start = max(0, round(item["start"] * RATE) - first)
            stop = min(len(frames), max(start + 1, round(item["end"] * RATE) - first))
            frames[start:stop] = token
            tokens.append(token)
        if len(frames) >= len(tokens) * 2:
            body = pose[first:end]
            clips.append((sequence(body), sequence(mirror(body)), frames, tokens))
    return clips


def validation_samples(rows, remap):
    values = []
    for name, label in rows:
        if label >= 0 and label not in remap:
            continue
        # Use a 10 Hz input like the live camera and restore it to the model's rate.
        pose = read_pose(name, 3)
        if pose is not None:
            indices = np.rint(np.linspace(0, len(pose) - 1, round(len(pose) * 1.5))).astype(int)
            pose = pose[indices]
        values.append((sequence(pose) if pose is not None else None, remap.get(label, -1)))
    return values


def train_epoch(model, optimizer, data, weights, random, epoch):
    order = random.permutation(len(data))
    progress = BatchProgress(f"Gloss model epoch {epoch}", (len(order) + 23) // 24)
    model.train()
    total = 0
    for number, start in enumerate(range(0, len(order), 24), 1):
        items = [data[i] for i in order[start:start + 24]]
        values = [torch.from_numpy(item[random.integers(2)].copy()) for item in items]
        inputs = pad_sequence(values, batch_first=True)
        inputs *= torch.empty(len(items), 1, inputs.shape[-1]).uniform_(.87, 1.13)
        inputs += torch.randn_like(inputs) * .012
        targets = pad_sequence([torch.from_numpy(item[2]) for item in items], batch_first=True, padding_value=-100)
        lengths = torch.tensor([len(item[2]) for item in items])
        target_lengths = torch.tensor([len(item[3]) for item in items])
        tokens = torch.tensor([label for item in items for label in item[3]])
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        frame_loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=-100, weight=weights)
        ctc = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), tokens, lengths, target_lengths, zero_infinity=True)
        loss = .60 * frame_loss + .40 * ctc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        optimizer.step()
        total += float(loss.detach()) * len(items)
        progress.show(number)
    return total / len(data)


def fit(epochs):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    random = np.random.default_rng(42)
    data = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
    names = json.loads((ROOT / "gloss-training.json").read_text(encoding="utf-8"))
    annotations = [json.loads((ROOT / "annotations" / f"{name}.json").read_text(encoding="utf-8")) for name in names]
    counts = Counter(segment["gloss"] for row in annotations for segment in row["segments"])
    vocabulary = {word: i + 2 for i, word in enumerate(word for word, count in counts.most_common() if count >= 3)}
    examples = supervised(annotations, vocabulary)
    if not examples:
        raise ValueError("No usable supervised sign clips.")
    classes = [i for i, text in enumerate(data["classes"]) if "_" not in text]
    captions = [data["classes"][index] for index in classes]
    remap = {old: new for new, old in enumerate(classes)}
    ids = dict(data["splits"]["train"])
    variants = sorted({(remap[ids[row["clip_id"]]], tuple(vocabulary.get(item["gloss"], 1)
                        for item in row["segments"] if item["end"] > item["start"]))
                       for row in annotations if ids.get(row["clip_id"], -1) in remap and row["segments"]})
    variants = [(label, list(tokens)) for label, tokens in variants if tokens]
    if {label for label, _ in variants} != set(range(len(captions))):
        raise ValueError("A supported phrase has no annotated sign sequence.")
    validations = validation_samples(data["splits"]["validation"], remap)
    inputs, size = examples[0][0].shape[-1], len(vocabulary) + 2
    prior = np.bincount(np.concatenate([item[2] for item in examples]), minlength=size)
    weights = torch.from_numpy((np.median(prior[prior > 0]) / np.maximum(prior, 1)) ** .32).float().clamp(.22, 4)
    model = GlossNetwork(inputs, size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.015)
    best = None
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, optimizer, examples, weights, random, epoch)
        if epoch % 4 and epoch != epochs:
            continue
        recognizer = GlossPhrases(model, captions, variants)
        predictions = [(*recognizer.rank(values), target) for values, target in validations]
        diagnostics = metrics(predictions, np.inf, 0)
        accepted = []
        for distance in np.quantile([row[1] for row in predictions if np.isfinite(row[1])], [.15, .25, .4, .55, .7, .9, 1.]):
            for gap in (0, .25, .5, 1, 1.5, 2, 3):
                outcome = metrics(predictions, distance, gap)
                if outcome["supported_coverage"] >= .2 and outcome["precision_when_accepted"] >= .7:
                    accepted.append((outcome, float(distance), gap))
        print(f"Epoch {epoch}: loss {loss:.3f}, validation top-1 {diagnostics['supported_top1']:.1%}, "
              f"eligible operating points {len(accepted)}", flush=True)
        if accepted:
            outcome, distance, gap = max(accepted, key=lambda x: (x[0]["correct"], x[0]["precision_when_accepted"]))
            rank = (outcome["correct"], outcome["precision_when_accepted"])
            if best is None or rank > best[0]:
                best = rank, deepcopy(model.state_dict()), outcome, distance, gap, epoch
    if best is None:
        write_json(ARTIFACTS / "known_phrases_gloss_metrics.json", {
            "release_eligible": False, "validation": diagnostics, "training_clips": len(examples),
        })
        raise SystemExit("No trained candidate met the minimum precision and coverage on the validation signer.")
    _, state, validation, distance, gap, best_epoch = best
    model.load_state_dict(state)
    recognizer = GlossPhrases(model, captions, variants)
    test = metrics([(*recognizer.rank(values), label) for values, label in
                    validation_samples(data["splits"]["test"], remap)], distance, gap)
    eligible = test["precision_when_accepted"] >= .7 and test["supported_coverage"] >= .2
    report = {"training_clips": len(examples), "glosses": size - 2, "epoch": best_epoch, "phrases": captions,
              "validation": validation, "test": test, "release_eligible": eligible}
    write_json(ARTIFACTS / "known_phrases_gloss_metrics.json", report)
    print(report, flush=True)
    if eligible:
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as staging:
            path = Path(staging) / GLOSS_MODEL.name
            torch.save({"state": state, "inputs": inputs, "vocabulary": size, "captions": captions,
                        "variants": variants, "costs": [distance, gap]}, path)
            path.replace(GLOSS_MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    fit(args.epochs)
