"""Train a word classifier from aligned How2Sign signing clips and captions."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from prepare_sentences import INDEX, OUTPUT
from sentence_features import FEATURE_DIM, SCHEMA
from signlight import ARTIFACTS, write_json
from train_sentences import BatchProgress
from word_evidence import EVIDENCE_PATH, FRAMES, WordEvidence, content_words, sample_frames


def features(rows, split, signature):
    destination = OUTPUT / f"evidence-{split}-{signature}.npy"
    if not destination.exists():
        groups = defaultdict(list)
        for i, (name, key, _) in enumerate(rows):
            groups[name].append((i, key))
        with tempfile.TemporaryDirectory(dir=OUTPUT) as work:
            temporary = Path(work) / destination.name
            output = np.lib.format.open_memmap(
                temporary, mode="w+", dtype=np.float16, shape=(len(rows), FRAMES, FEATURE_DIM)
            )
            progress = BatchProgress(f"Preparing {split} landmarks", len(groups))
            for number, (name, items) in enumerate(groups.items(), 1):
                with np.load(OUTPUT / name, allow_pickle=False) as shard:
                    for i, key in items:
                        output[i] = sample_frames(shard[key])
                progress.show(number)
            output.flush()
            del output
            temporary.replace(destination)
    return np.load(destination, mmap_mode="r", allow_pickle=False)


def labels(rows, vocabulary):
    result = torch.zeros((len(rows), len(vocabulary)), dtype=torch.bool)
    for i, (_, _, caption) in enumerate(rows):
        indexes = [vocabulary[word] for word in content_words(caption) if word in vocabulary]
        result[i, indexes] = True
    return result


def batches(features, targets, indices, loss, model, stage, optimizer=None):
    training = optimizer is not None
    model.train(training)
    progress = BatchProgress(stage, (len(indices) + 127) // 128)
    total = 0.0
    with torch.set_grad_enabled(training):
        for number, start in enumerate(range(0, len(indices), 128), 1):
            subset = indices[start:start + 128]
            frames = torch.from_numpy(features[subset].astype(np.float32))
            expected = targets[subset].float()
            if training:
                frames *= (torch.rand((*frames.shape[:2], 1)) > .07)
                optimizer.zero_grad(set_to_none=True)
            scores = model(frames)
            value = loss(scores, expected)
            if training:
                value.backward()
                optimizer.step()
            total += float(value.detach()) * len(subset)
            progress.show(number)
    return total / len(indices)


def train(epochs):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    random = np.random.default_rng(42)
    manifest = INDEX.read_bytes()
    signature = hashlib.sha256(manifest).hexdigest()[:12]
    index = json.loads(manifest)
    if index["schema"] != SCHEMA:
        raise ValueError("Prepared clips use another feature schema.")
    splits = index["splits"]
    counts = Counter(word for _, _, text in splits["train"] for word in content_words(text))
    vocabulary = {word: i for i, word in enumerate(word for word, n in counts.most_common(768) if n >= 25)}
    if not vocabulary:
        raise ValueError("The training set is too small to learn content words.")
    x = {split: features(splits[split], split, signature) for split in ("train", "validation")}
    y = {split: labels(splits[split], vocabulary) for split in x}
    prevalence = y["train"].float().mean(dim=0).clamp(.001, .999)
    positive_weight = ((1 - prevalence) / prevalence).sqrt().clamp(1, 8)
    prior = torch.logit(prevalence) + positive_weight.log()
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    baseline = float(loss(prior.expand_as(y["validation"]), y["validation"].float()))
    model = WordEvidence(len(vocabulary))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=.5)
    best, best_epoch, history = float("inf"), 0, []
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as work:
        candidate = Path(work) / EVIDENCE_PATH.name
        for epoch in range(1, epochs + 1):
            label = f"Epoch {epoch}/{epochs}"
            train_loss = batches(x["train"], y["train"], random.permutation(len(x["train"])),
                                 loss, model, f"{label} training", optimizer)
            validation_loss = batches(x["validation"], y["validation"], np.arange(len(x["validation"])),
                                      loss, model, f"{label} validation")
            history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
            schedule.step(validation_loss)
            print(f"{label}  train {train_loss:.4f}  validation {validation_loss:.4f}", flush=True)
            if validation_loss < best - .00005:
                best, best_epoch = validation_loss, epoch
                torch.save({"schema": SCHEMA, "words": list(vocabulary), "state": model.state_dict(),
                            "prior": prior, "manifest_sha": signature}, candidate)
            elif epoch - best_epoch >= 5:
                break
        candidate.replace(EVIDENCE_PATH)
    write_json(ARTIFACTS / "sentence_word_evidence_metrics.json", {
        "training_clips": len(x["train"]), "validation_clips": len(x["validation"]),
        "vocabulary": len(vocabulary), "best_epoch": best_epoch,
        "validation_loss": best, "prior_loss": baseline, "history": history,
    })
    print(f"Word model validation loss: {best:.4f}. Frequency-only baseline: {baseline:.4f}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.epochs)
