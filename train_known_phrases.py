"""Fit a phrase recognizer and test it against signers absent from training."""

import json
import tempfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from known_phrases import PHRASE_MODEL, PhraseRecognizer, describe, epee_points
from prepare_known_phrases import ROOT
from signlight import ARTIFACTS, write_json


def clips(rows, remap):
    for name, label in rows:
        if label >= 0 and label not in remap:
            continue
        raw = np.load(ROOT / "keypoints" / f"{name}.npy", allow_pickle=False)
        yield describe(epee_points(raw)), remap.get(label, -1)


def ranks(model, samples):
    return [(*model.rank(pose), label) for pose, label in samples]


def metrics(predictions, threshold, margin):
    known = [row for row in predictions if row[3] >= 0]
    unknown = [row for row in predictions if row[3] < 0]
    accepted = [row for row in predictions if row[0] >= 0 and row[1] <= threshold and row[2] >= margin]
    correct = sum(label == target for label, _, _, target in accepted)
    return {
        "supported_samples": len(known), "unlisted_samples": len(unknown),
        "supported_top1": sum(label == target for label, _, _, target in known) / len(known),
        "accepted": len(accepted), "correct": correct,
        "precision_when_accepted": correct / len(accepted) if accepted else 0,
        "supported_coverage": sum(row[3] >= 0 for row in accepted) / len(known),
        "unlisted_false_accepts": sum(row[3] < 0 for row in accepted),
    }


def train():
    data = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
    classes = [i for i, text in enumerate(data["classes"]) if "_" not in text]
    captions = [data["classes"][i] for i in classes]
    remap = {old: new for new, old in enumerate(classes)}
    train_rows = [(pose, label) for pose, label in clips(data["splits"]["train"], remap) if pose is not None]
    templates, labels = map(np.asarray, zip(*train_rows))
    if set(labels) != set(range(len(captions))):
        raise ValueError("A supported phrase has no usable training clips.")
    validation = list(clips(data["splits"]["validation"], remap))
    with threadpool_limits(limits=2):
        options = []
        for placement, handshape in ((.6, .5), (1.0, .4), (1.5, .3), (1.0, .8)):
            model = PhraseRecognizer(templates, labels, captions, placement, handshape)
            predictions = ranks(model, validation)
            for distance in np.quantile([row[1] for row in predictions if np.isfinite(row[1])], [.2, .35, .5, .7, .85, 1.]):
                for gap in (0, .02, .05, .08, .12, .18):
                    outcome = metrics(predictions, distance, gap)
                    if (outcome["supported_coverage"] >= .2 and outcome["precision_when_accepted"] >= .7):
                        options.append((outcome, model, float(distance), gap))
            print(f"Validated placement {placement}, handshape {handshape}", flush=True)
        if not options:
            raise SystemExit("No phrase model met the minimum precision and coverage on the validation signer.")
        validation_metrics, model, distance, margin = max(
            options, key=lambda row: (row[0]["precision_when_accepted"], row[0]["correct"])
        )
        test = metrics(ranks(model, clips(data["splits"]["test"], remap)), distance, margin)
    report = {"phrases": captions, "train_examples": len(labels), "validation": validation_metrics, "test": test,
              "release_eligible": test["precision_when_accepted"] >= .7 and test["supported_coverage"] >= .2}
    write_json(ARTIFACTS / "known_phrases_metrics.json", report)
    print(report, flush=True)
    if report["release_eligible"]:
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as staging:
            path = Path(staging) / PHRASE_MODEL.name
            np.savez_compressed(path, templates=templates, labels=labels, captions=captions,
                                placement=model.placement, handshape=model.handshape, distance=distance, margin=margin)
            path.replace(PHRASE_MODEL)


if __name__ == "__main__":
    train()
