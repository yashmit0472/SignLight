"""Train the Signlight neural classifier and export its weights and evaluation."""

import argparse
from copy import deepcopy

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from signlight import (
    ARTIFACTS, DATA_PATH, FEATURE_COUNT, FEATURE_VERSION, LABELS, MODEL_PATH,
    Classifier, write_json,
)


CLASSES = np.arange(len(LABELS))
ACCEPTANCE = 0.80


def augment(features, random):
    poses = features.reshape(-1, 21, 3).copy()
    angles = random.uniform(-0.14, 0.14, size=(len(poses), 1)).astype(np.float32)
    x, y = poses[:, :, 0].copy(), poses[:, :, 1].copy()
    poses[:, :, 0] = x * np.cos(angles) - y * np.sin(angles)
    poses[:, :, 1] = x * np.sin(angles) + y * np.cos(angles)
    poses[:, 1:] += random.normal(0, 0.012, size=poses[:, 1:].shape).astype(np.float32)
    return poses.reshape(-1, FEATURE_COUNT)


def evaluate(probabilities, labels):
    labels = np.asarray(labels)
    predictions = probabilities.argmax(axis=1)
    accepted = probabilities.max(axis=1) >= ACCEPTANCE
    return {
        "samples": len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(labels, probabilities, labels=CLASSES)),
        "coverage_at_80_percent": float(accepted.mean()),
        "accuracy_at_80_percent": (
            float(accuracy_score(labels[accepted], predictions[accepted])) if accepted.any() else None
        ),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=CLASSES).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=CLASSES, target_names=LABELS, output_dict=True, zero_division=0
        ),
    }


def train(epochs, seed):
    if not DATA_PATH.is_file():
        raise SystemExit("Prepared data is missing. Run prepare.py first.")
    with np.load(DATA_PATH, allow_pickle=False) as data:
        if data["feature_version"].item() != FEATURE_VERSION:
            raise SystemExit("Prepared data has an older feature format. Run prepare.py again.")
        x_train, y_train = data["x_train"], data["y_train"]
        x_val, y_val = data["x_validation"], data["y_validation"]
        x_test, y_test = data["x_test"], data["y_test"]
    scaler = StandardScaler().fit(x_train)
    validation = scaler.transform(x_val)
    random = np.random.default_rng(seed)
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu", batch_size=128,
        learning_rate_init=0.001, alpha=0.001, random_state=seed,
    )
    history = []
    best, best_loss, best_epoch = None, float("inf"), 0
    with threadpool_limits(limits=2):
        for epoch in range(1, epochs + 1):
            mixed = np.concatenate((x_train, augment(x_train, random)))
            model.partial_fit(scaler.transform(mixed), np.tile(y_train, 2), classes=CLASSES)
            probabilities = model.predict_proba(validation)
            loss = float(log_loss(y_val, probabilities, labels=CLASSES))
            accuracy = float(accuracy_score(y_val, probabilities.argmax(axis=1)))
            history.append({"epoch": epoch, "validation_loss": loss, "validation_accuracy": accuracy})
            print(f"Epoch {epoch:02d}/{epochs}  validation loss {loss:.4f}  accuracy {accuracy:.1%}", flush=True)
            if loss < best_loss:
                best, best_loss, best_epoch = deepcopy(model), loss, epoch
            elif epoch - best_epoch >= 8:
                break

    payload = {
        "feature_version": FEATURE_VERSION, "labels": list(LABELS),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "layers": [
            {"weights": w.tolist(), "bias": b.tolist()}
            for w, b in zip(best.coefs_, best.intercepts_)
        ],
    }
    classifier = Classifier(payload)
    validation_probabilities = classifier.probabilities(x_val)
    np.testing.assert_allclose(
        validation_probabilities, best.predict_proba(validation), atol=1e-5, rtol=1e-4
    )
    report = {
        "labels": list(LABELS), "best_epoch": best_epoch, "seed": seed, "history": history,
        "validation": evaluate(validation_probabilities, y_val),
        "test": evaluate(classifier.probabilities(x_test), y_test),
    }
    write_json(ARTIFACTS / "metrics.json", report)
    write_json(MODEL_PATH, payload)
    print(f"External test accuracy {report['test']['accuracy']:.1%}.")
    print(f"Weights saved to {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", default=45, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if not 1 <= args.epochs:
        parser.error("--epochs must be positive")
    train(args.epochs, args.seed)
