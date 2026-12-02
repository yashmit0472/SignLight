"""Compare the two installed sentence translators on the same held-out RGB clips."""

import argparse
import csv
import gc
import random
import re
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

import unisign
from sentence_features import SENTENCE_MODEL, WebcamLandmarks, resample
from sentence_model import load_checkpoint, translate_clip
from signlight import ARTIFACTS, DETECTOR_PATH, RAW, write_json
from train_sentences import edit_distance


DATA = RAW / "unisign-test"


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold())


def clips(archives, count):
    with (DATA / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
        labels = {row["SENTENCE_NAME"]: row for row in csv.DictReader(file, delimiter="\t")}
    candidates = []
    for archive in archives:
        for name in archive.namelist():
            label = labels.get(Path(name).stem)
            if label and name.endswith(".mp4") and 2 <= float(label["END"]) - float(label["START"]) <= 8:
                candidates.append((archive, name, label))
    random.Random(42).shuffle(candidates)
    selected = {}
    for archive, name, label in candidates:
        selected.setdefault(label["VIDEO_ID"], (archive, name, label))
    if len(selected) < count:
        raise ValueError(f"Only {len(selected)} distinct held-out videos are available")
    return list(selected.values())[:count]


def read_clip(path, tracker, old_tracker):
    handle = cv2.VideoCapture(str(path))
    fps = handle.get(cv2.CAP_PROP_FPS)
    if not fps:
        handle.release()
        raise ValueError(f"Could not read video {path.name}")
    new, old, times = [], [], []
    index = 0
    pose_seconds = 0
    try:
        while True:
            ok, frame = handle.read()
            if not ok:
                break
            now = index / fps
            index += 1
            if times and now + 1 / (2 * fps) < len(times) / 10:
                continue
            scale = min(1, 640 / max(frame.shape[:2]))
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            start = time.perf_counter()
            new.append(tracker.detect(frame))
            pose_seconds += time.perf_counter() - start
            old.append(old_tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))[0])
            times.append(now)
    finally:
        handle.release()
    return unisign.resample_poses(np.stack(new), times), resample(np.stack(old), times), pose_seconds


def summarize(rows, field):
    refs = [words(row["reference"]) for row in rows]
    predictions = [words(row[field]) for row in rows]
    distance = [edit_distance(ref, pred) for ref, pred in zip(refs, predictions)]
    return {"word_error_rate": sum(distance) / sum(map(len, refs)),
            "exact_matches": sum(ref == pred for ref, pred in zip(refs, predictions)),
            "empty_outputs": sum(not pred for pred in predictions)}


def prepare_clips(count):
    cache = DATA / f"dwpose-comparison-{count}.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return [(str(name), str(ref), data[f"poses_{index}"], data[f"legacy_{index}"], float(elapsed))
                    for index, (name, ref, elapsed) in enumerate(zip(data["names"], data["references"], data["times"]))]
    print("Extracting landmarks from the held-out clips…", flush=True)
    tracker = unisign.PoseTracker()
    prepared = []
    with ZipFile(DATA / "003.zip") as a, ZipFile(DATA / "009.zip") as b, tempfile.TemporaryDirectory() as temp:
        selected = clips((a, b), count)
        old_tracker = WebcamLandmarks(DETECTOR_PATH)
        for number, (archive, name, label) in enumerate(selected, 1):
            path = Path(temp) / "test.mp4"
            path.write_bytes(archive.read(name))
            poses, old_poses, pose_time = read_clip(path, tracker, old_tracker)
            prepared.append((name, label["SENTENCE"], poses, old_poses, pose_time))
            print(f"{number}/{count} clips tracked", flush=True)
    old_tracker.pose.close()
    old_tracker.hands.close()
    old_tracker.face.close()
    del tracker, old_tracker
    gc.collect()
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        path = Path(temp) / cache.name
        np.savez_compressed(path, names=[item[0] for item in prepared], references=[item[1] for item in prepared],
                            times=[item[4] for item in prepared],
                            **{f"poses_{i}": item[2] for i, item in enumerate(prepared)},
                            **{f"legacy_{i}": item[3] for i, item in enumerate(prepared)})
        path.replace(cache)
    return prepared


def compare(count):
    prepared = prepare_clips(count)
    print("Loading the translation checkpoint…", flush=True)
    translator = unisign.Translator()
    print(f"Comparing {count} held-out clips on {translator.device}.", flush=True)
    old, tokenizer = load_checkpoint(SENTENCE_MODEL)
    rows = []
    for number, (name, reference, poses, old_poses, pose_time) in enumerate(prepared, 1):
        start = time.perf_counter()
        candidate = translator.translate(poses)
        translation_time = time.perf_counter() - start
        baseline = translate_clip(old, tokenizer, old_poses)
        rows.append({
            "clip": name, "reference": reference, "baseline": baseline, "unisign": candidate,
            "translation_seconds": translation_time, "pose_seconds": pose_time, "pose_frames": len(old_poses),
        })
        print(f"{number}/{count}  {name}\n  Reference: {reference}\n"
              f"  Legacy: {baseline}\n  Uni-Sign: {candidate} ({translation_time:.2f}s)", flush=True)
    report = {"clips": count, "device": str(translator.device),
              "baseline": summarize(rows, "baseline"), "unisign": summarize(rows, "unisign"),
              "median_translation_seconds": float(np.median([row["translation_seconds"] for row in rows])),
              "examples": rows}
    write_json(ARTIFACTS / "unisign_comparison.json", report)
    print({key: value for key, value in report.items() if key != "examples"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=int, default=8)
    args = parser.parse_args()
    if args.clips <= 0:
        parser.error("--clips must be positive")
    compare(args.clips)
