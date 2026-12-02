"""Prepare time-aligned How2Sign landmarks for English sentence translation."""

import argparse
import io
import json
import random
import re
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

import numpy as np
import pyarrow.parquet as pq

from sentence_features import FACE_PATH, MAX_FRAMES, MIN_FRAMES, POSE_PATH, SCHEMA, features, resample
from signlight import PROCESSED, RAW, download, ensure_detector, write_json


REVISION = "b542692e3102e7565800216c494a23c4a11551da"
SOURCE = f"https://huggingface.co/datasets/martinctl/how2sign-asl-landmarks/resolve/{REVISION}"
METADATA = RAW / "how2sign" / "metadata.parquet"
OUTPUT = PROCESSED / "sentences"
INDEX = OUTPUT / "index.json"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")
SPLITS = ("train", "validation", "test")


def clean_text(text):
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.replace("\u200b", "").split())


def process_shard(split, filename, rows):
    package = OUTPUT / split / PurePosixPath(filename).name
    package.parent.mkdir(parents=True, exist_ok=True)
    if package.exists():
        with np.load(package, allow_pickle=False) as data:
            return [(key, str(text)) for key, text in zip(data["keys"], data["texts"])]
    for attempt in range(3):
        try:
            with urlopen(Request(f"{SOURCE}/{filename}", headers={"User-Agent": "Signlight/1.0"}), timeout=90) as response:
                raw = io.BytesIO(response.read())
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    items, sequences = [], {}
    with np.load(raw, allow_pickle=False) as shard:
        for row in rows:
            key = row["sample_key"]
            points = shard[f"{key}__landmarks_image"]
            mask = shard[f"{key}__valid_mask"]
            times = shard[f"{key}__timestamps_ms"].astype(np.float64) / 1000
            width, height = row["frame_width"], row["frame_height"]
            text = clean_text(row["sentence"])
            if not text or len(text) > 300 or not width or not height or len(times) < MIN_FRAMES:
                continue
            if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                continue
            if times[-1] - times[0] >= MAX_FRAMES / 10:
                continue
            sequence = resample(features(points, mask, width, height), times)
            visible = sequence.reshape(len(sequence), -1, 3)[:, [9, 30], 2].any(axis=1)
            if len(sequence) < MIN_FRAMES or visible.mean() < .35:
                continue
            stored = f"sample_{len(items)}"
            sequences[stored] = sequence.astype(np.float16)
            items.append((stored, text))
    with tempfile.TemporaryDirectory(dir=package.parent) as staging:
        temporary = Path(staging) / package.name
        np.savez_compressed(temporary, keys=np.asarray([key for key, _ in items]),
                            texts=np.asarray([text for _, text in items]), **sequences)
        temporary.replace(package)
    return items


def prepare(train_shards, eval_shards, expand_train=False):
    previous = None
    if expand_train:
        if not INDEX.is_file():
            raise ValueError("Prepare the initial dataset before expanding its training split.")
        previous = json.loads(INDEX.read_text(encoding="utf-8"))
        if previous["schema"] != SCHEMA or previous["source_revision"] != REVISION:
            raise ValueError("The previous dataset uses a different source or feature schema.")
    download(f"{SOURCE}/metadata.parquet", METADATA, None)
    ensure_detector()
    download(POSE_URL, POSE_PATH, None)
    download(FACE_URL, FACE_PATH, None)
    groups = {split: {} for split in SPLITS}
    seen = set()
    for row in pq.read_table(METADATA).to_pylist():
        source_split = row["split"]
        split = "validation" if source_split == "val" else source_split
        filename = row["shard_file"]
        identity = (split, row["sentence_name"])
        if (split not in groups or identity in seen or row["n_frames"] < MIN_FRAMES
                or not row["sentence"] or not re.fullmatch(r"shards/shard_\d+\.npz", filename)):
            continue
        seen.add(identity)
        groups[split].setdefault(filename, []).append(row)
    index = {"schema": SCHEMA, "source_revision": REVISION, "splits": {}}
    rng = random.Random(42)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split, grouped in groups.items():
            if previous is not None and split != "train":
                index["splits"][split] = previous["splits"][split]
                continue
            count = train_shards if split == "train" else eval_shards
            ordered = sorted(grouped)
            if previous is not None:
                existing = dict.fromkeys(f"shards/{PurePosixPath(path).name}"
                                         for path, _, _ in previous["splits"][split])
                remaining = [name for name in ordered if name not in existing]
                extra = min(max(0, count - len(existing)), len(remaining)) if count else len(remaining)
                filenames = [*existing, *rng.sample(remaining, extra)]
            else:
                filenames = rng.sample(ordered, min(count, len(ordered))) if count else ordered
            results = [(name, pool.submit(process_shard, split, name, grouped[name])) for name in filenames]
            items = []
            for number, (name, result) in enumerate(results, start=1):
                path = f"{split}/{PurePosixPath(name).name}"
                items.extend([path, key, text] for key, text in result.result())
                if number % 20 == 0 or number == len(results):
                    print(f"{split}: {number}/{len(results)} shards, {len(items)} usable clips", flush=True)
            if not items:
                raise ValueError(f"No usable {split} clips")
            index["splits"][split] = items
    write_json(INDEX, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-shards", type=int, default=96, help="Training shard cap, or 0 for all")
    parser.add_argument("--eval-shards", type=int, default=24, help="Validation and test shard cap per split, or 0 for all")
    parser.add_argument("--expand-train", action="store_true",
                        help="Add training shards up to the cap and reuse the existing validation and test splits")
    args = parser.parse_args()
    if min(args.train_shards, args.eval_shards) < 0:
        parser.error("shard caps must be nonnegative")
    prepare(args.train_shards, args.eval_shards, args.expand_train)
