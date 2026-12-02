"""Download, clean, and extract ASL hand landmarks. This script never fits a model."""

import argparse
import hashlib
import re
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

from signlight import (
    DATA_PATH, DATASET_URL, EVALUATION_URL, FEATURE_VERSION, LABELS, RAW,
    detect_hand, download, ensure_detector, make_detector, write_json,
)


def eligible_members(archive, external=False):
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.suffix.lower() not in {".jpeg", ".jpg", ".png"} or len(path.parts) < 2:
            continue
        letter = path.parent.name.upper()
        if letter not in LABELS or (not external and "asl_alphabet_train" not in path.parts):
            continue
        if member.file_size > 10_000_000:
            continue
        number = re.search(r"\d+", path.stem)
        block = ((int(number.group()) - 1) // 100) if number else 0
        split = "test" if external else ("validation" if block % 5 == 4 else "train")
        yield member, letter, split


def candidates(archive, external, limit, random, counts, ownership, ambiguous):
    groups = {}
    for member, letter, split in eligible_members(archive, external):
        groups.setdefault((letter, split), []).append(member)

    for (letter, split), members in sorted(groups.items(), key=lambda group: (group[0][1] == "train", group[0][0])):
        if not external and limit:
            cap = limit if split == "train" else max(1, limit // 4)
            random.shuffle(members)
            members = members[:cap]
        for member in members:
            counts[f"{split}_scanned"] += 1
            content = archive.read(member)
            digest = hashlib.sha256(content).digest()
            prior = ownership.setdefault(digest, (letter, split, member.filename))
            if prior[0] != letter:
                ambiguous.add(digest)
                counts["label_conflicts"] += 1
            if prior != (letter, split, member.filename):
                counts["exact_duplicates"] += 1
                continue
            yield digest, content, letter, split


def prepare(limit):
    # The published archives are read in place, so no extraction directory is needed.
    primary = RAW / "asl-alphabet.zip"
    external = RAW / "asl-evaluation.zip"
    for path, url, checksum in (
        (primary, DATASET_URL, "9a0a397aef38a4a36209c5e1c4d1d837"),
        (external, EVALUATION_URL, "bd8618f7d2aeb6bc1f89efc8bf54774e"),
    ):
        download(url, path, checksum)
        with ZipFile(path) as archive:
            if not archive.namelist():
                raise ValueError(f"Empty dataset archive: {path}")
    ensure_detector()
    cv2.setNumThreads(1)
    random = np.random.default_rng(42)
    counts = Counter()
    ownership, ambiguous, decoded_hashes, rows = {}, set(), {}, []
    # Give held-out samples priority if an exact image occurs in multiple splits.
    with make_detector() as detector:
        for path, is_external in ((external, True), (primary, False)):
            print(f"Extracting landmarks from {path.name}…", flush=True)
            with ZipFile(path) as archive:
                for digest, content, letter, split in candidates(
                    archive, is_external, limit, random, counts, ownership, ambiguous
                ):
                    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        counts["unreadable"] += 1
                        continue
                    pixel_key = (frame.shape, hashlib.sha256(frame.tobytes()).digest())
                    related = decoded_hashes.get(pixel_key)
                    if related is not None:
                        counts["duplicate_pixels"] += 1
                        if related[1] != letter:
                            ambiguous.update((related[0], digest))
                            counts["label_conflicts"] += 1
                        continue
                    decoded_hashes[pixel_key] = (digest, letter)
                    if max(frame.shape[:2]) > 640:
                        scale = 640 / max(frame.shape[:2])
                        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    _, features = detect_hand(detector, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if features is None:
                        counts[f"{split}_no_hand"] += 1
                        continue
                    rows.append((digest, letter, split, features))
                    if len(rows) % 1000 == 0:
                        print(f"  {len(rows):,} usable samples so far", flush=True)

    arrays, class_counts = {}, {}
    for split in ("train", "validation", "test"):
        selected = [(letter, features) for digest, letter, kind, features in rows
                    if kind == split and digest not in ambiguous]
        tally = Counter(label for label, _ in selected)
        missing = set(LABELS) - tally.keys()
        if missing:
            raise ValueError(f"{split} is missing usable samples for {', '.join(sorted(missing))}")
        arrays[f"x_{split}"] = np.stack([features for _, features in selected])
        arrays[f"y_{split}"] = np.asarray([LABELS.index(letter) for letter, _ in selected])
        class_counts[split] = dict(sorted(tally.items()))

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA_PATH.parent) as staging:
        temporary = Path(staging) / DATA_PATH.name
        np.savez_compressed(temporary, feature_version=FEATURE_VERSION, **arrays)
        temporary.replace(DATA_PATH)
    totals = {split: sum(values.values()) for split, values in class_counts.items()}
    write_json(DATA_PATH.with_name("preparation.json"), {
        "feature_version": FEATURE_VERSION, "train_limit_per_letter": limit,
        "totals": totals, "class_counts": class_counts, "cleaning": dict(counts),
    })
    print(f"Prepared {totals}. Saved {DATA_PATH}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=400,
                        help="Training image candidates per letter before cleaning (0 uses all).")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    prepare(args.limit)
