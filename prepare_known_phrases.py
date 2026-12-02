"""Download signer-separated landmark examples for a supported ASL phrase vocabulary."""

import argparse
import csv
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from signlight import RAW, download, write_json


ROOT = RAW / "epee"
SOURCE = "https://huggingface.co/datasets/CLERC-DATA/epee/resolve/9037c3f0278a900ac26eb4ba065a44d791d28f98"
TRAIN = ("ALPHA", "BRAVO", "CHARLIE")
VALIDATION = "DELTA"
TEST = "ECHO"


def fetch_asset(clip, kind, suffix):
    target = ROOT / kind / f"{clip}.{suffix}"
    for attempt in range(3):
        try:
            download(f"{SOURCE}/{kind}/{clip}.{suffix}", target, None)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def prepare(count):
    metadata = ROOT / "metadata.csv"
    download(f"{SOURCE}/metadata.csv", metadata, None)
    groups = defaultdict(dict)
    negatives = defaultdict(list)
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["hand_slots"] != "verified":
                continue
            if row["parallel"] == "yes":
                groups[int(row["phrase_id"])][row["signer_id"]] = row
            else:
                negatives[row["signer_id"]].append(row)
    complete = {phrase: group for phrase, group in groups.items()
                if set((*TRAIN, VALIDATION, TEST)).issubset(group)}
    selected = [complete[phrase] for phrase in sorted(complete) if phrase <= 95][:count]
    phrases = [group[TRAIN[0]]["text_en"] for group in selected]
    supported = {text.casefold().strip(".?! ") for text in phrases}
    rng = random.Random(42)
    manifest = {"classes": phrases, "splits": {
        "train": [(group[signer]["clip_id"], label) for label, group in enumerate(selected) for signer in TRAIN],
        "validation": [(group[VALIDATION]["clip_id"], label) for label, group in enumerate(selected)],
        "test": [(group[TEST]["clip_id"], label) for label, group in enumerate(selected)],
    }}
    for split, signer in (("validation", "FOXTROT"), ("test", "GOLF")):
        unrelated = [row["clip_id"] for row in negatives[signer]
                     if row["text_en"].casefold().strip(".?! ") not in supported]
        manifest["splits"][split].extend((clip, -1) for clip in rng.sample(unrelated, count))
    paths = [clip for entries in manifest["splits"].values() for clip, _ in entries]
    (ROOT / "keypoints").mkdir(exist_ok=True)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for number, _ in enumerate(pool.map(lambda clip: fetch_asset(clip, "keypoints", "npy"), paths), 1):
            if number % 25 == 0 or number == len(paths):
                print(f"Prepared {number}/{len(paths)} clips", flush=True)
    write_json(ROOT / "index.json", manifest)


def prepare_glosses():
    metadata = ROOT / "metadata.csv"
    download(f"{SOURCE}/metadata.csv", metadata, None)
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row["clip_id"] for row in csv.DictReader(handle)
                if row["signer_id"] in TRAIN and row["parallel"] == "yes"
                and row["hand_slots"] == "verified" and int(row["phrase_id"]) <= 150]
    (ROOT / "annotations").mkdir(exist_ok=True)
    (ROOT / "keypoints").mkdir(exist_ok=True)

    def fetch(clip):
        fetch_asset(clip, "keypoints", "npy")
        fetch_asset(clip, "annotations", "json")

    with ThreadPoolExecutor(max_workers=12) as pool:
        for number, _ in enumerate(pool.map(fetch, rows), 1):
            if number % 50 == 0 or number == len(rows):
                print(f"Prepared {number}/{len(rows)} clips with individual sign annotations", flush=True)
    write_json(ROOT / "gloss-training.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phrases", type=int, default=40)
    parser.add_argument("--glosses", action="store_true")
    args = parser.parse_args()
    if not 5 <= args.phrases <= 60:
        parser.error("--phrases must be in the range 5–60")
    if args.glosses:
        prepare_glosses()
    else:
        prepare(args.phrases)
