"""Evaluate both decoders using manually realigned How2Sign video segments."""

import argparse
import csv
import io
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2
import numpy as np

from benchmark_unisign import DATA, summarize, words
from setup_unisign import DATA_SOURCE
from signlight import ARTIFACTS, download, write_json
from unisign import PoseTracker, Translator, resample_poses


RAW_ARCHIVES = {"val": "val_raw_videos/shard_001_014.zip",
                "test": "test_raw_videos/shard_001_008.zip"}


class RemoteZip(io.RawIOBase):
    """Seek into a public ZIP with bounded HTTP range reads."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.offset = -1
        self.buffer = b""
        _, self.size = self.fetch("bytes=-65536")

    def fetch(self, requested):
        request = Request(self.url, headers={"Range": requested, "User-Agent": "Signlight/1.0"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or not match:
                        raise OSError("The source did not accept range reads.")
                    first, last, size = map(int, match.groups())
                    if (first != int(requested.split("=")[1].split("-")[0] or max(0, size - 65536))
                            or last - first >= 8 * 1024 * 1024):
                        raise OSError("The source returned an unexpected byte range.")
                    self.offset = first
                    self.buffer = response.read(last - first + 1)
                    if len(self.buffer) != last - first + 1:
                        raise OSError("Incomplete source byte range.")
                    return first, size
            except OSError:
                if attempt == 2:
                    raise

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        if self.position < 0:
            raise OSError("Negative ZIP offset.")
        return self.position

    def read(self, count=-1):
        stop = self.size if count < 0 else min(self.size, self.position + count)
        chunks = []
        while self.position < stop:
            if not self.offset <= self.position < self.offset + len(self.buffer):
                end = min(self.position + 8 * 1024 * 1024, self.size) - 1
                self.fetch(f"bytes={self.position}-{end}")
            start = self.position - self.offset
            piece = self.buffer[start:start + stop - self.position]
            chunks.append(piece)
            self.position += len(piece)
        return b"".join(chunks)


def candidates(archive, split, count):
    members = {Path(item).stem: item for item in archive.namelist() if item.endswith(".mp4")}
    rng = random.Random(42)
    with (DATA / f"realigned-{split}.csv").open(encoding="utf-8-sig", newline="") as source:
        eligible = []
        for row in csv.DictReader(source, delimiter="\t"):
            start, end = float(row["START_REALIGNED"]), float(row["END_REALIGNED"])
            if row["VIDEO_NAME"] in members and 3 <= end - start <= 7 and len(row["SENTENCE"].split()) >= 4:
                eligible.append((members[row["VIDEO_NAME"]], row["SENTENCE_NAME"], row["SENTENCE"], start, end))
    rng.shuffle(eligible)
    selected = {}
    for row in eligible:
        selected.setdefault(row[0], row)
    if len(selected) < count:
        raise ValueError(f"Only {len(selected)} source recordings match the {split} split.")
    return list(selected.values())[:count]


def track(path, start, end, tracker):
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not fps or end > video.get(cv2.CAP_PROP_FRAME_COUNT) / fps + .05:
            raise ValueError(f"Invalid manually aligned time range {start}–{end}s.")
        first, last = round(start * fps), round(end * fps)
        video.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames, times = [], []
        for index in range(first, last):
            okay, image = video.read()
            if not okay:
                break
            time = (index - first) / fps
            if times and time + .5 / fps < len(times) / 10:
                continue
            scale = min(1, 640 / max(image.shape[:2]))
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(tracker.detect(image))
            times.append(time)
        if len(frames) < 10:
            raise ValueError("Too few frames in the manually aligned clip.")
        return resample_poses(np.asarray(frames), times)
    finally:
        video.release()


def prepare(split, count):
    cache = DATA / f"manual-{split}"
    cache.mkdir(parents=True, exist_ok=True)
    download(f"{DATA_SOURCE}/how2sign_realigned_{split}.csv", DATA / f"realigned-{split}.csv", None)
    with RemoteZip(f"{DATA_SOURCE}/{RAW_ARCHIVES[split]}") as source, ZipFile(source) as archive:
        tracker = PoseTracker()
        for index, (member, name, reference, start, end) in enumerate(candidates(archive, split, count), 1):
            destination = cache / f"{index:02d}.npz"
            if destination.is_file():
                continue
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                video = Path(staging) / "source.mp4"
                with archive.open(member) as source_video, video.open("wb") as output:
                    shutil.copyfileobj(source_video, output, length=1024 * 1024)
                poses = track(video, start, end, tracker)
                temporary = Path(staging) / destination.name
                np.savez_compressed(temporary, clip=name, reference=reference, poses=poses)
                temporary.replace(destination)
            print(f"{split} {index}/{count}: {name}", flush=True)


def evaluate(split, count, translator, selected=None):
    clips = []
    profiles = ("original", "shorter", "half_rate", "contrastive") if selected is None else tuple(
        dict.fromkeys(("original", selected))
    )
    for number in range(1, count + 1):
        path = DATA / f"manual-{split}" / f"{number:02d}.npz"
        with np.load(path, allow_pickle=False) as samples:
            row = {"clip": samples["clip"].item(), "reference": samples["reference"].item()}
            poses = samples["poses"]
            if selected is None or selected == "contrastive":
                predictions = translator.profiles(poses)
                row.update({name: predictions[name] for name in profiles})
            else:
                row.update({name: translator.translate(poses, name) for name in profiles})
        clips.append(row)
        print(f"Scored {split} {number}/{count}", flush=True)

    metrics = {}
    for profile in profiles:
        stats = summarize(clips, profile)
        matches, reference_count, prediction_count = 0, 0, 0
        for row in clips:
            reference = Counter(words(row["reference"]))
            prediction = Counter(words(row[profile]))
            matches += sum((reference & prediction).values())
            reference_count += reference.total()
            prediction_count += prediction.total()
        stats["word_overlap_f1"] = 2 * matches / (reference_count + prediction_count)
        metrics[profile] = stats
    return {"metrics": metrics, "clips": clips}


def compare(count):
    translator = Translator()
    validation = evaluate("val", count, translator)
    metrics = validation["metrics"]
    baseline = metrics["original"]
    eligible = [name for name, stats in metrics.items() if stats["word_overlap_f1"] >= baseline["word_overlap_f1"]]
    selected = min(eligible, key=lambda name: metrics[name]["word_error_rate"])
    print(f"Validation selected {selected}: {metrics}", flush=True)
    test = evaluate("test", count, translator, selected)
    write_json(ARTIFACTS / "sentence_accuracy_comparison.json", {
        "clips_per_split": count, "selected_on_validation": selected,
        "validation": validation, "test": test, "source": "How2Sign manually realigned RGB",
    })
    print(f"Held-out test: {test['metrics']}", flush=True)


def compare_checkpoint(count, checkpoint):
    report_path = ARTIFACTS / "sentence_accuracy_comparison.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["clips_per_split"] != count:
        raise ValueError("Use the same number of clips as the original comparison.")
    translator = Translator(checkpoint=checkpoint)
    comparison = {}
    for split, label in (("val", "validation"), ("test", "test")):
        results = evaluate(split, count, translator, "original")
        reference = report[label]
        if [row["clip"] for row in results["clips"]] != [row["clip"] for row in reference["clips"]]:
            raise ValueError("The comparisons used different clips.")
        comparison[label] = results
        print(f"{label}: prior {reference['metrics']['original']}, candidate {results['metrics']['original']}",
              flush=True)
    report.setdefault("other_checkpoints", {})[checkpoint.name] = comparison
    write_json(report_path, report)


def confidence_test(count):
    translator = Translator()
    results = {}
    for split in ("val", "test"):
        rows = []
        for number in range(1, count + 1):
            with np.load(DATA / f"manual-{split}" / f"{number:02d}.npz", allow_pickle=False) as source:
                text, probability, gain = translator.caption_scores(source["poses"])
                rows.append({"clip": source["clip"].item(), "reference": source["reference"].item(),
                             "text": text, "probability": probability, "visual_gain": gain})
        results[split] = rows
    validation = results["val"]
    options = []
    for feature in ("probability", "visual_gain"):
        ordered = sorted(row[feature] for row in validation)
        for threshold in (ordered[count // 4], ordered[count // 2]):
            accepted = [row for row in validation if row[feature] >= threshold]
            options.append((summarize(accepted, "text")["word_error_rate"], feature, threshold))
    score, feature, threshold = min(options)
    test = results["test"]
    accepted = [row for row in test if row[feature] >= threshold]
    paired = [row["clip"] for row in accepted]
    result = {"score": feature, "threshold": threshold, "validation_accepted_wer": score,
              "test_all": summarize(test, "text"), "test_accepted": summarize(accepted, "text") if accepted else None,
              "test_accepted_count": len(accepted), "test_total": count, "test_accepted_clips": paired}
    print(result, flush=True)
    write_json(ARTIFACTS / "sentence_confidence_test.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", choices=RAW_ARCHIVES)
    parser.add_argument("--compare-checkpoint", type=Path)
    parser.add_argument("--confidence", action="store_true")
    parser.add_argument("--clips", type=int, default=8)
    args = parser.parse_args()
    if args.clips < 1:
        parser.error("--clips must be positive")
    if args.prepare:
        prepare(args.prepare, args.clips)
    elif args.compare_checkpoint:
        compare_checkpoint(args.clips, args.compare_checkpoint)
    elif args.confidence:
        confidence_test(args.clips)
    else:
        compare(args.clips)
