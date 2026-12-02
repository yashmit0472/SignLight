"""Test whether the trained word predictions improve complete ASL translations."""

import hashlib
import json
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import torch

from benchmark_unisign import DATA, summarize
from prepare_sentences import INDEX, METADATA
from signlight import ARTIFACTS, write_json
from train_word_evidence import features, labels
from unisign import Translator
from word_evidence import EvidenceScorer, from_wholebody, words


PROFILES = ("existing", "rerank_light", "rerank_strong", "guide_light", "guide_strong")


class GuidedTranslator:
    def __init__(self, translator, evidence):
        self.translator = translator
        self.evidence = evidence
        tokenizer = translator.tokenizer
        available = ({value: i for i, value in enumerate(translator.vocabulary)}
                     if translator.vocabulary is not None else None)
        self.word_tokens = []
        for word, index in evidence.positions.items():
            pieces = tokenizer.encode(word, add_special_tokens=False)
            if len(pieces) == 1 and (available is None or pieces[0] in available):
                self.word_tokens.append((index, pieces[0] if available is None else available[pieces[0]]))

    def translate(self, poses, aspect, chosen=None):
        engine = self.translator
        inputs = engine.inputs(poses)
        profiles = tuple(dict.fromkeys(("existing", chosen))) if chosen else PROFILES
        if inputs is None:
            return dict.fromkeys(profiles, "")
        needs_rank = any(name.startswith("rerank") for name in profiles)
        tokens = engine.generate(inputs, candidates=engine.beams if needs_rank else 1)
        captions = [engine.decode(row) for row in tokens]
        results = {"existing": captions[0]}
        if len(profiles) == 1:
            return results
        grounding = self.evidence.predict(from_wholebody(poses, aspect))
        if needs_rank:
            candidates = engine.torch.nn.utils.rnn.pad_sequence(
                [*tokens, engine.generate(inputs, penalty=.45)[0]], batch_first=True
            )
            captions = [engine.decode(row) for row in candidates]
            likelihood = engine.score_candidates(inputs, candidates)
            evidence = np.asarray(self.evidence.score(grounding, captions))
            for name, weight in (("rerank_light", .25), ("rerank_strong", .65)):
                if name in profiles:
                    results[name] = captions[np.argmax(likelihood + weight * evidence)]
        if any(name.startswith("guide") for name in profiles):
            bias = torch.zeros(engine.model.mt5_model.config.vocab_size, device=engine.device)
            for index, token in self.word_tokens:
                bias[token] = max(float(grounding[index]) - .4, 0)
            for name, weight in (("guide_light", .45), ("guide_strong", .90)):
                if name in profiles:
                    results[name] = engine.decode(engine.generate(inputs, token_bias=bias * weight)[0])
        return results


def measure_word_prediction(evidence):
    manifest = INDEX.read_bytes()
    rows = json.loads(manifest)["splits"]["test"]
    signature = hashlib.sha256(manifest).hexdigest()[:12]
    values = features(rows, "test", signature)
    expected = labels(rows, evidence.positions)
    baseline = evidence.prior.topk(5).indices
    prior_hits, hits = int(expected[:, baseline].sum()), 0
    with torch.inference_mode():
        for start in range(0, len(values), 128):
            inputs = torch.from_numpy(values[start:start + 128].astype(np.float32))
            scores = evidence.network(inputs)
            indices = scores.topk(5, dim=1).indices
            hits += int(expected[start:start + len(inputs)].gather(1, indices).sum())
    return {"clips": len(rows), "precision_at_5": hits / (5 * len(rows)),
            "frequency_prior_precision_at_5": prior_hits / (5 * len(rows))}


def score(rows, field):
    measures = summarize(rows, field)
    common, total = 0, 0
    for row in rows:
        target, hypothesis = Counter(words(row["reference"])), Counter(words(row[field]))
        common += sum((target & hypothesis).values())
        total += target.total() + hypothesis.total()
    measures["word_overlap_f1"] = 2 * common / total
    return measures


def evaluate(split, translator, dimensions, chosen=None):
    rows = []
    for path in sorted((DATA / f"manual-{split}").glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            name, reference = data["clip"].item(), data["reference"].item()
            predictions = translator.translate(data["poses"], dimensions[name], chosen=chosen)
        rows.append({"clip": name, "reference": reference, **predictions})
        print(f"{split}: scored {len(rows)} clips", flush=True)
    if not rows:
        raise ValueError(f"Prepare the manually aligned {split} clips first.")
    names = ("existing", chosen) if chosen and chosen != "existing" else (
        ("existing",) if chosen else PROFILES
    )
    return {"clips": rows, "metrics": {name: score(rows, name) for name in names}}


def compare():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    evidence = EvidenceScorer()
    word_measure = measure_word_prediction(evidence)
    print(f"Held-out word prediction: {word_measure}", flush=True)
    metadata = pq.read_table(METADATA, columns=["sentence_name", "frame_width", "frame_height"]).to_pylist()
    dimensions = {row["sentence_name"]: row["frame_height"] / row["frame_width"]
                  for row in metadata if row["frame_width"] and row["frame_height"]}
    translator = GuidedTranslator(Translator(), evidence)
    validation = evaluate("val", translator, dimensions)
    baseline = validation["metrics"]["existing"]
    eligible = [name for name, metrics in validation["metrics"].items()
                if metrics["word_overlap_f1"] >= baseline["word_overlap_f1"]]
    chosen = min(eligible, key=lambda name: validation["metrics"][name]["word_error_rate"])
    print(f"Validation selected {chosen}. {validation['metrics']}", flush=True)
    test = evaluate("test", translator, dimensions, chosen=chosen)
    write_json(ARTIFACTS / "sentence_word_evidence_comparison.json", {
        "word_prediction": word_measure, "selected_on_validation": chosen, "validation": validation, "test": test,
    })
    print(f"Held-out sentences: {test['metrics']}", flush=True)


if __name__ == "__main__":
    compare()
