"""Train the How2Sign video-to-English model and evaluate the saved checkpoint."""

import argparse
import io
import json
import math
import sys
import tempfile
import time
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from prepare_sentences import INDEX, OUTPUT, SPLITS
from sentence_features import SCHEMA, SENTENCE_MODEL
from sentence_model import BOS, EOS, MAX_TOKENS, PAD, SentenceTranslator, load_checkpoint
from signlight import ARTIFACTS, write_json


class BatchProgress:
    def __init__(self, label, batches, stream=None):
        self.label = label
        self.batches = batches
        self.stream = sys.stdout if stream is None else stream
        self.interactive = self.stream.isatty()
        self.started = time.monotonic()
        self.updated = self.started
        self.show(0)

    def show(self, done):
        now = time.monotonic()
        if 0 < done < self.batches and now - self.updated < (.25 if self.interactive else 15):
            return
        self.updated = now
        fraction = done / self.batches
        filled = int(24 * fraction)
        bar = "#" * filled + "-" * (24 - filled)
        remaining = math.ceil((now - self.started) * (self.batches - done) / done) if done else None
        eta = str(timedelta(seconds=remaining)) if remaining is not None else "--:--"
        print(f"{self.label} [{bar}] {fraction:6.1%}  {done}/{self.batches} batches  ETA {eta}",
              file=self.stream, flush=True,
              end="\r" if self.interactive and done < self.batches else "\n")


class Clips(Dataset):
    def __init__(self, rows, tokenizer):
        self.rows = [
            (path, key, [BOS, *tokens, EOS], text)
            for path, key, text in rows
            if len(tokens := tokenizer.encode(text)) <= MAX_TOKENS - 2
        ]

    @staticmethod
    @lru_cache(maxsize=32)
    def open_shard(path):
        # Cache compressed bytes, while decoding only the selected array.
        return path.read_bytes()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, key, tokens, text = self.rows[index]
        with np.load(io.BytesIO(self.open_shard(OUTPUT / path)), allow_pickle=False) as shard:
            frames = torch.from_numpy(shard[key].astype(np.float32))
        return frames, torch.tensor(tokens), text


def batch(items):
    frames, tokens, texts = zip(*items)
    return (nn.utils.rnn.pad_sequence(frames, batch_first=True),
            torch.tensor([len(item) for item in frames]),
            nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=PAD), texts)


def epoch(model, loader, device, progress, optimizer=None):
    model.train(optimizer is not None)
    loss_sum, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for number, (frames, lengths, tokens, _) in enumerate(loader, 1):
            frames, lengths, tokens = frames.to(device), lengths.to(device), tokens.to(device)
            if optimizer is not None:
                points = frames.reshape(*frames.shape[:2], -1, 3)
                xy = points[..., :2]
                xy.add_(torch.randn_like(xy) * .015 * points[..., 2:])
            predictions = model(frames, lengths, tokens[:, :-1])
            expected = tokens[:, 1:]
            loss = nn.functional.cross_entropy(
                predictions.flatten(0, 1), expected.reshape(-1), ignore_index=PAD,
                reduction="sum", label_smoothing=.05 if optimizer is not None else 0,
            )
            valid = int(expected.ne(PAD).sum())
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (loss / valid).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += float(loss.detach())
            count += valid
            progress.show(number)
    return loss_sum / count


def edit_distance(expected, actual):
    previous = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        current = [i]
        for j, other in enumerate(actual, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


def sample_loader(dataset, size, batch_size):
    rng = np.random.default_rng(42)
    indices = rng.choice(len(dataset), min(len(dataset), size), replace=False).tolist()
    return DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch_size, collate_fn=batch)


def score_translations(model, loader, device, tokenizer, label):
    errors, words, exact = 0, 0, 0
    progress = BatchProgress(label, len(loader))
    for number, (frames, lengths, _, references) in enumerate(loader, 1):
        hypotheses = model.translate(frames.to(device), lengths.to(device), tokenizer)
        for reference, hypothesis in zip(references, hypotheses):
            expected, actual = reference.casefold().split(), hypothesis.casefold().split()
            errors += edit_distance(expected, actual)
            words += len(expected)
            exact += expected == actual
        progress.show(number)
    return {"examples": len(loader.dataset), "word_error_rate": errors / words,
            "exact_match": exact / len(loader.dataset)}


def train(args):
    if not INDEX.is_file():
        raise SystemExit("Prepare the sentence dataset with prepare_sentences.py first.")
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    if index["schema"] != SCHEMA:
        raise SystemExit("Reprepare the sentence dataset for this landmark schema.")
    torch.manual_seed(43 if args.resume else 42)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if len(index["splits"]["train"]) < 1_000:
        print("This is a small training subset. Use more How2Sign shards for a stronger model.", flush=True)
    print(f"Preparing batches on {device}…", flush=True)
    if args.resume:
        if not SENTENCE_MODEL.is_file():
            raise SystemExit("No saved sentence model found. Run without --resume to train a new model.")
        model, tokenizer = load_checkpoint(SENTENCE_MODEL, device)
    else:
        model_bytes = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=(row[2] for row in index["splits"]["train"]), model_writer=model_bytes,
            vocab_size=2048, model_type="bpe", hard_vocab_limit=False, minloglevel=2,
            pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=3,
        )
        tokenizer = spm.SentencePieceProcessor(model_proto=model_bytes.getvalue())
        model = SentenceTranslator(tokenizer.vocab_size()).to(device)
    datasets = {split: Clips(index["splits"][split], tokenizer) for split in SPLITS}
    if not all(map(len, datasets.values())):
        raise SystemExit("Each split needs usable, tokenized clips.")
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, collate_fn=batch, shuffle=True)
    validation_loader = DataLoader(datasets["validation"], batch_size=args.batch_size, collate_fn=batch)
    learning_rate = args.learning_rate or (1.5e-4 if args.resume else 3e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=.5)
    baseline = None
    if args.resume:
        baseline = epoch(model, validation_loader, device,
                         BatchProgress("Saved model validation", len(validation_loader)))
        if not math.isfinite(baseline):
            raise RuntimeError("The saved model produced a nonfinite validation loss.")
        print(f"Saved model validation loss {baseline:.3f}", flush=True)
    history, best, best_epoch = [], baseline if baseline is not None else float("inf"), 0
    ARTIFACTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ARTIFACTS) as staging:
        checkpoint = Path(staging) / SENTENCE_MODEL.name
        for step in range(1, args.epochs + 1):
            label = f"Epoch {step}/{args.epochs}"
            training = epoch(model, train_loader, device, BatchProgress(f"{label} training", len(train_loader)),
                             optimizer)
            validation = epoch(model, validation_loader, device,
                               BatchProgress(f"{label} validation", len(validation_loader)))
            if not np.isfinite([training, validation]).all():
                raise RuntimeError("Training produced a nonfinite loss.")
            history.append({"epoch": step, "train_loss": training, "validation_loss": validation,
                            "learning_rate": optimizer.param_groups[0]["lr"]})
            scheduler.step(validation)
            print(f"Epoch {step}/{args.epochs} on {device}  train {training:.3f}  validation {validation:.3f}", flush=True)
            if validation < best:
                best, best_epoch = validation, step
                torch.save({"schema": SCHEMA, "width": model.input.out_features,
                            "tokenizer": tokenizer.serialized_model_proto(),
                            "state": model.state_dict()}, checkpoint)
            elif step - best_epoch >= args.patience:
                print(f"Early stopping at epoch {step}/{args.epochs} after {args.patience} epochs without improvement.",
                      flush=True)
                break
        promote = bool(best_epoch)
        old_score = new_score = None
        model, tokenizer = load_checkpoint(checkpoint if promote else SENTENCE_MODEL, device)
        if args.resume and promote:
            comparison = sample_loader(datasets["validation"], args.eval_samples, args.batch_size)
            new_score = score_translations(model, comparison, device, tokenizer, "New model validation translations")
            old_model, old_tokenizer = load_checkpoint(SENTENCE_MODEL, device)
            old_score = score_translations(old_model, comparison, device, old_tokenizer, "Saved model validation translations")
            old_wer, new_wer = old_score["word_error_rate"], new_score["word_error_rate"]
            print(f"Validation word error rate: {old_wer:.1%} saved, {new_wer:.1%} candidate", flush=True)
            promote = new_wer <= old_wer
            if not promote:
                model, tokenizer = old_model, old_tokenizer
        test = sample_loader(datasets["test"], args.eval_samples, args.batch_size)
        test_score = score_translations(model, test, device, tokenizer, "Held-out test evaluation")
        if promote:
            checkpoint.replace(SENTENCE_MODEL)
        write_json(ARTIFACTS / "sentence_metrics.json", {
            "best_epoch": best_epoch, "history": history, "resumed": args.resume,
            "baseline_validation_loss": baseline, "best_validation_loss": best,
            "validation_translations_saved": old_score, "validation_translations_candidate": new_score,
            "replaced_checkpoint": promote,
            "examples": {key: len(value) for key, value in datasets.items()},
            "test_examples_evaluated": test_score["examples"], "test_word_error_rate": test_score["word_error_rate"],
            "test_exact_match": test_score["exact_match"],
        })
    print(f"Held-out word error rate {test_score['word_error_rate']:.1%}, "
          f"exact match {test_score['exact_match']:.1%} over {test_score['examples']} clips.", flush=True)
    print(f"Saved {SENTENCE_MODEL}" if promote else "Kept the existing checkpoint based on validation results.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true", help="Continue from artifacts/sentences.pt with a fresh optimizer")
    parser.add_argument("--learning-rate", type=float, help="Starting learning rate (resume default: 0.00015)")
    parser.add_argument("--patience", type=int, default=8, help="Stop after this many epochs without lower validation loss")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_samples, args.patience) < 1:
        parser.error("epochs, batch size, evaluation sample count, and patience must be positive")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be positive and finite")
    train(args)
