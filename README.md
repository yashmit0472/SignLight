# Signlight

Signlight is a local, webcam-based American Sign Language translation studio. **Sentences** captures movement across a signed phrase and produces an editable English transcript. **Fingerspelling** uses the original 24-letter classifier. Frames are processed in memory by the local Python server.

## Sentence translation engine

The experimental Uni-Sign engine uses a published How2Sign checkpoint and whole-body DWPose tracking. On the local CPU it uses an 8-bit text decoder. The four-clip comparison gave it a lower word error rate than the original model, with zero exact matches for both. The original model is the default. Start the website with the following command to try the alternative:

```powershell
.\.venv\Scripts\python.exe app.py --sentence-engine unisign
```

To rebuild the engine in a fresh virtual environment after installing the base and sentence requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-unisign.txt
.\.venv\Scripts\python.exe setup_unisign.py
```

On an NVIDIA machine with a compatible driver, install the CUDA build of PyTorch for sentence inference:

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.7.1+cu126" --index-url https://download.pytorch.org/whl/cu126
```

The setup script verifies checksums before making the assets available. To repeat the comparison using the original local sentence checkpoint and the same four held-out videos:

```powershell
.\.venv\Scripts\python.exe setup_unisign.py --test-data
.\.venv\Scripts\python.exe benchmark_unisign.py --clips 4
```

Results and per-clip translations are saved in `artifacts/unisign_comparison.json`. The published Uni-Sign checkpoint is licensed for noncommercial use. [Uni-Sign paper and implementation](https://github.com/ZechengLi19/Uni-Sign) · [Uni-Sign model card](https://huggingface.co/ZechengLi19/Uni-Sign) · [How2Sign](https://how2sign.github.io/)

### Manually aligned accuracy check

The manually aligned benchmark extracts complete phrases from the full source videos. It selects decoder settings on eight validation clips and compares them on eight clips from separate test recordings. The standard Uni-Sign decoder scored 92.7% word error rate and zero exact matches on the test clips. The reduced frame rate and OpenASL checkpoint lowered word error rate slightly while also lowering word overlap with the references. The confidence filter lowered word error among accepted clips but accepted only three of eight. These experimental settings are available in the evaluation script. The normal translation path uses the standard decoder.

```powershell
.\.venv\Scripts\python.exe evaluate_sentence_accuracy.py --prepare val
.\.venv\Scripts\python.exe evaluate_sentence_accuracy.py --prepare test
.\.venv\Scripts\python.exe evaluate_sentence_accuracy.py
```

The benchmark writes `artifacts/sentence_accuracy_comparison.json`. The live capture preserves more video at phrase boundaries and filters clips with little visible signing motion.

### Additional training experiments

The word model trained on 15,336 aligned clips. It learned to predict English content words from landmarks, but using its scores to guide Uni-Sign increased held-out sentence word error rate from 92.7% to 95.1%. The live decoder uses the standard Uni-Sign settings. See `artifacts/sentence_word_evidence_comparison.json` for the paired test.

The Épée experiment trained on 450 clips with timestamped sign labels and validated whole-phrase recognition on a signer excluded from training. The candidate failed the validation thresholds for precision and coverage. The website exposes no mode for this candidate. See `artifacts/known_phrases_gloss_metrics.json` for the recorded validation result. The Épée recordings are available as landmarks under CC BY-NC-SA 4.0. [CLERC Épée](https://huggingface.co/datasets/CLERC-DATA/epee)

## Train the original sentence model

From this project folder in PowerShell, run:

```powershell
.\.venv\Scripts\python.exe train_sentences.py
```

Training saves `artifacts/sentences.pt` and writes validation loss, held-out word error rate, and exact match to `artifacts/sentence_metrics.json`. The trainer uses CUDA if available and runs on CPU otherwise. This command trains the original landmark baseline used by default.

To continue from the saved checkpoint with 15 more epochs at most, run:

```powershell
.\.venv\Scripts\python.exe train_sentences.py --resume --epochs 15
```

The terminal shows the epoch, completed batches, percentage, and estimated time remaining for training, validation, and held-out evaluation. Continuing reuses the saved weights and tokenizer and starts a fresh optimizer at a lower learning rate. A resumed run replaces the live checkpoint only if validation loss improves and word error rate does not increase on the same sample of validation phrases.

### Prepare additional sentence data

To rebuild the sentence environment on a fresh checkout, install the base requirements and then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-sentences.txt
.\.venv\Scripts\python.exe prepare_sentences.py --train-shards 512 --eval-shards 72
```

Use `--train-shards 0 --eval-shards 0` for the entire landmark cache. Downloads are processed one shard at a time and the cleaned shards are reused on reruns. The full cache transfers many gigabytes.

To add training examples while keeping the existing validation and test sets for comparison, run `prepare_sentences.py --train-shards 1200 --expand-train` with the project Python. The cap is a total shard count.

Sentence mode uses manually aligned English text and pose, two-hand, and face landmarks from How2Sign. It converts clips to body-relative coordinates at 10 frames per second, retains missing-point masks, and filters short clips and clips with poor hand visibility. A temporal encoder and text decoder learn to map the landmark sequence to English. How2Sign is collected primarily in a controlled setting for instructional signing. Treat the result as a research baseline and measure it with your own webcam after training. [How2Sign by Duarte et al.](https://how2sign.github.io/) · [MediaPipe landmark cache by martinctl](https://huggingface.co/datasets/martinctl/how2sign-asl-landmarks) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

## Train fingerspelling

From this project folder in PowerShell, run:

```powershell
.\.venv\Scripts\python.exe train.py
```

The script saves the classifier to `artifacts/classifier.json` and evaluation results to `artifacts/metrics.json`. It runs on CPU. Use `--epochs 25` to set a shorter maximum run.

## Start the website

```powershell
.\.venv\Scripts\python.exe app.py
```

Open [Signlight on localhost](http://127.0.0.1:18080) in Chrome, Edge, or Firefox. Choose **Start camera** and allow access.

- In **Sentences**, frame your face, shoulders, and both hands. Sign one phrase at a natural pace, then lower your hands briefly or select **Translate now**. The completed phrase goes into the transcript while the camera continues running.
- In **Fingerspelling**, show one hand and hold each letter steady. Lower your hand briefly before repeating a letter. This mode supports 24 static letters. J and Z require motion.
- **Try a demo** displays sample output for the selected mode without opening the camera.

## Rebuild the environment or dataset

On a fresh checkout, install 64-bit Python 3.12, then run these commands from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
```

`prepare.py` downloads two pinned dataset versions and the pretrained MediaPipe Hand Landmarker, verifies the archives, and writes `data/processed/landmarks.npz` and `data/processed/preparation.json`. The archive download requires approximately 1.13 GB. The default samples up to 400 training images and 100 validation images per letter before cleaning. Run `prepare.py --limit 0` to process all eligible photos.

## Data and model

- **Training and validation** use Akash Nagaraj's photos. Filename index blocks assign nearby images to the same split where possible. These data lack signer IDs for a signer-separated split. [ASL Alphabet, Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- **External testing** uses Dan Rasband's photographs. This test is evaluated after the validation checkpoint is selected. [ASL Alphabet Test, Kaggle](https://www.kaggle.com/datasets/danrasband/asl-alphabet-test)
- **Preprocessing** excludes unsupported labels and unreadable images, deduplicates bytes and decoded pixels, excludes detected label conflicts and invalid hand detections, and normalizes wrist position, palm size, image aspect ratio, and handedness. [MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
- **Training** fits a two-hidden-layer neural network. Feature scaling uses training data, with small landmark perturbations applied to the training examples. Training selects the checkpoint by validation loss and reports accuracy, macro F1, class-level scores, a confusion matrix, and coverage at a frame-level confidence threshold.
- **Live inference** applies the same landmark normalization, averages scores across frames, and waits for a stable, confident letter before adding it to the transcript. Webcam performance will depend on the trained classifier and camera conditions. The external photos are still images, so webcam latency and accuracy require live testing after training.
#   S i g n L i g h t  
 