# Signlight

Webcam American Sign Language studio for an SIC capstone. Fingerspelling turns a still handshape into a letter. Sentence mode turns a short signed phrase into English.

The camera page runs locally at [http://127.0.0.1:18080](http://127.0.0.1:18080). Frames stay on this machine.

## Features

- Live fingerspelling for 24 static letters: A–Y except J and Z
- Sentence capture from the upper body, with an optional published Uni-Sign translator
- Landmark preview drawn over the webcam
- Transcript editing, copy, and a short demo

J and Z are omitted because they require motion. M, N, and S are closed fists that differ by the thumb, so they are the easiest letters to confuse on camera.

## Project layout

| Path | Purpose |
| --- | --- |
| `app.py` | Flask app and prediction API |
| `templates/`, `static/` | Camera page |
| `signlight.py` | Letter landmarks and the saved classifier |
| `prepare.py`, `train.py` | ASL Alphabet download and letter training |
| `prepare_sentences.py`, `train_sentences.py` | How2Sign clips and the local sentence model |
| `setup_unisign.py`, `unisign.py` | Published Uni-Sign sentence engine |
| `artifacts/` | Trained weights and metrics (not committed) |
| `data/` | Downloaded datasets (not committed) |

## Requirements

- Python 3.11
- A webcam
- The packages in `requirements.txt`

Sentence training also needs `requirements-sentences.txt`. Uni-Sign also needs `requirements-unisign.txt`.

## Setup

```powershell
cd "C:\Users\yasha\OneDrive\Desktop\Capstone Project"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:18080](http://127.0.0.1:18080). Choose **Fingerspelling** or **Sentences** from the dropdown.

For the published sentence translator:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-sentences.txt -r requirements-unisign.txt
.\.venv\Scripts\python.exe setup_unisign.py
.\.venv\Scripts\python.exe app.py --sentence-engine unisign
```

The first sentence translation loads the checkpoint, so it takes longer than the ones after it.

## Train the letter model

`prepare.py` downloads the Kaggle ASL Alphabet images and stores hand landmarks. `--limit 0` uses every matching image. The landmark file is written only after the run finishes.

```powershell
.\.venv\Scripts\python.exe prepare.py --limit 0
.\.venv\Scripts\python.exe train.py
```

`train.py` prints `External test accuracy` and writes `artifacts/classifier.json` plus `artifacts/metrics.json`. Restart `app.py` after training if the server was already open.

On camera, fill the frame with one hand, palm toward the lens, and hold the letter still for about a second. A letter is added only when the match stays at 80% or higher.

## Train the local sentence model

This is separate from fingerspelling. Uni-Sign above is the stronger sentence engine shipped with this project. Use the local model only if you want to train one yourself.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-sentences.txt
.\.venv\Scripts\python.exe prepare_sentences.py
.\.venv\Scripts\python.exe train_sentences.py
.\.venv\Scripts\python.exe app.py
```

`prepare_sentences.py` also downloads the pose and face tracking files. If Sentences mode says those assets are missing, that download has not finished.

For a sentence, keep your face, both shoulders, and both hands visible. Sign a short phrase, then lower your hands or press **Translate now**.

## API

| Method | Path | Body | Result |
| --- | --- | --- | --- |
| `GET` | `/api/status` | — | Whether the letter and sentence models are loaded |
| `POST` | `/api/predict` | JPEG frame | Letter landmarks and class probabilities |
| `POST` | `/api/sentence/frame` | JPEG frame | Pose features for the current frame |
| `POST` | `/api/sentence/translate` | Landmark clip | English text |

## License

SIC capstone project. Dataset and model files stay under the licenses of their publishers, including the ASL Alphabet dataset, How2Sign, and Uni-Sign.
