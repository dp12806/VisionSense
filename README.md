# VisionSense

VisionSense is a Windows desktop application (Python 3.12, PySide6) that recognises sign language from a webcam
and turns it into text and speech. It is **one window with a language dropdown**:

- **Alphabet & Numbers** (A-Z, 0-9): fingerspell words; word suggestions, automatic
  spaces and a "Make sentence" button turn the letters into a sentence that can be spoken.
- **Words & Gestures**: a small vocabulary of isolated signs (Hello, Alright, Thank you, Namaste, Thumbs up, Okay ...).

Everything runs locally; no cloud service or API key is used. It is not a full sign-language translator.

> **Run:** `python main.py`, pick a language, press **Start camera**, and sign. Accuracy numbers (measured, not
> promised) are in the sections below and in `reports/`; accuracy on your own webcam depends on you,
> your lighting and your recordings (see "Your own hand").

## Results

| Model | Accuracy on two unseen signers (36 classes) |
|---|---|
| MLP (selected) | 87.9 % |
| SVM | 87.5 % |
| Random Forest | 81.5 % |

The split is by signer. My own recordings are used only in training. On my own webcam the honest
figure is lower, about 74 %, and word signs are about 50 % on a new recording session.

## What is in this repository

Code, tests, settings, word lists and evaluation reports. Datasets, recordings and trained model
files are **not** included: build them with the scripts below. The app also needs MediaPipe's
`hand_landmarker.task` in `models/`
([download from Google](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)).

## Features

- One screen: language dropdown, live camera with a single status banner, the detected sign, the text being built,
  suggestions, Speak / Stop. Light theme, no blue; no menus, pages or settings to learn.
- Webcam capture on a background thread, MediaPipe Tasks hand (and optional upper-body pose) landmarks.
- Alphabet & Numbers: static landmark classifier (Random Forest / SVM / MLP compared, MLP saved), signer-independent
  evaluation, letters-only / numbers-only switch, look-alike-aware word suggestions.
- Words & Gestures: dynamic LSTM ensemble on hand-landmark sequences.
- Reliability: confidence threshold (fixed, at least 50 %), stability check, duplicate suppression, "not sure" feedback.
- Text-to-speech (pyttsx3 / Windows SAPI5, a fresh engine per phrase).
- SQLite storage; training pipelines and scripts to record your own samples (consent-gated, landmarks only).

## Folder layout

```
VisionSense/
  main.py                    entry point
  requirements.txt
  config/
    settings.yaml            camera, detection, recognition, training settings
  scripts/
    prepare_dataset.py       download INCLUDE videos + write manifest
    extract_landmarks.py     videos -> landmark .npz clips
    train_models.py          build datasets, train and evaluate models
  src/visionsense/
    app.py                   QApplication wrapper
    vision/                  camera, hand detector, landmark/feature extraction, tracker, drawing
    recognition/             static + dynamic classifiers, smoother, confidence filter, sentence builder, sign engine
    speech/                  text-to-speech
    storage/                 SQLite database + repository
    training/                dataset download, preprocessing, train/evaluate, model manager
    ui/                      the single window (sign_language_studio.py), theme.py, shared widgets
    utils/                   config loader, logger, runtime stats
  tests/                     pytest suite
  models/                    hand_landmarker.task, plus trained models after training
  data/                      raw videos (git-ignored), annotations, processed landmarks
  reports/                   evaluation reports written by training
  logs/
```

## Setup (Windows)

```powershell
cd VisionSense
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Requires Python 3.12 and a webcam. The MediaPipe hand model must be at `models/hand_landmarker.task` (download the MediaPipe "hand_landmarker" task bundle and place it there).

## Run

```powershell
python main.py
```

## Prepare data and train

Run from the project root. Training uses only landmarks extracted from real INCLUDE videos; no synthetic data is generated.

```powershell
# 1. Download a slice of INCLUDE (resumable; stored in data/raw, git-ignored)
python scripts/prepare_dataset.py --list                 # preview only, downloads nothing
python scripts/prepare_dataset.py                        # default: Greetings + Pronouns
python scripts/prepare_dataset.py --categories Greetings --max-per-sign 6 --workers 4
python scripts/prepare_dataset.py --manifest-only        # manifest of videos already on disk

# 2. Extract MediaPipe landmarks (skips existing files, resumable)
python scripts/extract_landmarks.py --workers 3 --max-side 640

# 3. Build datasets and train
python scripts/train_models.py                           # build + static + dynamic
python scripts/train_models.py --build                   # only rebuild datasets
python scripts/train_models.py --static                  # only static models
python scripts/train_models.py --dynamic --epochs 150    # only LSTM / GRU
python scripts/train_models.py --seq-len 30 --motion-threshold 0.30
```

`prepare_dataset.py` also accepts `--signs <names...>` (substring filter), `--data-dir`. `extract_landmarks.py` and `train_models.py` accept `--manifest`.

Signs are labelled static or dynamic from their measured motion score; the result is written to `data/annotations/vocabulary.json`. Evaluation reports (accuracy, macro precision/recall/F1, confusion matrix, latency) appear under `reports/static_model` and `reports/dynamic_model` after training. The alphabet and numbers reports are included in `reports/asl_static/`.

The official INCLUDE train/test CSV link is dead (HTTP 404), so a burst-grouped, time-held-out split is generated instead. This split is **not signer-independent**.

### Alphabet and numbers

The studio's second language is trained on **ASL-HG** (Pranto et al., Mendeley Data,
doi 10.17632/j4y5w2c8w9.1, **CC BY 4.0**): 36,000 photos, 36 classes (A-Z, 0-9), 10 volunteers.
Download `j4y5w2c8w9-1.zip` (1.21 GB) from the dataset page, put it in `data/raw/ASL_HG/`, unpack the
inner `ASL_Raw_Images.zip` into `data/raw/ASL_HG/inner/`, then:

```bash
python scripts/extract_asl_landmarks.py --workers 8 --max-side 512   # photos -> landmark features (~25 min)
python scripts/train_asl.py                                            # signer-independent train + evaluate
```

The split is **by signer** (train: P1-P7, validation: P8, test: P9-P10), so the reported numbers are for
people the model has never seen. Reports: `reports/asl_static/` (confusion matrices, per-class and
per-signer results). Measured on the two unseen test signers: saved MLP **85.1 %** accuracy over all 36
classes; **89.9 %** when only letters are allowed and **98.8 %** when only numbers are allowed (the studio's
"Signs to recognise" selector). Look-alike signs limit single-frame recognition: R is read as U, and 6 / W,
2 / V / K, 0 / O share handshapes. J and Z are motion letters. These are dataset photos of 10 people in one
setting - a different webcam, background or lighting will score lower.

**Your own hand.** Studio photos of other people transfer only partly to your webcam (the first model scored
66.6 % on my own frames). Record a few seconds of your hand per sign and retrain; the recording is
consent-gated and stores landmark numbers only:

```bash
python scripts/collect_asl_samples.py --auto --rounds 2    # prints the current model's live accuracy on you
python scripts/train_asl.py                                # your frames join the TRAIN split only
```

With one round held out: all 36 signs **73.7 %**, letters-only **75.8 %**, numbers-only **89.0 %** on my
own held-out frames; unseen-signer test accuracy after adding them: **87.9 %** (MLP). Remaining look-alikes:
R/U, N/M/E, S/A/T, V/W, and letter-vs-digit pairs (O/0, D/0, F/9, W/6) - use the letters-only / numbers-only selector.

**Sentences from letters.** In Alphabet & Numbers mode the studio turns spelled letters into text you can use:
letters join into words, **Space** (or an automatic space after you lower your hand for 2 s) separates words,
**word suggestions** appear under the text while you spell (they also fix one look-alike mistake such as
`HELLU` -> hello; they only change anything when you click), and **Frame sentence** rewrites the text with a
capital first letter, a standalone "I" and a full stop. **Speak sentence** reads the framed sentence. The word
list is `data/annotations/common_words.txt` (about 500 common words; add your own, one per line).

## Tests

```powershell
python -m pytest -q
```

## Dataset licence and citation

Sign data comes from the **INCLUDE** dataset (Zenodo record 4010759), licensed **CC-BY-4.0**. Attribution is required. Raw videos are not redistributed; `data/raw/` is git-ignored. See `data/annotations/DATASET_LICENSE.md`.

> Sridhar, A., Ganesan, R. G., Kumar, P., Khapra, M. (2020). INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. Proceedings of the 28th ACM International Conference on Multimedia. doi:10.1145/3394171.3413528

## Notes

The former Gesture Control Studio (touchless mouse control) has been removed from the project.

## Limitations

- **Isolated signs only.** Each sign is recognised on its own; there is no continuous signing recognition, grammar, or full ISL translation. The sentence builder only joins recognised words.
- **Small vocabulary.** The current manifest contains 7 Greetings signs (Hello, How are you, Alright, Good Morning, Good afternoon, Good evening, Good night). More categories can be downloaded but have not been added yet.
- **Signer-limited data.** INCLUDE has a limited number of signers and recording conditions; the generated split is not signer-independent, so results will likely overstate accuracy for new people, lighting and backgrounds.
- **No metrics yet.** Any accuracy or latency figure is only valid once models are trained and reports exist in `reports/`. None are claimed here.
- Windows only (SAPI5 text-to-speech, Windows setup instructions).

## Author

Drashti Padhiyar ([github.com/dp12806](https://github.com/dp12806))

## Licence

Code: MIT. Datasets keep their own CC BY 4.0 licences.
