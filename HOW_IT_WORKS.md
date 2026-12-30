# VisionSense - how to run it and how it works (simple version)

## 1. Commands

Open a terminal in the project folder first:

```
cd VisionSense
```

### Everyday

| What you want | Command |
|---|---|
| Install everything (once) | `pip install -r requirements.txt` |
| **Start the app** | `python main.py` |
| Check nothing is broken | `python -m pytest -q` |

### Teach it your own hand (makes it work better for you)

| What you want | Command |
|---|---|
| Record **words & gestures** (it shows a countdown, you sign) | `python scripts/collect_sign_samples.py --signer me --per-sign 8 --auto --signs Hello "Thank you"` |
| Record the 5 gestures (Namaste, Hug, Thumbs up, Good luck, Okay) | `python scripts/collect_sign_samples.py --signer me --per-sign 12 --auto --signs Namaste Hug "Thumbs up" "Good luck" Okay` |
| Retrain **words & gestures** (2 steps, ~10 min) | `python scripts/train_models.py --build --no-pose` then `python scripts/train_models.py --dynamic --no-pose --refit-model lstm --refit-hidden 64 --refit-epochs 90` |
| Record **letters & numbers** from your hand | `python scripts/collect_asl_samples.py --auto --rounds 2` |
| Retrain **letters & numbers** | `python scripts/train_asl.py` |

The recording scripts ask you to type `I CONSENT` first (or add `--yes-i-consent`). Press `Q` or `Esc` to stop.
They save only numbers (hand dot positions), never video or pictures.

### Start from scratch (only if the data folders are empty)

| Step | Command |
|---|---|
| Download the word-sign videos | `python scripts/prepare_dataset.py` |
| Turn videos into hand-dot numbers | `python scripts/extract_landmarks.py --workers 4` |
| Turn the letter/number photos into numbers | `python scripts/extract_asl_landmarks.py --workers 8 --max-side 512` |
| Train the models | the retrain commands above |

### Experiments (optional)

`python scripts/tune_user_sessions.py --workers 5` compares model settings on your own recording sessions.

## 2. How it works - the big picture

Think of it like a person watching you:

1. **Eyes** - the webcam takes a picture many times a second.
2. **Finding the hand** - a Google tool (MediaPipe) draws **21 dots** on each hand (finger tips, knuckles, wrist).
3. **Turning the hand into numbers** - the dots become a list of numbers that describe the hand shape, independent of hand size or distance.
4. **The brain** - a trained model looks at the numbers and says which sign it is.
5. **Safety checks** - it only accepts a sign if the model is sure, the sign stays steady, and it is not a repeat.
6. **Output** - the sign appears as big text, goes into your sentence, and can be spoken.

Everything runs on your own computer. No internet, no account, no video is saved.

## 3. The two modes

| | Alphabet & Numbers | Words & Gestures |
|---|---|---|
| Signs | 36: A-Z and 0-9 | 22: Hello, Alright, Thank you, ... plus Namaste, Hug, Thumbs up, Good luck, Okay |
| Kind of sign | **Still** hand shape - one picture is enough | **Moving** - needs a short video (30 frames) |
| Model | MLP neural network (scikit-learn) | LSTM neural network (PyTorch), 5 copies averaged |
| Trained on | 36,000 photos of 10 people + your recordings | Sign videos from the INCLUDE dataset + your recordings |
| How you use it | Hold the sign steady for about a second | Sign, then lower your hands; the word appears |

Why two models? A letter is a frozen shape, so a simple model is enough and is fast. A word is a movement over time,
so the model needs a memory of earlier frames - that is what an LSTM does.

Why 5 copies (an "ensemble")? One model can be unlucky. Five trained slightly differently vote together, which is steadier.

## 4. What each tool is for

| Tool | Why we used it |
|---|---|
| **Python** | Main language; all the AI libraries are for it |
| **PySide6** | Builds the window, buttons, dropdown and the live camera view |
| **OpenCV** | Reads the webcam and the videos |
| **MediaPipe** (Google) | Finds the 21 hand dots; runs offline and fast |
| **NumPy / SciPy** | Number crunching on the hand dots |
| **scikit-learn** | The letters/numbers model (MLP, plus Random Forest and SVM for comparison) |
| **PyTorch** | The words/gestures model (LSTM) |
| **pyttsx3** | Speaks the text with Windows' own voice, offline |
| **SQLite** | Small local database that logs recognised signs |
| **YAML file** (`config/settings.yaml`) | Settings like language, camera, and the minimum confidence |
| **pandas / matplotlib** | Tables and charts in the evaluation reports |
| **pytest** | 158 automatic tests so changes don't break things |
| **Datasets** | INCLUDE (word videos) and ASL-HG (letter/number photos, 10 people) - both open licences |

Why hand dots instead of the raw picture? The dots ignore your background, clothes and lighting, so the model has far less to
get confused by, it needs much less data, and it runs fast on a normal PC.

## 5. How the screen helps you

- **Dropdown** at the top picks the mode.
- **Banner** under the camera always tells you what to do ("Show a letter... hold it still").
- **Detected** shows the sign in big letters; if it is wrong, **tap the right one** in the small buttons.
- **Alphabet mode extras:** word suggestions, automatic space when you lower your hand, a Letters / Numbers switch (removes confusing pairs like 6 and W), **Make sentence** (capital letter + full stop), and **Speak**.
- **Speak** reads your text aloud.

## 6. Where things are

```
main.py                      starts the app
config/settings.yaml         settings
src/visionsense/
  ui/                        the one window and its look (theme.py = colours)
  vision/                    camera, hand finder, turning hands into numbers
  recognition/               the brains: models, steadiness checks, word suggestions
  training/                  code that trains and tests the models
  speech/                    text to speech
  storage/                   the database
scripts/                     the commands in section 1
data/                        photos/videos (not shared), hand numbers, word lists
models/                      trained models (not in the repository; created by the training scripts)
reports/                     accuracy results (real numbers only)
tests/                       the automatic tests
```

## 7. Honest accuracy

- **Alphabet & Numbers:** about **88%** on photos of people the model never saw; about **74%** on one user's own hand (about **76%** letters-only, **89%** numbers-only). Look-alikes (R/U, M/N, V/W) get confused.
- **Words & Gestures:** about **50%** on a new recording session of the same person; the new gestures scored well on a small test (Okay 6/6, Good luck 4/6). More recordings on different days improve it.
- It recognises **separate signs**, not full sign-language conversation.

## 8. If something goes wrong

- **Camera does not open:** another program (Zoom, browser) is using it - close it.
- **Very slow or choppy:** the room is dark (cameras slow down in the dark) or the PC is busy - add light.
- **"Model is missing":** run the matching retrain command in section 1.
- **No voice:** check the PC volume and that Windows has a speech voice installed.
