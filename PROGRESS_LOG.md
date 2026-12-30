# VisionSense - Progress Log

**Last verified:** 2026-10-31 (Windows 11, Python 3.12)
**Verification:** `pytest` -> **115 passed** (21 deprecation warnings from sqlite3 datetime adapters). Everything marked DONE below exists on disk; items marked NOT DONE were checked and are missing.

---

## 1. Summary

The application code is largely written (vision engine, controller, recognition classes, UI, storage, training code, tests).
**No model has been trained yet**, so Sign Language Studio and Model Analytics have no real predictions or metrics to show. The dataset pipeline is partly complete: 145 Greetings clips are downloaded and have landmarks extracted.

---

## 2. Milestone status

| # | Milestone | Status | Detail |
|---|---|---|---|
| 1 | Project foundation | DONE | Structure, `config/*.yaml`, config loader, logger, SQLite schema, `.gitignore`, `requirements.txt` |
| 2 | Vision engine | DONE (code + tests) | Camera manager (QThread), MediaPipe Tasks hand detector (`models/hand_landmarker.task` present), landmark/feature extraction, temporal buffer, visualization |
| 3 | Gesture Control Studio | DONE (code + simulated tests) | Cursor mapping + smoothing, pinch hysteresis/cooldown, scroll, calibration, safety manager, action whitelist, controller engine, custom gestures. **Not verified with a live webcam/real cursor.** |
| 4 | ISL dataset + training | **PARTIAL** | Download, landmark extraction and training code done; **training never run** |
| 5 | Sign Language Studio | Code DONE, **not functional end-to-end** | UI, `sign_engine`, confidence filter, smoother, sentence builder, TTS exist; no trained model to load |
| 6 | Integration | Mostly done | Main window, sidebar, shared context, modes in separate engines. No integration/shutdown test |
| 7 | Testing + docs | **PARTIAL** | 115 unit tests pass; **no README**, no live-hardware test notes |

---

## 3. DONE

**Infrastructure**: `config/settings.yaml`, `config/gesture_mappings.yaml`, `utils/config_loader.py`, `utils/logger.py`, `utils/runtime_stats.py`.

**Storage**: `storage/database.py`, `storage/history_repository.py` (settings, recognition/translation history, custom gestures, training history, model metadata). Tested in `test_storage.py`.

**Vision**: `camera_manager`, `hand_detector`, `landmark_extractor`, `feature_extractor`, `hand_tracker`, `visualization`.

**Recognition (Mode 1)**: `static_classifier` (RF/SVM/MLP), `dynamic_classifier` (LSTM/GRU, PyTorch), `gesture_smoother`, `confidence_filter`, `sentence_builder`, `sign_engine`; `speech/text_to_speech` (pyttsx3).

**Controller (Mode 2)**: `safety_manager`, `gesture_mapper`, `cursor_controller`, `action_executor`, `calibration`, `controller_engine`, `custom_gestures`. Separate from the ISL classifiers.

**UI**: `main_window`, `dashboard`, `sign_language_studio`, `gesture_control_studio`, `learning_center`, `analytics`, `settings`, `common`, `context`.

**Training code**: `dataset_loader`, `include_dataset` (+ `remote_zip` partial-zip download), `preprocessing`, `train_static`, `train_dynamic`, `evaluate`, `model_manager`. Scripts: `prepare_dataset.py`, `extract_landmarks.py`, `train_models.py`.

**Data actually obtained**
- Source: INCLUDE dataset (Zenodo 4010759, **CC-BY-4.0**; license/citation in `data/annotations/DATASET_LICENSE.md`). Raw videos git-ignored.
- Official train/test CSV link is a 404, so a burst-grouped held-out split is generated instead.
- Manifest: 145 clips, **7 signs, all from the Greetings category** (Hello, How are you, Alright, Good Morning, Good afternoon, Good evening, Good night; ~18-22 clips each).
- Landmarks extracted for all 145 clips with 0 failures -> `data/processed/landmarks/*.npz`.

**Tests (115 passing)**: controller engine, controller safety, landmarks, preprocessing, recognition, sentence builder, storage.

---

## 4. NOT DONE / REMAINING

### Blocking for acceptance
1. **Train models.** `models/static`, `models/dynamic`, `models/controller` are empty. Run `python scripts/train_models.py`. Currently missing: `data/annotations/splits.csv`, `data/annotations/vocabulary.json`, any `reports/*` output.
2. **Real evaluation reports** (accuracy, macro P/R/F1, confusion matrix, latency) into `reports/static_model`, `dynamic_model`, `controller_model`. Analytics page will correctly show "not trained" until then.
3. **README.md** (setup, run, train, limitations). Does not exist.
4. **Live verification** of both studios with a real webcam: camera open/release, cursor movement, pinch click, scroll, ESC/emergency stop, ISL prediction. Only simulated tests exist.

### Dataset issues
5. **Vocabulary is only 7 signs** (spec asks ~15-30), single category. Also check that raw download finished: `logs/prepare_dataset.log` stopped at 336/358 and `visionsense.log` shows several `IncompleteRead`/DNS download errors (resumable; re-run `scripts/prepare_dataset.py`). 334 raw files on disk vs 145 in the manifest, so the manifest covers a subset.
6. Expand manifest to more categories (e.g. Pronouns, others) to reach 15+ signs, then re-extract.
7. Controller gesture model (`models/controller`) - spec wants a dedicated classifier/report; currently rule-based geometry only.

### Testing gaps
8. Missing tests named in spec: app navigation, camera start/release, model loading, application shutdown, camera-disconnect handling, integration test with a recorded video.
9. Fix sqlite3 datetime adapter deprecation warnings (Python 3.12).

### Polish / advanced
10. Adaptive recognition (consent-gated sample storage) - verify implemented; Learning Center has gesture practice, confirm consent flow.
11. Real-time FPS / false positive / false negative figures in Analytics need real runs to populate.
12. Document limitations: isolated signs only, small vocabulary, signer-limited dataset, not full ISL translation.

---

## 5. Correction to the previous log

The earlier version of this file said to "generate realistic sample landmark data to train baseline models". **Do not do that** - the project rules forbid fabricated training data. Train only on the extracted INCLUDE landmarks (or user-collected samples with consent). That earlier log also listed the training scripts and tests as pending; they are now written and passing.

## 6. Suggested next steps (in order)

```
python scripts/prepare_dataset.py          # finish/resume downloads (optionally add categories)
python scripts/extract_landmarks.py        # only if new clips were added
python scripts/train_models.py             # real training + reports
python -m pytest -q
python main.py                             # live check of both studios
```
Then write README.md and add the missing tests.

---

## 7. Update 2026-10-31 (training run)

* Downloaded 357/358 INCLUDE clips (17 signs: Greetings + Pronouns); landmarks extracted for all, 0 errors.
* Added README.md, 66 new tests (181 pass), fixed sqlite3 datetime deprecation warnings.
* `python scripts/train_models.py` ran. Real results (17 classes, chance ~6%, 51 test clips; split is burst-grouped, NOT signer-independent):
  * **Static models: NOT trained.** All 17 signs measured as dynamic (motion >= 0.30), 0 static signs. Report status = not_trained.
  * **LSTM:** val macro-F1 0.698, test acc 0.373, test macro-F1 0.298, 0.97 ms.
  * **GRU:** val macro-F1 0.800, test acc 0.392, test macro-F1 0.337, 2.47 ms.
* Large val->test gap suggests overfitting / small data (13 train clips per sign). Models are weak; do not present as reliable.
* Still open: improve dynamic accuracy (augmentation, regularisation, more clips/categories), live-webcam checks, controller model report.

## 8. Update: accuracy-improvement attempt (dynamic models)

* Added `fixed_epochs` option to `DynamicGestureClassifier.train` and a final **refit on train+validation** step in `training/train_dynamic.py` (epochs/params fixed from validation; test split untouched; saved as `reports/dynamic_model/<name>_refit.json`, noted in summary.json).
* Scratch experiments (5 seeds, test n=51, so very noisy): seed-to-seed test accuracy ranges 28-49%. Averaging 5 seeds: LSTM ~49%, GRU ~41%. Refit on train+val: GRU ~46% mean over seeds (LSTM ~43%).
* Shipped model (single seed 42, GRU refit, 74 epochs): **test accuracy 39.2%, macro-F1 0.353** (was 39.2% / 0.337). I.e. essentially unchanged for this seed; the gain seen over seeds is within noise.
* Seed ensembling is NOT implemented (would need ensemble save/load + sign_engine changes).
* Conclusion: accuracy is limited by data (13 clips/sign), hand-only features (pointing/body-location signs, e.g. he/she/you, are confused) and a non-signer-independent split. Real gains need more clips/signers, multi-seed ensembling, or body/face features.

## 9. Update: body-pose features + live integration

* Downloaded `models/pose_landmarker_full.task` (Google MediaPipe, 9.4 MB; user-approved). Other AI4Bharat/INCLUDE assets (code, pretrained weights) were **not** downloaded.
* New: `vision/pose_detector.py`, `scripts/extract_pose.py` (357/357 videos, 0 errors, `data/processed/pose/`), `pose_frame_features` (39 body-relative channels; sequences 140 -> 179-D), `train_models.py` uses pose automatically (`--no-pose` to disable), `scripts/cross_validate_dynamic.py`.
* Live path: `VisionWorker(with_pose=True)` -> `FrameResult.pose` -> `SignRecognitionEngine.process(..., pose, pose_found)`. A pose-trained model without a visible body is rejected ("step back so your shoulders are in view"). Hands-only models still work.
* Tests: 190 pass (new `tests/test_pose_features.py`, 9 tests, synthetic data). Live webcam pose path NOT hardware-tested.
* Accuracy (honest picture, 17 signs):
  * Fixed test split (latest session, 51 clips): shipped LSTM refit 47.1%, macro-F1 0.405.
  * Leave-one-session-out CV over all 357 clips (pose features, 60 epochs): GRU 71.2%, LSTM 74.0%, GRU 3-seed ensemble 76.0%; hardest session 56-61%. Full results: `reports/dynamic_model/cross_validation.json` (written when `scripts/cross_validate_dynamic.py` finishes).
  * **Target of 85-90% NOT reached.** Not signer-independent (signer ids unpublished). Likely needs more clips per sign / more signers.
* Not done: seed-ensemble in the live model; adding more INCLUDE categories; live webcam validation.

## 10. Update: seed ensemble in the live model

* `recognition/dynamic_classifier.py`: new `DynamicEnsemble` (probabilities averaged; same interface; loads old single checkpoints as an ensemble of one). `ModelManager` now loads `DynamicEnsemble`; status reads `<name>_refit.json` for the shipped model. Tests: 194 pass (`tests/test_dynamic_ensemble.py`, 4 new).
* Retrained: 5-seed LSTM ensemble refit on train+val (fixed 33 epochs). **Fixed test session: accuracy 47.1% (unchanged), macro-F1 0.430 (was 0.405).** No accuracy gain on this hardest session; the earlier CV gain (GRU 71% -> 76% with 3 seeds) is not visible here.
* LSTM won selection on validation (0.839 macro-F1) but its val-loss epoch (33) may under-train the refit; GRU (74 epochs) was not selected. Possible follow-up: select by validation accuracy/F1 epoch, or ship the GRU ensemble.
* `scripts/cross_validate_dynamic.py` was still running when this was written; final numbers will be in `reports/dynamic_model/cross_validation.json`. So far: GRU single 71.2%.
* Still not reached: 85-90%. Still not done: live webcam test.

## 11. Update: tuning by leave-one-session-out CV

* New `scripts/tune_dynamic.py` (parallel; 8 configs x 5 sessions x 3 seeds -> `reports/dynamic_model/tuning.json`). `train_models.py` gained `--refit-model/--refit-hidden/--refit-epochs`.
* Cross-validated accuracy, all 357 clips, 3-seed ensembles (per-session range in tuning.json):
  * **LSTM 90 epochs, hidden 64: 79.3%** (sessions 68-85%) <- best
  * LSTM 50/64: 77.1% | LSTM 50/128: 76.8% | GRU 90/64: 76.0% | LSTM 90/128: 76.0% | GRU 50/64: 74.9% | GRU 90/128: 74.6% | GRU 50/128: 74.0%
* Shipped: 5-seed LSTM ensemble, hidden 64, 90 epochs, refit on train+val (`python scripts/train_models.py --dynamic --refit-model lstm --refit-hidden 64 --refit-epochs 90`).
* **Fixed test split (latest session only, 51 clips): 47.1% accuracy, macro-F1 0.420** - unchanged. That split is the most temporally distant session and the hardest; the CV figure (79%) averages over all sessions. Both are reported; neither is signer-independent.
* **85-90% target NOT reached** (best honest estimate ~79%, new-session accuracy 47-68% on the hardest session). Next levers: more clips/signers, more INCLUDE categories, live webcam validation. 194 tests pass.

## 12. Update: own-data collection (new-signer samples)

* Finding: INCLUDE has no further clips for the current 17 signs (all 358 listed clips used); extra categories would add *new* signs and would likely lower accuracy. Nothing more was downloaded.
* New `scripts/collect_sign_samples.py`: records YOUR takes from the webcam after a typed consent phrase; saves only hand + pose landmark numbers (no video/images) to `data/processed/{landmarks,pose}/custom__*` and `data/annotations/custom_manifest.csv`. **Not yet run - needs the user at a webcam.** Interactive window path not hardware-tested (consent refusal and `--help` verified).
* `build_datasets(custom_manifest=...)` + `train_models.py` fold custom clips into the **train split only** (`--no-custom` to ignore); validation/test stay pure INCLUDE. Tests: `tests/test_custom_samples.py` (2). Full suite: 196 pass.
* To use: `python scripts/collect_sign_samples.py --signer me --per-sign 8`, then `python scripts/train_models.py --refit-model lstm --refit-hidden 64 --refit-epochs 90`, then try the Sign Language Studio.
* Caveat: your own clips cannot be scored by the held-out test (train-only by design); judge them live. Accuracy 85-90% still unverified/not reached on held-out data.

## 13. Update: own recordings added and model retrained

* Recorded 136 takes (8 x 17 signs, signer "me", `collect_sign_samples.py --auto`, consent given in chat; landmarks only, no video). Fixed three issues on the way (per-take wait raised to 10 s; summary/report names now match the shipped model).
* Experiment (5-seed LSTM ensemble, 90 epochs, hidden 64), own takes 7-8 held out (34 clips):
  * trained on INCLUDE only -> **17.6%** on own signing (macro-F1 0.063): the INCLUDE-only model hardly transfers to a new person/camera/room.
  * INCLUDE + own takes 1-6 -> **82.4%** on own held-out takes (macro-F1 0.814). *Optimistic*: takes 7-8 were recorded back to back with 1-6 (same clothes, lighting, session). Real new-session accuracy for you will be lower; re-record on another day to measure it.
  * INCLUDE fixed test (51 clips): 51.0% -> 52.9% in this experiment.
* Shipped model: 5-seed LSTM ensemble (hidden 64, 90 epochs) trained on INCLUDE train+val + all 136 own takes. INCLUDE fixed test: 45.1% accuracy, macro-F1 0.405 (51 clips; noisy, different population from the added takes). 196 tests pass.
* Honest status: **85-90% is not demonstrated on held-out data for a new signer.** It works much better for the recorded user (live check pending), and mainly for them. Best next step: try the Sign Language Studio live; for other users, record more signers.

## 14. Update: speech fix + Sign Studio usability (user feedback)

* **Speech bug (root cause found by test):** pyttsx3/SAPI5 on Windows speaks the first phrase, then later `runAndWait()` calls return instantly with no sound. Fix in `speech/text_to_speech.py`: a fresh engine per utterance, discarded afterwards (verified: every phrase 1.4-1.9 s incl. after stop). Existing tests unchanged and passing.
* **Studio usability:** one **Start** button (camera + recognition together); big live **status banner** (Ready / Signing... / Recognised / Not recognised + reason / step back); rejection **reasons** from the engine (`SignFrameResult.reason`); **top-3 guess buttons** to click-correct a word.
* Threshold check (INCLUDE+own takes 1-6 model, own held-out takes 7-8): at the default 60% threshold + 0.10 margin the model accepts 88% of takes at 90% precision; lowering it mostly adds errors, so the default stays 60%.
* Tests: 198 pass (+`test_rejection_gives_a_reason...`, +3 headless studio tests). Not checked on a real screen/webcam by me - user confirmation pending.

## 15. Update: live accuracy diagnosis + second varied session

* User report: live recognition only worked for Hello/Alright/I/we. Replay of the 136 recorded takes through the live engine path: 132/136 correct (4 rejected) -> **no engine bug**; the issue is generalisation (8 near-identical takes per sign). The earlier 82% "own held-out takes" figure was inflated (same recording run) - flagged.
* `confidence_threshold` in settings.yaml had become 0.95 (slider); reset to 0.6.
* Recorded session 2: 68 varied takes (4 x 17, signer `me2`, with per-take variation prompts: speed/position/distance). **True held-out accuracy of the previous model on session 2: 47.1%** (68 clips).
* Fix attempts on session 2 (train INCLUDE + session 1; 3-seed LSTM ensemble): baseline 47.1% | drop absolute wrist position 45.6% | oversample own takes x3 35.3% | both 39.7% | own takes only 17.6%. None helped.
* Learning curve: adding 2 of 4 session-2 takes/sign to training -> 61.8% / 67.6% on the other 2 (same-session, so optimistic). More *varied* takes of the user is what helps.
* Shipped: LSTM ensemble trained on INCLUDE + all 204 own takes. Next: user retests live; record a third session on another day/lighting for an honest check. Rejected outside repo harshbg/Sign-Language-Interpreter-using-Deep-Learning (ASL, static image CNN, TF/Keras - unusable for ISL words).

## 16. Update: Gesture Control speed

* User: gesture control works but is slow. Measured: hand detection with max 2 hands = 30 ms/frame vs 14 ms with 1 hand (sample video, 480 px). Gesture Control Studio requested 2 hands though cursor control uses one; now `max_hands=1` (all safety settings unchanged). Sign Studio measured 18 FPS / 49 ms (hand + pose). 200 tests pass. Live FPS after the change: pending user check (Detection ms / FPS labels in the studio).
* If still laggy: raise One-Euro responsiveness (lower smoothing slider), stability_frames 3 -> 2, or lower camera resolution.

## 17. Update: right click + scroll fixes (user feedback)

* User: faster now (one-hand tracking), but right click and scroll misbehaved. Reproduced with synthetic hands + natural tremor (`ControllerEngine._two_fingers`): at tremor 0.006 the old logic gave 0 right clicks and 6 jittery +-1 scrolls; right click also stayed armed after a scroll (could fire by surprise when pausing).
* Fix: two-finger position is low-pass filtered; scrolling only starts after the hand moves > `dwell_tolerance` (now 0.025) from where it was held; a scroll ends after 0.35 s of rest; direction reversals restart accumulation; at least 1 notch per trigger; right click is disarmed after any scroll until the pose is left and re-entered. Safety/whitelist/cooldowns untouched.
* Result (simulated): tremor 0.003 / 0.006 -> exactly 1 right click, 0 scrolls; steady up/down motion -> scrolls in the right direction, no right click; pause after scroll -> no right click. Heavy tremor 0.010 (~6 px) can still misfire. 5 new tests; 207 pass. Live check pending.
* Usage: right click = hold index+middle still ~0.8 s; scroll = move the hand deliberately up (scroll up) or down. If the direction feels reversed, say so (one-line change).

---

## 18. NEW DIRECTION (2026-10-31): "Sign Language Detector Studio" + multiple sign languages; Gesture Control dropped

### The new idea
* The app becomes a **Sign Language Detector Studio** with a **language selector**:
  1. **Indian Sign Language (ISL) - words**: existing pose+hands LSTM ensemble (17 words incl. *Alright*; more words later, e.g. Colours).
  2. **American Sign Language (ASL) - alphabet A-Z and digits 0-9**: new static landmark classifier (RF/SVM/MLP) trained from the open **ASL-HG** dataset.
* **Gesture Control Studio (touchless mouse) is removed entirely** at the owner's request (UI, controller package, tests, config, docs, `pyautogui`). Backup zip kept outside the repo: `%TEMP%\visionsense_backup_before_gesture_removal.zip` (src, tests, config, scripts, README, log).
* Owner shared two GitHub repos to include. Findings (read-only, nothing from them executed or downloaded):
  * `harshbg/Sign-Language-Interpreter-using-Deep-Learning` (MIT): ASL, 44 characters, image CNN (Keras). No gesture images / trained model in the repo.
  * `Arshad221b/Sign-Language-Recognition` (Apache-2.0): ASL letters via Sign Language MNIST (28x28 Kaggle images, 24 letters, no J/Z, no digits); ships Keras `.h5` models.
  * Decision: do **not** load their `.h5` models (pickle/Lambda code risk, 28x28 images unusable with MediaPipe, TF stack). Use their *idea* (ASL alphabet) but train our own landmark model on a proper dataset.
* Dataset chosen (owner approved the download): **ASL-HG** - 36,000 JPG images, 36 classes (A-Z, 0-9), 10 signers, 1,000 images/class, **CC BY 4.0**, doi 10.17632/j4y5w2c8w9.1, zip 1,210,961,700 bytes -> `data/raw/ASL_HG/` (git-ignored). Hand-landmarks only are stored for training.

### Done so far (this direction)
* Repos inspected; dataset licence/size/access verified; owner approvals obtained (ASL-HG download; Colours chosen as the next ISL category - will ask again before downloading, 2.8 GB).
* Project backed up before deletion; Gesture-Control removal handed to a background agent (running at time of writing - not yet verified by me).
* ASL-HG download restarted after a failed first attempt (Mendeley returned 502 and the error body was saved as a 1 KB "zip"; deleted; new script checks exact size + zip integrity, 6 retries).

### Remaining (in order)
1. Verify the Gesture-Control removal: tests green, app imports, no leftover `pyautogui`/controller references; review what the agent changed.
2. Finish/verify the ASL-HG download (size + integrity), unzip to its own folder, inspect structure (raw vs processed images, signer/folder naming) and licence file.
3. `scripts/extract_asl_landmarks.py`: images -> MediaPipe hand landmarks (IMAGE mode, one hand, drop failures), cache as `.npz`; record detection rate per class (class "0" has a two-hand variant).
4. Signer-independent split (hold out whole signers if the file names/folders reveal them; otherwise be explicit that the split is not signer-independent), train RF/SVM/MLP, evaluate (accuracy, macro P/R/F1, confusion matrix, latency), save to `models/asl_static/` and `reports/asl_static/` - real numbers only.
5. UI: rename the page **Sign Language Detector Studio**; language selector (ISL words | ASL alphabet+numbers); ASL mode = per-frame static recognition with stability smoothing + letter/number builder (spell words/numbers), reuse banner / top-3 candidates / speech.
6. Sidebar / dashboard / README / Learning Center updates for the two languages; Analytics page shows both models' real reports.
7. Add ISL **Colours** (11 signs, 2.8 GB) after asking for download approval; retrain ISL (accuracy will likely drop with more classes - report honestly). Consider more own-recorded takes for new words.
8. Tests for every new piece (landmark extraction, ASL classifier load/predict, language switching, no cross-language leakage); run full suite.
9. Final development summary: features, tests, real metrics, known limits (static letters only; J and Z need motion; ASL-HG studio-style images from 10 signers; webcam accuracy unverified until tried live).

### Known limits to state honestly
* ASL accuracy on dataset images will be higher than on a live webcam with a new user/background; J and Z are motion letters (single-frame classification can only approximate them).
* ISL live accuracy is good for the recorded user only (47% on a fresh varied session before adding it to training); other signers unverified.
* Nothing about the new studio has been run on a live webcam yet.

---

## Gesture Control removed (2026-10-31)

The owner decided to drop the touchless-mouse feature entirely. Earlier sections above describe it as it was; it no longer exists.

- **Deleted:** `src/visionsense/controller/` (whole package), `ui/gesture_control_studio.py`, `config/gesture_mappings.yaml`, `config/calibration.json`, `tests/test_controller_engine.py`, `tests/test_controller_safety.py`, `tests/test_mode_isolation.py` (all control-vs-sign isolation tests), `models/controller/`, `reports/controller_model/`. `tests/hand_factory.py` kept (used by other tests).
- **Edited:** main_window (5 pages, data-driven `PAGE_DEFS`, no ESC emergency stop), dashboard (only the Sign Language card; `mode_cards` list), context (no `custom_store`), settings (no controller card), learning_center (only the Sign vocabulary tab; Control gestures and Custom gestures tabs removed, the latter depended on the control package), analytics (no Controller tab), config_loader + settings.yaml (no `controller:` section, no gesture-mapping loading), database (no `custom_gestures` table or methods; old databases that still contain the table open fine, it is simply ignored), model_manager, requirements.txt (pyautogui dropped), README, test_app_shell, test_camera_manager (owner name only), test_storage (+ old-database test).
- **Tests:** `python -m pytest -q` -> 133 passed.

### 18.1 Progress (same day)
* Gesture-Control removal **verified by me**: 133 tests pass, app imports, no pyautogui/controller references left in src/tests/config/scripts/requirements (agent's report confirmed). Learning Center "Custom gestures" tab was removed with it.
* Built (not yet usable until the ASL model exists): `ModelManager` kind `asl` (`models/asl_static/best_asl.joblib`, `reports/asl_static/`, vocabulary `data/annotations/asl_vocabulary.json`); engine re-arms on a *different* static sign so fingerspelling needs no hand-lowering between different letters; studio renamed **Sign Language Detector Studio** with a **language selector** (ISL words | ASL alphabet+numbers), per-language engine, letters spelled into one text with a Space button; dashboard/sidebar labels updated.
* ASL-HG download in progress (~570 KB/s, ~1.2 GB). Still to write: `scripts/extract_asl_landmarks.py`, `scripts/train_asl.py` (need the zip's folder structure first), tests for language switching/spelling.

### 18.2 ASL alphabet + numbers: trained, integrated (2026-10-31)
* Download of ASL-HG verified (1,210,961,700 bytes, zip CRC ok; two inner zips). Download was restarted twice (a 502 error saved as a "zip"; then two copies of my script wrote the same file because `pkill` is missing on this machine) - the final version resumes after drops and checks size + CRC.
* `scripts/extract_asl_landmarks.py`: 36,000 photos -> 71,962 landmark vectors (each photo as-is + mirrored), hand found in ~100 % of photos (H 98.4 %); 23 min with 8 workers. Filenames carry the signer (P1-P10).
* **Bug fixed:** scikit-learn broke `RandomForest(class_weight='balanced')` for string labels mixing digit-like and letter names; `StaticGestureClassifier` now fits on integer codes (regression test added).
* `scripts/train_asl.py` (signer-independent: train P1-P7, val P8, test P9-P10; 50,395 / 7,167 / 14,400 samples). **Test results (unseen signers):** RF 82.7 %, SVM 86.8 %, **MLP 85.1 % (macro-F1 0.841) - saved, chosen by validation macro-F1**; per-signer 85.8 % / 84.4 %. SVM scored higher on test but validation picks the model (not changed afterwards).
* Weak classes (genuine ASL look-alikes, not a bug): R read as U (399/400), K as 2, W <-> 6, 2 / V. With a character-set restriction: **letters-only 89.9 %, numbers-only 98.8 %**.
* Studio: **Signs to recognise** selector (letters+numbers / letters only / numbers only) masks classes in the engine (`allowed_signs`). README updated. Tests: 141 pass (new: charset, allowed_signs masking, digit/letter label regression, language switching).
* Not yet verified live on a webcam. Colours (ISL) not downloaded. Remaining: live check, final summary.

### 18.3 First live report on the new studio (2026-10-31, evening)
* User: "worst, not recognizing; not starting from dashboard; I do anything and it says Hello / Good evening".
* Causes found: (1) the studio opens in **Indian** mode by default, so ASL needed manual switching, and the dashboard had one generic card; (2) `recognition.confidence_threshold` had been dragged to **0.45** in settings (default 0.6), which lets almost any hand movement be accepted as an Indian word; (3) the ASL model was trained on studio photos of 10 other people - live accuracy on the user's webcam is **unmeasured and probably much lower** (the ISL experience: own-takes lifted accuracy a lot).
* Fixed: dashboard now has **two cards (American / Indian) that open the studio in that language** (`set_language`); threshold slider floor raised 30 -> 50 and the value reset to 0.6; tests added (23 in test_app_shell).
* Built `scripts/collect_asl_samples.py` (consent-gated, landmarks only, reference photo + countdown, `--auto`) that also prints the CURRENT model's accuracy on the user's own frames. Next: run it, then add the user's frames to `train_asl.py` (train-only, with a held-out round for an honest live number) and retrain.
* Still open: ISL "anything -> Hello/Good evening" (open-set problem: the model always picks one of 17 words; options: ensemble-agreement rejection and/or a recorded "no sign" class).

### 18.4 ASL on the user's own hand (2026-10-31, night)
* Recorded 2 rounds x 36 signs (3,868 landmark frames; consent given in chat; no video). **Old model on the user's hand: 66.6 %** (letters-only 77.4 %, numbers-only 61.7 %; 0 % on 2, 4, 6, 9, K, R, X, Z).
* Weighting experiment (own round 0 in training, own round 1 held out; MLP): no own data 67.5 %; own data x1 73.7 %, x5 70.2 %, x15 72.2 % -> weight 1 kept. With the character-set restriction on the held-out round: letters-only 75.8 %, numbers-only 89.0 %.
* `train_asl.py` now adds `data/processed/asl_custom/*.npz` to the TRAIN split only (`--no-custom`, `--custom-weight`). Retrained: **MLP selected, unseen-signer test 87.9 % (macro-F1 0.872)**, per-signer 89.4 % / 86.4 %; SVM 87.5 %, RF 81.5 %. 54,263 / 7,167 / 14,400 samples.
* Honest live estimate for this user: ~74 % (all), ~76 % letters, ~89 % numbers (the held-out round came from the same session, so still somewhat optimistic). Remaining failures are ASL look-alikes (R/U, N/M/E, S/A/T, V/W, O/0, D/0, F/9, W/6).
* Still open: Indian-mode open-set problem ("anything -> Hello"), Colours words (download not yet approved again), live confirmation by the user of the retrained model.

### 18.5 Indian weak-sign session redone (2026-10-31, night)
* User reported ISL misses: Good afternoon, Good evening, he, she, it, I. Recorded a session (`--signer me3`) but the user judged it wrong, and the terminal showed the camera dropping from 17-18 fps to 4-6 fps (dim room / busy PC) plus many no-hand discards -> **deleted all me3 takes** (manifest rows + landmark/pose files); training data unchanged (204 own takes: me 136, me2 68).
* Recorder improved: live fps check with an on-screen "TOO SLOW" warning, takes under 10 fps are rejected, and a filmstrip of the real sign (frames of an INCLUDE video of that sign) is shown during each take so the user can copy the movement.

### 18.6 Indian weak signs: clean session recorded and model retrained (2026-10-31, night)
* Session `me3` redone properly: 36 takes (6 each of Good afternoon, Good evening, he, she, it, I), 12-20 fps, no slow takes.
* **Honest check before retraining** (current shipped model on the 36 unseen takes, direct classification): **50.0 %** - Good afternoon 6/6, Good evening 0/6 (read as How are you / you / you (plural)), he 3/6, she 2/6, it 2/6, I 5/6.
* Retrained (5-seed LSTM ensemble, hidden 64, 90 epochs; 240 own takes in train: me 136, me2 68, me3 36). Held-out check (train on me3 takes 1-4, test takes 5-6, 12 clips, same session so optimistic, 3-seed ensembles): without the new takes 75 %, with them 100 %. Replay of all 240 own takes through the live engine decision path: 239 correct, 1 rejected. Fixed INCLUDE test split: 49.0 % (51 clips, different population; not a measure of the user's live accuracy).
* Not verified live by the user yet. Known open: Indian mode still accepts some random hand movement (no "no sign" class); Colours words not added.

### 18.7 ASL sentence framing (2026-11-01)
* Request: build sentences through ASL since the alphabet works. Done in the studio's American mode: `recognition/word_suggester.py` (ranked word list `data/annotations/common_words.txt`, ~520 common words; weighted edit distance where look-alike substitutions R/U, M/N, V/W, S/A/T, O/0, W/6 ... cost 0.35), word **suggestion buttons** (prefix + one look-alike mistake), **auto-space** after 2 s with no hand, **Frame sentence** (single spaces, capital first letter, standalone "I", full stop; `?`/`!` kept) and **Speak sentence** reading the framed text; duplicate-letter suppression shortened to 0.8 s for double letters (LL, EE).
* Suggestions never change text on their own; the user clicks. Tests: `tests/test_word_suggester.py` (12) + 5 studio tests; all pass.
* Not verified live by the user. Word list is small and English only; no grammar model.
* Meanwhile `scripts/tune_user_sessions.py` (leave-one-of-the-user's-sessions-out, 10 configs) is running for the Indian model; results will be in `reports/dynamic_model/user_session_cv.json`.

### 18.8 One-window redesign (2026-11-01)
* Request: one window, language dropdown, new colours/design, remove Dashboard / Learning Center / Model Analytics / Settings, accuracy numbers, threshold slider and other clutter; make it easy to use.
* Done: `ui/main_window.py` is now a bare window around **one screen** (`sign_language_studio.py`, rewritten): top bar with title + **language dropdown** (American letters & numbers | Indian words; choice remembered in `ui.language`), camera + one coloured status banner + a single Start/Stop button on the left; right side = big detected sign, "Show me: Letters + numbers | Letters | Numbers" (American), "Your text" with word suggestions, Space / Undo / Clear / Make sentence, big **Speak** / Stop, optional "say each sign". Theme in `ui/theme.py`: first dark navy, then (user request) a LIGHT warm theme with no blue: off-white background, white cards, orange gradient buttons, green detected-sign text.
* Removed: sidebar, Dashboard, Learning Center, Analytics, Settings pages (files deleted), FPS/hand pill/confidence bar/threshold slider/history list/save button/model banner/accuracy percentages on candidate buttons. Threshold is now fixed from config with a 0.5 floor.
* Tests rewritten for the single screen (25 in test_app_shell); full suite 156 pass. README rewritten (it still claimed no model was trained). Visual check by rendering the real window headlessly (layout and text confirmed); live look/feel on the user's screen not yet confirmed.

### 18.9 Indian model switched to hands-only (2026-11-01)
* `scripts/tune_user_sessions.py` (hold out one of the user's 3 recording sessions; train on INCLUDE + the others; 3-seed ensembles; pooled over 240 clips): **hands only 49.6 %**, no-absolute-wrist 43.3 %, baseline LSTM64/90 42.9 %, LSTM128 42.9 %, LSTM64/150 42.9 %, LSTM64/50 42.5 %, GRU64 41.7 %, own takes x3 41.7 %, strong augmentation x2 38.3 %, x3 37.1 %. Everything is 37-50 % on an unseen session; differences of a few points are within noise (240 clips); hands-only is ~2 SE better. Results: `reports/dynamic_model/user_session_cv.json`.
* Applied: rebuilt datasets with `--no-pose` (140-D) and retrained the 5-seed LSTM ensemble (hidden 64, 90 epochs; 240 own takes + INCLUDE). The Indian mode no longer needs the pose detector or the shoulders in view (`needs_pose` is False for a 140-D model). Fixed INCLUDE test: 41.2 % (51 clips, was 49.0 % with pose; noisy and a different population - pose helped the INCLUDE signers, hands-only helped the user's own sessions). 156 tests pass.
* Honest expectation: ~50 % on an unseen session of the user for Indian words; more varied recordings across days are the real lever.

### 18.10 Five more signs requested (2026-11-01): Namaste, Hug, Thumbs up, Good luck, Okay
* Added to the **Indian word list** (assumed; user did not say which language). They are not in INCLUDE, so they exist only as the user's own recordings: registry `data/annotations/custom_signs.json` (name, meaning, how to make it), `build_datasets(extra_signs=...)`, `train_models.py` adds them to `vocabulary.json` (type dynamic), the recorder shows the written instruction on screen when no dataset filmstrip exists. Tests: +2 (registry, extra-sign training); unregistered labels are still ignored.
* Pending: record takes (12 each suggested), retrain hands-only, check held-out takes, restart app. **Hug** (arms crossed) may hide the hands so detection can fail; the recorder reports discarded takes.
* 'Okay' (thumb-index circle) added to the registry afterwards; to be recorded in a second run once the first 4-sign session ends.

### 18.11 Recordings and results for the five new signs (2026-11-01)
* Takes: Namaste 12, Thumbs up 10, Okay 13 (7 + 6), Good luck 12 (6 + 6), Hug 5. Hug is detected fine with crossed arms but has the fewest takes.
* Held-out checks (hands-only 140-D, 3-seed LSTM ensembles): last 2 takes of each new sign (10 clips) 70 %; then a **brand-new session (`me5`) kept out of training: Okay 6/6, Good luck 4/6 (read as Hug / Okay) = 83.3 % on 12 clips** (small, rough). Old signs unaffected (INCLUDE test 43.1 % vs 41.2 % before; noisy, 51 clips).
* Final model retrained on everything: 22 signs (17 INCLUDE words + 5 own-recorded), hands-only, 5-seed LSTM ensemble. Not yet confirmed live by the user.

### 18.12 Mode names without countries (2026-11-01)
* Request: do not name countries. The dropdown now says **Alphabet & Numbers** and **Words & Gestures** (internal codes `asl` / `isl`, data and model files unchanged); the "model is missing" messages, README intro and the presentation (slides and notes) use the same names. Dataset citations in the README still name INCLUDE / ASL-HG as the factual sources. Test added that the labels contain no country name.
