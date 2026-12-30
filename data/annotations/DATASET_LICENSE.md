# INCLUDE dataset - licence and attribution

* Source: https://zenodo.org/records/4010759
* Licence: **Creative Commons Attribution 4.0 International (CC-BY-4.0)**
  (stated in the Zenodo record metadata).  The Hugging Face mirror
  `manojkumarcs/INCLUDE_Dataset` states no licence of its own.
* Citation: Sridhar, A., Ganesan, R. G., Kumar, P., Khapra, M. (2020). INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. Proc. 28th ACM International Conference on Multimedia. doi:10.1145/3394171.3413528
* The raw videos are NOT redistributed with this project; `data/raw/` is
  git-ignored.  Only derived landmark arrays are used for training.
* The official train/test CSV is linked from Zenodo via a Google-Drive URL that
  returns HTTP 404, so a burst-grouped, time-held-out split is generated instead
  (`scripts/extract_landmarks.py`, `data/annotations/splits.csv`).
