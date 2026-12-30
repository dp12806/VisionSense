"""Dynamic (sequence) sign classifier: LSTM and GRU in PyTorch.

Input: fixed-length sequences ``(N, L, D)`` produced by
:func:`visionsense.vision.feature_extractor.build_sequence` (``D = 140``).
The sequence length ``L`` is configurable - variable-length clips are
resampled to ``L`` upstream, so the network itself never sees padding.

Training details that matter for a small dataset:

* features are standardised with statistics of the **training** set only
  (stored in the checkpoint and re-applied at inference),
* on-the-fly augmentation: time warping, Gaussian landmark noise, wrist
  position jitter and hand-scale jitter,
* AdamW + weight decay, label smoothing, gradient clipping,
* early stopping on **validation** loss with restoration of the best weights.

Independent of the static classifier.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from visionsense.training.evaluate import compute_metrics

logger = logging.getLogger(__name__)

MODEL_TYPES: Tuple[str, ...] = ("lstm", "gru")

# Indices of channels the augmenter perturbs (see landmark_extractor layout).
_JOINT_SLICES = (slice(0, 63), slice(67, 130))
_WRIST_XY = (slice(63, 65), slice(130, 132))
_SCALE_IDX = (65, 132)
_PRESENT_IDX = (66, 133)


class SequenceNet(nn.Module):
    """Recurrent classifier: RNN -> [last state ‖ mean over time] -> FC."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.3,
        rnn: str = "lstm",
    ) -> None:
        super().__init__()
        if rnn not in MODEL_TYPES:
            raise ValueError(f"rnn must be one of {MODEL_TYPES}")
        cell = nn.LSTM if rnn == "lstm" else nn.GRU
        self.rnn = cell(
            input_size, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, D) -> (B, C)
        out, _ = self.rnn(x)
        pooled = torch.cat([out[:, -1], out.mean(dim=1)], dim=1)
        return self.fc(self.drop(pooled))


def augment_batch(x: torch.Tensor, rng: np.random.Generator, strength: float = 1.0) -> torch.Tensor:
    """Randomly perturb a batch ``(B, L, D)`` of *unstandardised* sequences.

    ``strength`` scales every perturbation (1 = the original recipe): the time-warp window shrinks
    towards 50 %, landmark noise / wrist jitter / hand-scale jitter grow proportionally.
    """
    B, L, D = x.shape
    x = x.clone()
    if D < 134:  # feature layout not recognised: only add light noise
        return x + 0.01 * torch.randn_like(x)
    for b in range(B):
        # Time warp: resample a random 75-100 % window back to L frames.
        frac = rng.uniform(max(1.0 - 0.25 * strength, 0.4), 1.0)
        win = max(int(L * frac), 2)
        start = rng.integers(0, L - win + 1)
        src = torch.linspace(start, start + win - 1, L)
        lo = src.floor().long().clamp(0, L - 1)
        hi = (lo + 1).clamp(max=L - 1)
        w = (src - lo.float()).unsqueeze(1)
        x[b] = (1 - w) * x[b, lo] + w * x[b, hi]
    present = torch.stack([x[:, :, i] for i in _PRESENT_IDX], dim=-1) > 0.5   # (B, L, 2)
    for slot in range(2):
        mask = present[:, :, slot].unsqueeze(-1).float()
        joints = _JOINT_SLICES[slot]
        x[:, :, joints] += 0.015 * strength * torch.randn_like(x[:, :, joints]) * mask
        shift = torch.from_numpy(rng.normal(0, 0.03 * strength, size=(B, 1, 2)).astype(np.float32))
        x[:, :, _WRIST_XY[slot]] += shift * mask
        scale = torch.from_numpy(rng.uniform(1.0 - 0.1 * strength, 1.0 + 0.1 * strength, size=(B, 1)).astype(np.float32))
        x[:, :, _SCALE_IDX[slot]] *= scale
    return x


class DynamicGestureClassifier:
    """Train / use an LSTM or GRU for isolated dynamic signs."""

    def __init__(self) -> None:
        self._model: Optional[SequenceNet] = None
        self._classes: List[str] = []
        self._model_type: Optional[str] = None
        self._cfg: Dict[str, Any] = {}
        self._mean: Optional[torch.Tensor] = None
        self._std: Optional[torch.Tensor] = None
        self.history: Dict[str, List[float]] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_type(self) -> Optional[str]:
        return self._model_type

    @property
    def seq_len(self) -> Optional[int]:
        return self._cfg.get("seq_len")

    @property
    def input_dim(self) -> Optional[int]:
        return self._cfg.get("input_size")

    def get_classes(self) -> List[str]:
        return list(self._classes)

    # ------------------------------------------------------------------
    def _standardise(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / self._std

    def train(
        self,
        train_X: NDArray[np.floating],
        train_y: Sequence[str],
        val_X: NDArray[np.floating],
        val_y: Sequence[str],
        model_type: str = "lstm",
        epochs: int = 150,
        lr: float = 2e-3,
        batch_size: int = 16,
        hidden_size: int = 96,
        num_layers: int = 2,
        dropout: float = 0.35,
        weight_decay: float = 1e-2,
        patience: int = 25,
        augment: bool = True,
        seed: int = 42,
        fixed_epochs: bool = False,
        aug_strength: float = 1.0,
    ) -> Dict[str, List[float]]:
        """Fit the network and return the per-epoch training history.

        The best epoch by validation loss is restored before returning.  With
        ``fixed_epochs=True`` the validation set is only monitored (it may be a
        subset of the training data): no early stopping, no best-epoch restore -
        used for the final refit once the epoch count was chosen on a clean
        validation split.
        """
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        train_X = np.asarray(train_X, dtype=np.float32)
        val_X = np.asarray(val_X, dtype=np.float32)
        if train_X.ndim != 3 or len(train_X) == 0 or len(val_X) == 0:
            raise ValueError("train_X must be (N, L, D); val set must be non-empty")

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self._classes = sorted(set(train_y) | set(val_y))
        idx = {c: i for i, c in enumerate(self._classes)}
        N, L, D = train_X.shape

        xt = torch.from_numpy(train_X)
        flat = xt.reshape(-1, D)
        self._mean = flat.mean(0)
        self._std = flat.std(0).clamp_min(1e-3)
        yt = torch.tensor([idx[c] for c in train_y])
        xv = torch.from_numpy(val_X)
        yv = torch.tensor([idx[c] for c in val_y])

        self._cfg = dict(
            input_size=D, hidden_size=hidden_size, num_layers=num_layers,
            dropout=dropout, seq_len=L, num_classes=len(self._classes),
        )
        self._model_type = model_type
        model = SequenceNet(D, hidden_size, num_layers, len(self._classes), dropout, model_type).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)

        hist: Dict[str, List[float]] = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
        best_state, best_val, bad = None, float("inf"), 0
        best_epoch = 0

        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(N)
            tot_loss = tot_ok = 0.0
            for i in range(0, N, batch_size):
                bi = order[i:i + batch_size]
                xb = augment_batch(xt[bi], rng, aug_strength) if augment else xt[bi]
                xb = self._standardise(xb).to(self.device)
                yb = yt[bi].to(self.device)
                opt.zero_grad()
                logits = model(xb)
                loss = crit(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_loss += loss.item() * len(bi)
                tot_ok += (logits.argmax(1) == yb).sum().item()
            model.eval()
            with torch.no_grad():
                vl = model(self._standardise(xv).to(self.device))
                v_loss = nn.functional.cross_entropy(vl, yv.to(self.device)).item()
                v_acc = (vl.argmax(1).cpu() == yv).float().mean().item()
            hist["train_loss"].append(tot_loss / N)
            hist["train_acc"].append(tot_ok / N)
            hist["val_loss"].append(v_loss)
            hist["val_acc"].append(v_acc)
            sched.step(v_loss)
            if fixed_epochs:
                best_epoch = epoch
            elif v_loss < best_val - 1e-4:
                best_val, bad, best_epoch = v_loss, 0, epoch
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    logger.info("Early stopping at epoch %d (best %d)", epoch, best_epoch)
                    break
            if epoch % 10 == 0 or epoch == 1:
                logger.info("%s epoch %d  loss %.3f/%.3f  acc %.3f/%.3f", model_type, epoch,
                            hist["train_loss"][-1], v_loss, hist["train_acc"][-1], v_acc)

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self._model = model
        self.history = {**hist, "best_epoch": [float(best_epoch)]}
        return self.history

    # ------------------------------------------------------------------
    def predict_proba_batch(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        """Class probabilities ``(n, n_classes)`` in ``get_classes()`` order."""
        if not self.is_loaded:
            raise RuntimeError("No dynamic model is loaded.")
        x = torch.from_numpy(np.asarray(X, dtype=np.float32))
        if x.ndim != 3 or x.shape[2] != self.input_dim:
            raise ValueError(f"Expected (N, L, {self.input_dim}) sequences, got {tuple(x.shape)}")
        with torch.no_grad():
            logits = self._model(self._standardise(x).to(self.device))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict(self, sequence: NDArray[np.floating]) -> Tuple[str, float]:
        """Return ``(label, probability)`` for one ``(L, D)`` sequence."""
        if not self.is_loaded:
            return ("Unknown", 0.0)
        try:
            probs = self.predict_proba_batch(np.asarray(sequence)[None])[0]
        except (ValueError, RuntimeError) as exc:
            logger.error("Dynamic prediction failed: %s", exc)
            return ("Unknown", 0.0)
        i = int(np.argmax(probs))
        return self._classes[i], float(probs[i])

    def evaluate(self, X: NDArray[np.floating], y: Sequence[str]) -> Dict[str, Any]:
        """Evaluate on held-out sequences using macro-averaged metrics."""
        if not self.is_loaded:
            raise RuntimeError("Cannot evaluate: no model is loaded.")
        probs = self.predict_proba_batch(X)
        pred = [self._classes[i] for i in probs.argmax(axis=1)]
        return compute_metrics(list(y), pred, self._classes)

    # ------------------------------------------------------------------
    def _checkpoint(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Cannot save: no model is loaded.")
        return {
            "state_dict": self._model.state_dict(),
            "classes": self._classes,
            "model_type": self._model_type,
            "cfg": self._cfg,
            "mean": self._mean,
            "std": self._std,
            "history": self.history,
            "extra": extra or {},
        }

    def save_model(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        """Save weights, config, normalisation statistics and history."""
        ck = self._checkpoint(extra)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ck, path)
        logger.info("Dynamic model saved to %s", path)

    def load_model(self, path: str | Path) -> None:
        """Load a checkpoint written by :meth:`save_model`."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self._load_checkpoint(ck)
        logger.info("Dynamic model loaded from %s (%d classes)", path, len(self._classes))

    def _load_checkpoint(self, ck: Dict[str, Any]) -> None:
        cfg = ck["cfg"]
        self._classes = list(ck["classes"])
        self._model_type = ck["model_type"]
        self._cfg = cfg
        self._mean, self._std = ck["mean"].cpu(), ck["std"].cpu()
        self.history = ck.get("history", {})
        model = SequenceNet(
            cfg["input_size"], cfg["hidden_size"], cfg["num_layers"], cfg["num_classes"],
            cfg["dropout"], self._model_type,
        ).to(self.device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        self._model = model


class DynamicEnsemble:
    """Seed ensemble of :class:`DynamicGestureClassifier` members (probabilities averaged).

    Same public interface as a single classifier, so the engine, model manager and
    analytics use it unchanged.  With ~13 training clips per sign a single network's
    accuracy varies by more than 10 points from seed to seed; averaging members
    removes most of that variance.  A checkpoint written by a single classifier loads
    as an ensemble of one.
    """

    def __init__(self, members: Optional[List[DynamicGestureClassifier]] = None) -> None:
        self.members: List[DynamicGestureClassifier] = list(members or [])

    @classmethod
    def fit(cls, train_X, train_y, val_X, val_y, n_members: int = 5, seed: int = 42,
            **train_kwargs) -> "DynamicEnsemble":
        """Train ``n_members`` classifiers that differ only in their random seed."""
        members = []
        for i in range(n_members):
            m = DynamicGestureClassifier()
            m.train(train_X, train_y, val_X, val_y, seed=seed + i, **train_kwargs)
            members.append(m)
        return cls(members)

    # -- same surface as DynamicGestureClassifier -------------------------
    @property
    def is_loaded(self) -> bool:
        return bool(self.members) and all(m.is_loaded for m in self.members)

    @property
    def model_type(self) -> Optional[str]:
        return self.members[0].model_type if self.members else None

    @property
    def seq_len(self) -> Optional[int]:
        return self.members[0].seq_len if self.members else None

    @property
    def input_dim(self) -> Optional[int]:
        return self.members[0].input_dim if self.members else None

    @property
    def history(self) -> Dict[str, List[float]]:
        return self.members[0].history if self.members else {}

    def get_classes(self) -> List[str]:
        return self.members[0].get_classes() if self.members else []

    def predict_proba_batch(self, X: NDArray[np.floating]) -> NDArray[np.float64]:
        if not self.is_loaded:
            raise RuntimeError("No dynamic model is loaded.")
        return np.mean([m.predict_proba_batch(X) for m in self.members], axis=0)

    def predict(self, sequence: NDArray[np.floating]) -> Tuple[str, float]:
        if not self.is_loaded:
            return ("Unknown", 0.0)
        try:
            probs = self.predict_proba_batch(np.asarray(sequence)[None])[0]
        except (ValueError, RuntimeError) as exc:
            logger.error("Dynamic prediction failed: %s", exc)
            return ("Unknown", 0.0)
        i = int(np.argmax(probs))
        return self.get_classes()[i], float(probs[i])

    def evaluate(self, X: NDArray[np.floating], y: Sequence[str]) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Cannot evaluate: no model is loaded.")
        classes = self.get_classes()
        pred = [classes[i] for i in self.predict_proba_batch(X).argmax(axis=1)]
        return compute_metrics(list(y), pred, classes)

    def save_model(self, path: str | Path, extra: Optional[Dict[str, Any]] = None) -> None:
        if not self.is_loaded:
            raise RuntimeError("Cannot save: no model is loaded.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ensemble": [m._checkpoint() for m in self.members], "extra": extra or {}}, path)
        logger.info("Dynamic ensemble (%d members) saved to %s", len(self.members), path)

    def load_model(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cks = ck["ensemble"] if "ensemble" in ck else [ck]
        members = []
        for c in cks:
            m = DynamicGestureClassifier()
            m._load_checkpoint(c)
            members.append(m)
        classes = {tuple(m.get_classes()) for m in members}
        if len(classes) != 1:
            raise ValueError("Ensemble members disagree on the class list.")
        self.members = members
        logger.info("Dynamic model loaded from %s (%d member(s), %d classes)",
                    path, len(members), len(self.get_classes()))
