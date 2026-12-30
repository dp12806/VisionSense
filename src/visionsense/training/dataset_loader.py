"""
VisionSense Training Pipeline - Dataset Loader

Handles loading and preprocessing of ISL gesture datasets.
Supports custom data collection and landmark extraction from videos.
"""
import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from visionsense.utils.logger import get_logger

logger = get_logger(__name__)


class DatasetLoader:
    """Loads and manages gesture recognition datasets."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.annotations_dir = self.data_dir / "annotations"
        self.train_dir = self.data_dir / "train"
        self.val_dir = self.data_dir / "validation"
        self.test_dir = self.data_dir / "test"

        # Ensure directories exist
        for d in [self.raw_dir, self.processed_dir, self.annotations_dir,
                  self.train_dir, self.val_dir, self.test_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def load_landmark_dataset(
        self, split: str = "train"
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Load a preprocessed landmark feature dataset.
        
        Args:
            split: Dataset split ('train', 'validation', or 'test').
            
        Returns:
            Tuple of (features_array, labels_array, class_names).
        """
        split_dir = self.data_dir / split
        features_path = split_dir / "features.npy"
        labels_path = split_dir / "labels.npy"
        classes_path = split_dir / "classes.json"

        if not features_path.exists() or not labels_path.exists():
            logger.warning(f"No preprocessed data found in {split_dir}")
            return np.array([]), np.array([]), []

        features = np.load(features_path)
        labels = np.load(labels_path)

        class_names = []
        if classes_path.exists():
            with open(classes_path) as f:
                class_names = json.load(f)

        logger.info(
            f"Loaded {split} dataset: {features.shape[0]} samples, "
            f"{len(class_names)} classes"
        )
        return features, labels, class_names

    def save_landmark_dataset(
        self, features: np.ndarray, labels: np.ndarray,
        class_names: List[str], split: str = "train"
    ) -> None:
        """Save a preprocessed landmark feature dataset.
        
        Args:
            features: Feature array (n_samples, n_features).
            labels: Label array (n_samples,).
            class_names: List of class names.
            split: Dataset split name.
        """
        split_dir = self.data_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        np.save(split_dir / "features.npy", features)
        np.save(split_dir / "labels.npy", labels)

        with open(split_dir / "classes.json", "w") as f:
            json.dump(class_names, f, indent=2)

        logger.info(
            f"Saved {split} dataset: {features.shape[0]} samples, "
            f"{len(class_names)} classes"
        )

    def load_sequence_dataset(
        self, split: str = "train"
    ) -> Tuple[List[np.ndarray], np.ndarray, List[str]]:
        """Load a sequence dataset for dynamic gesture recognition.
        
        Args:
            split: Dataset split.
            
        Returns:
            Tuple of (sequences_list, labels_array, class_names).
        """
        split_dir = self.data_dir / split
        sequences_path = split_dir / "sequences.npz"
        labels_path = split_dir / "seq_labels.npy"
        classes_path = split_dir / "seq_classes.json"

        if not sequences_path.exists() or not labels_path.exists():
            logger.warning(f"No sequence data found in {split_dir}")
            return [], np.array([]), []

        data = np.load(sequences_path, allow_pickle=True)
        sequences = [data[f"seq_{i}"] for i in range(len(data.files))]
        labels = np.load(labels_path)

        class_names = []
        if classes_path.exists():
            with open(classes_path) as f:
                class_names = json.load(f)

        return sequences, labels, class_names

    def get_vocabulary(self) -> List[Dict]:
        """Get the configured sign vocabulary.
        
        Returns:
            List of sign metadata dictionaries.
        """
        vocab_path = self.annotations_dir / "vocabulary.json"
        if vocab_path.exists():
            with open(vocab_path) as f:
                return json.load(f)
        return self._get_default_vocabulary()

    def save_vocabulary(self, vocabulary: List[Dict]) -> None:
        """Save the sign vocabulary."""
        vocab_path = self.annotations_dir / "vocabulary.json"
        with open(vocab_path, "w") as f:
            json.dump(vocabulary, f, indent=2)

    def _get_default_vocabulary(self) -> List[Dict]:
        """Get the default ISL sign vocabulary."""
        return [
            {"id": 0, "name": "Hello", "english": "Hello/Hi", "category": "Greeting",
             "type": "static", "description": "Open palm facing forward"},
            {"id": 1, "name": "Thank You", "english": "Thank you", "category": "Courtesy",
             "type": "dynamic", "description": "Fingertips from chin forward"},
            {"id": 2, "name": "Yes", "english": "Yes", "category": "Response",
             "type": "dynamic", "description": "Fist nodding motion"},
            {"id": 3, "name": "No", "english": "No", "category": "Response",
             "type": "dynamic", "description": "Two fingers side to side"},
            {"id": 4, "name": "Please", "english": "Please", "category": "Courtesy",
             "type": "dynamic", "description": "Flat hand on chest, circular"},
            {"id": 5, "name": "Good", "english": "Good", "category": "Adjective",
             "type": "static", "description": "Thumbs up"},
            {"id": 6, "name": "Bad", "english": "Bad", "category": "Adjective",
             "type": "static", "description": "Thumbs down"},
            {"id": 7, "name": "Stop", "english": "Stop", "category": "Command",
             "type": "static", "description": "Open palm forward, fingers together"},
            {"id": 8, "name": "Help", "english": "Help", "category": "Request",
             "type": "dynamic", "description": "Fist on open palm, lift up"},
            {"id": 9, "name": "Water", "english": "Water", "category": "Noun",
             "type": "static", "description": "W-shape at chin"},
            {"id": 10, "name": "Food", "english": "Food/Eat", "category": "Noun",
             "type": "dynamic", "description": "Fingertips to lips"},
            {"id": 11, "name": "I/Me", "english": "I/Me", "category": "Pronoun",
             "type": "static", "description": "Point to chest"},
            {"id": 12, "name": "You", "english": "You", "category": "Pronoun",
             "type": "static", "description": "Point forward"},
            {"id": 13, "name": "Love", "english": "Love", "category": "Emotion",
             "type": "static", "description": "Cross arms over chest"},
            {"id": 14, "name": "Sorry", "english": "Sorry", "category": "Courtesy",
             "type": "dynamic", "description": "Fist circular on chest"},
            {"id": 15, "name": "Home", "english": "Home", "category": "Noun",
             "type": "dynamic", "description": "Fingertips chin to cheek"},
            {"id": 16, "name": "Learn", "english": "Learn", "category": "Verb",
             "type": "dynamic", "description": "Open hand from forehead"},
            {"id": 17, "name": "Name", "english": "Name", "category": "Noun",
             "type": "dynamic", "description": "H-fingers tap"},
            {"id": 18, "name": "Come", "english": "Come", "category": "Command",
             "type": "dynamic", "description": "Palm up, fingers curl in"},
            {"id": 19, "name": "Go", "english": "Go", "category": "Command",
             "type": "dynamic", "description": "Index pointing forward, push"},
        ]

