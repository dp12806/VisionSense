"""
Repository layer for VisionSense storage.

Implements the Repository pattern over :class:`DatabaseManager`, providing
domain-focused interfaces for recognition history, translation history,
and model metadata.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from visionsense.storage.database import DatabaseManager


class RecognitionHistoryRepository:
    """Repository for gesture recognition history records.

    Wraps :class:`DatabaseManager` CRUD methods with a higher-level,
    domain-oriented API.

    Args:
        db: An existing :class:`DatabaseManager` instance.  If *None*,
            a new default instance is created.
    """

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self._db = db or DatabaseManager()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add(
        self,
        mode: str,
        gesture_name: str,
        confidence: float,
        timestamp: Optional[datetime] = None,
    ) -> int:
        """Record a gesture recognition event.

        Args:
            mode: Recognition mode (``"static"`` / ``"dynamic"``).
            gesture_name: The recognised gesture label.
            confidence: Confidence score in ``[0, 1]``.
            timestamp: Optional explicit timestamp.

        Returns:
            The ID of the newly created record.
        """
        return self._db.add_recognition_record(
            mode=mode,
            gesture_name=gesture_name,
            confidence=confidence,
            timestamp=timestamp,
        )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single recognition record by its primary key.

        Args:
            record_id: The record ID.

        Returns:
            Record dict, or *None* if not found.
        """
        return self._db.get_recognition_record(record_id)

    def get_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent recognition records.

        Args:
            limit: Maximum number of records to return.

        Returns:
            A list of record dicts, newest first.
        """
        return self._db.get_recent_recognition_records(limit)

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate statistics over all recognition records.

        Returns:
            A dict containing ``total_count``, ``average_confidence``,
            ``gesture_counts``, and ``mode_counts``.
        """
        return self._db.get_recognition_stats()

    def get_by_mode(self, mode: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent records filtered by recognition mode.

        Args:
            mode: Recognition mode to filter on.
            limit: Maximum number of records.

        Returns:
            Filtered list of record dicts, newest first.
        """
        all_records = self._db.get_recent_recognition_records(limit * 5)
        return [r for r in all_records if r.get("mode") == mode][:limit]

    def get_by_gesture(self, gesture_name: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent records filtered by gesture name.

        Args:
            gesture_name: Gesture label to filter on.
            limit: Maximum number of records.

        Returns:
            Filtered list of record dicts, newest first.
        """
        all_records = self._db.get_recent_recognition_records(limit * 5)
        return [r for r in all_records if r.get("gesture_name") == gesture_name][:limit]

    # ------------------------------------------------------------------
    # Delete operations
    # ------------------------------------------------------------------

    def delete(self, record_id: int) -> bool:
        """Delete a recognition record.

        Args:
            record_id: Primary key of the record to delete.

        Returns:
            *True* if a record was deleted.
        """
        return self._db.delete_recognition_record(record_id)

    def clear_all(self) -> int:
        """Delete every recognition history record.

        Returns:
            The number of deleted records.
        """
        return self._db.clear_recognition_history()


class TranslationHistoryRepository:
    """Repository for sign-language translation history.

    Args:
        db: An existing :class:`DatabaseManager` instance.  If *None*,
            a new default instance is created.
    """

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self._db = db or DatabaseManager()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add(
        self,
        sentence: str,
        source_signs: Optional[List[str]] = None,
        timestamp: Optional[datetime] = None,
    ) -> int:
        """Record a translated sentence.

        Args:
            sentence: The assembled sentence text.
            source_signs: The sign labels that produced the sentence.
            timestamp: Optional explicit timestamp.

        Returns:
            The ID of the newly created record.
        """
        return self._db.add_translation_record(
            sentence=sentence,
            source_signs=source_signs,
            timestamp=timestamp,
        )

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single translation record by its primary key.

        Args:
            record_id: The record ID.

        Returns:
            Record dict, or *None* if not found.
        """
        return self._db.get_translation_record(record_id)

    def get_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent translation records.

        Args:
            limit: Maximum number of records to return.

        Returns:
            A list of record dicts, newest first.
        """
        return self._db.get_recent_translation_records(limit)

    # ------------------------------------------------------------------
    # Delete operations
    # ------------------------------------------------------------------

    def delete(self, record_id: int) -> bool:
        """Delete a translation record.

        Args:
            record_id: Primary key of the record to delete.

        Returns:
            *True* if a record was deleted.
        """
        return self._db.delete_translation_record(record_id)

    def clear_all(self) -> int:
        """Delete every translation history record.

        Returns:
            The number of deleted records.
        """
        return self._db.clear_translation_history()


class ModelRepository:
    """Repository for trained-model metadata and lifecycle.

    Args:
        db: An existing :class:`DatabaseManager` instance.  If *None*,
            a new default instance is created.
    """

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self._db = db or DatabaseManager()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def add(
        self,
        model_type: str,
        model_name: str,
        file_path: Optional[str] = None,
        accuracy: Optional[float] = None,
        classes: Optional[List[str]] = None,
        is_active: bool = False,
    ) -> int:
        """Register a new model.

        Args:
            model_type: E.g. ``"static"`` or ``"dynamic"``.
            model_name: Human-readable model name.
            file_path: Path to the serialised model file.
            accuracy: Reported accuracy.
            classes: Class labels the model recognises.
            is_active: Whether to immediately make this the active model.

        Returns:
            The ID of the new metadata record.
        """
        model_id = self._db.add_model_metadata(
            model_type=model_type,
            model_name=model_name,
            file_path=file_path,
            accuracy=accuracy,
            classes=classes,
            is_active=is_active,
        )

        # If marked active, deactivate other models of the same type
        if is_active:
            self._db.set_active_model(model_id, model_type)

        return model_id

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_by_id(self, model_id: int) -> Optional[Dict[str, Any]]:
        """Fetch model metadata by primary key.

        Args:
            model_id: The model ID.

        Returns:
            Metadata dict, or *None* if not found.
        """
        return self._db.get_model_metadata(model_id)

    def get_all(self, model_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return all model metadata, optionally filtered by type.

        Args:
            model_type: If given, only models of this type are returned.

        Returns:
            List of metadata dicts, newest first.
        """
        return self._db.get_all_model_metadata(model_type)

    def get_active(self, model_type: str) -> Optional[Dict[str, Any]]:
        """Return the currently active model for a given type.

        Args:
            model_type: Model type (e.g. ``"static"``).

        Returns:
            The active model's metadata dict, or *None*.
        """
        return self._db.get_active_model(model_type)

    # ------------------------------------------------------------------
    # Update operations
    # ------------------------------------------------------------------

    def set_active(self, model_id: int, model_type: str) -> bool:
        """Activate a model, deactivating others of the same type.

        Args:
            model_id: The model to activate.
            model_type: The model type used to scope deactivation.

        Returns:
            *True* if the model was successfully activated.
        """
        return self._db.set_active_model(model_id, model_type)

    # ------------------------------------------------------------------
    # Delete operations
    # ------------------------------------------------------------------

    def delete(self, model_id: int) -> bool:
        """Delete a model metadata record.

        Args:
            model_id: Primary key of the record to delete.

        Returns:
            *True* if a record was deleted.
        """
        return self._db.delete_model_metadata(model_id)
