"""
SQLite database manager for VisionSense application.

Provides thread-safe database access with connection-per-thread semantics,
automatic schema creation, and CRUD helpers for every application table.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple


def _adapt_datetime(value: datetime) -> str:
    """Store datetimes as ISO-8601 text (space separator, as before)."""
    return value.isoformat(" ")


def _convert_timestamp(raw: bytes) -> datetime:
    """Parse ISO-8601 text (also legacy/CURRENT_TIMESTAMP formats)."""
    return datetime.fromisoformat(raw.decode())


# Explicit adapters/converters replace the deprecated sqlite3 defaults.
sqlite3.register_adapter(datetime, _adapt_datetime)
sqlite3.register_converter("TIMESTAMP", _convert_timestamp)


class DatabaseManager:
    """Thread-safe SQLite database manager.

    Each thread obtains its own :class:`sqlite3.Connection` via a
    :class:`threading.local` store.  The manager creates all required tables
    on first run and exposes CRUD methods for each table.

    Usage::

        db = DatabaseManager("data/visionsense.db")
        with db:
            db.add_recognition_record("static", "thumbs_up", 0.95)
            records = db.get_recent_recognition_records(10)
        db.close()

    Or as a context manager on its own::

        with DatabaseManager("data/visionsense.db") as db:
            ...
    """

    # ------------------------------------------------------------------
    # Schema DDL
    # ------------------------------------------------------------------

    _SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS app_settings (
        key         TEXT PRIMARY KEY,
        value       TEXT,
        updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS recognition_history (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        mode         TEXT NOT NULL,
        gesture_name TEXT NOT NULL,
        confidence   REAL NOT NULL,
        timestamp    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS translation_history (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        sentence     TEXT NOT NULL,
        source_signs TEXT,
        timestamp    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS training_history (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        model_type     TEXT NOT NULL,
        model_name     TEXT NOT NULL,
        accuracy       REAL,
        f1_score       REAL,
        training_time  REAL,
        trained_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        config         TEXT
    );

    CREATE TABLE IF NOT EXISTS model_metadata (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        model_type  TEXT NOT NULL,
        model_name  TEXT NOT NULL,
        file_path   TEXT,
        accuracy    REAL,
        classes     TEXT,
        created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        is_active   INTEGER DEFAULT 0
    );
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        """Initialise the database manager.

        Args:
            db_path: Path to the SQLite database file.  If *None*, the path
                is read from :class:`~visionsense.utils.config_loader.ConfigManager`.
        """
        if db_path is None:
            from visionsense.utils.config_loader import ConfigManager
            config = ConfigManager()
            self._db_path: Path = config.database_path
        else:
            self._db_path = Path(db_path)

        # Ensure parent directory exists
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        # Thread-local storage for connections
        self._local = threading.local()
        self._lock = threading.RLock()

        # Create schema
        self._create_tables()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _get_connection(self) -> sqlite3.Connection:
        """Return a per-thread SQLite connection.

        Returns:
            A :class:`sqlite3.Connection` bound to the current thread.
        """
        conn: Optional[sqlite3.Connection] = getattr(self._local, "connection", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self._db_path),
                check_same_thread=False,
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.connection = conn
        return conn

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager for an atomic transaction on the current thread.

        Yields:
            The thread-local connection.

        On success the transaction is committed; on exception it is rolled back.
        """
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def close(self) -> None:
        """Close the current thread's database connection (if open)."""
        conn: Optional[sqlite3.Connection] = getattr(self._local, "connection", None)
        if conn is not None:
            conn.close()
            self._local.connection = None

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "DatabaseManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema creation
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        """Execute the schema DDL to ensure all tables exist."""
        conn = self._get_connection()
        conn.executescript(self._SCHEMA_SQL)
        conn.commit()

    # ==================================================================
    # app_settings CRUD
    # ==================================================================

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieve a setting value by key.

        Args:
            key: The setting key.
            default: Value returned if the key does not exist.

        Returns:
            The setting value, or *default*.
        """
        conn = self._get_connection()
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Insert or update a setting.

        Args:
            key: The setting key.
            value: The value to store.
        """
        with self._transaction() as conn:
            conn.execute(
                "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, value, datetime.now()),
            )

    def delete_setting(self, key: str) -> bool:
        """Delete a setting.

        Args:
            key: The setting key.

        Returns:
            *True* if a row was deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM app_settings WHERE key = ?", (key,))
            return cursor.rowcount > 0

    def get_all_settings(self) -> Dict[str, str]:
        """Return all settings as a ``{key: value}`` dictionary."""
        conn = self._get_connection()
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ==================================================================
    # recognition_history CRUD
    # ==================================================================

    def add_recognition_record(
        self,
        mode: str,
        gesture_name: str,
        confidence: float,
        timestamp: Optional[datetime] = None,
    ) -> int:
        """Insert a gesture recognition record.

        Args:
            mode: Recognition mode (e.g. ``"static"`` or ``"dynamic"``).
            gesture_name: Name of the recognised gesture.
            confidence: Confidence score in ``[0, 1]``.
            timestamp: Explicit timestamp; defaults to *now*.

        Returns:
            The ``id`` of the new row.
        """
        ts = timestamp or datetime.now()
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO recognition_history (mode, gesture_name, confidence, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (mode, gesture_name, confidence, ts),
            )
            return cursor.lastrowid  # type: ignore[return-value]

    def get_recognition_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single recognition record by ID.

        Args:
            record_id: Primary key.

        Returns:
            The record as a dict, or *None*.
        """
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM recognition_history WHERE id = ?", (record_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_recent_recognition_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent recognition records.

        Args:
            limit: Maximum number of records to return.

        Returns:
            A list of record dicts, newest first.
        """
        conn = self._get_connection()
        rows = conn.execute(
            "SELECT * FROM recognition_history ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_recognition_stats(self) -> Dict[str, Any]:
        """Return aggregate statistics for recognition history.

        Returns:
            A dict with ``total_count``, ``average_confidence``,
            ``gesture_counts``, and ``mode_counts``.
        """
        conn = self._get_connection()
        total_row = conn.execute(
            "SELECT COUNT(*) as cnt, AVG(confidence) as avg_conf "
            "FROM recognition_history"
        ).fetchone()

        gesture_rows = conn.execute(
            "SELECT gesture_name, COUNT(*) as cnt "
            "FROM recognition_history GROUP BY gesture_name ORDER BY cnt DESC"
        ).fetchall()

        mode_rows = conn.execute(
            "SELECT mode, COUNT(*) as cnt "
            "FROM recognition_history GROUP BY mode ORDER BY cnt DESC"
        ).fetchall()

        return {
            "total_count": total_row["cnt"] if total_row else 0,
            "average_confidence": round(total_row["avg_conf"], 4) if total_row and total_row["avg_conf"] else 0.0,
            "gesture_counts": {r["gesture_name"]: r["cnt"] for r in gesture_rows},
            "mode_counts": {r["mode"]: r["cnt"] for r in mode_rows},
        }

    def delete_recognition_record(self, record_id: int) -> bool:
        """Delete a recognition record.

        Args:
            record_id: Primary key.

        Returns:
            *True* if a row was deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM recognition_history WHERE id = ?", (record_id,)
            )
            return cursor.rowcount > 0

    def clear_recognition_history(self) -> int:
        """Delete all recognition history records.

        Returns:
            Number of rows deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM recognition_history")
            return cursor.rowcount

    # ==================================================================
    # translation_history CRUD
    # ==================================================================

    def add_translation_record(
        self,
        sentence: str,
        source_signs: Optional[List[str]] = None,
        timestamp: Optional[datetime] = None,
    ) -> int:
        """Insert a translation record.

        Args:
            sentence: The translated sentence.
            source_signs: List of sign labels that formed the sentence.
            timestamp: Explicit timestamp; defaults to *now*.

        Returns:
            The ``id`` of the new row.
        """
        ts = timestamp or datetime.now()
        signs_json = json.dumps(source_signs) if source_signs else None
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO translation_history (sentence, source_signs, timestamp) "
                "VALUES (?, ?, ?)",
                (sentence, signs_json, ts),
            )
            return cursor.lastrowid  # type: ignore[return-value]

    def get_translation_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single translation record.

        Args:
            record_id: Primary key.

        Returns:
            The record as a dict (with ``source_signs`` parsed from JSON), or *None*.
        """
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM translation_history WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        if record.get("source_signs"):
            try:
                record["source_signs"] = json.loads(record["source_signs"])
            except (json.JSONDecodeError, TypeError):
                pass
        return record

    def get_recent_translation_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent translation records.

        Args:
            limit: Maximum number of records.

        Returns:
            A list of record dicts, newest first.
        """
        conn = self._get_connection()
        rows = conn.execute(
            "SELECT * FROM translation_history ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            record = dict(r)
            if record.get("source_signs"):
                try:
                    record["source_signs"] = json.loads(record["source_signs"])
                except (json.JSONDecodeError, TypeError):
                    pass
            results.append(record)
        return results

    def delete_translation_record(self, record_id: int) -> bool:
        """Delete a translation record.

        Args:
            record_id: Primary key.

        Returns:
            *True* if a row was deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM translation_history WHERE id = ?", (record_id,)
            )
            return cursor.rowcount > 0

    def clear_translation_history(self) -> int:
        """Delete all translation history records.

        Returns:
            Number of rows deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM translation_history")
            return cursor.rowcount

    # ==================================================================
    # training_history CRUD
    # ==================================================================

    def add_training_record(
        self,
        model_type: str,
        model_name: str,
        accuracy: Optional[float] = None,
        f1_score: Optional[float] = None,
        training_time: Optional[float] = None,
        config: Optional[Dict[str, Any]] = None,
        trained_at: Optional[datetime] = None,
    ) -> int:
        """Insert a training history record.

        Args:
            model_type: E.g. ``"static"`` or ``"dynamic"``.
            model_name: Human-readable model name.
            accuracy: Test-set accuracy.
            f1_score: Weighted F1 score.
            training_time: Training duration in seconds.
            config: Hyperparameter configuration dict (stored as JSON).
            trained_at: Explicit timestamp; defaults to *now*.

        Returns:
            The ``id`` of the new row.
        """
        ts = trained_at or datetime.now()
        config_json = json.dumps(config) if config else None
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO training_history "
                "(model_type, model_name, accuracy, f1_score, training_time, trained_at, config) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (model_type, model_name, accuracy, f1_score, training_time, ts, config_json),
            )
            return cursor.lastrowid  # type: ignore[return-value]

    def get_training_record(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a training record by ID.

        Args:
            record_id: Primary key.

        Returns:
            The record dict (with ``config`` parsed from JSON), or *None*.
        """
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM training_history WHERE id = ?", (record_id,)
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        if record.get("config"):
            try:
                record["config"] = json.loads(record["config"])
            except (json.JSONDecodeError, TypeError):
                pass
        return record

    def get_all_training_records(self, model_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return training records, optionally filtered by model type.

        Args:
            model_type: If given, only records of this type are returned.

        Returns:
            List of record dicts, newest first.
        """
        conn = self._get_connection()
        if model_type:
            rows = conn.execute(
                "SELECT * FROM training_history WHERE model_type = ? ORDER BY trained_at DESC",
                (model_type,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM training_history ORDER BY trained_at DESC"
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            record = dict(r)
            if record.get("config"):
                try:
                    record["config"] = json.loads(record["config"])
                except (json.JSONDecodeError, TypeError):
                    pass
            results.append(record)
        return results

    def delete_training_record(self, record_id: int) -> bool:
        """Delete a training record.

        Args:
            record_id: Primary key.

        Returns:
            *True* if a row was deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM training_history WHERE id = ?", (record_id,)
            )
            return cursor.rowcount > 0

    # ==================================================================
    # model_metadata CRUD
    # ==================================================================

    def add_model_metadata(
        self,
        model_type: str,
        model_name: str,
        file_path: Optional[str] = None,
        accuracy: Optional[float] = None,
        classes: Optional[List[str]] = None,
        is_active: bool = False,
    ) -> int:
        """Insert a model metadata record.

        Args:
            model_type: E.g. ``"static"`` or ``"dynamic"``.
            model_name: Descriptive model name.
            file_path: Path to the serialised model file.
            accuracy: Reported accuracy.
            classes: List of class labels the model was trained on.
            is_active: Whether this model is the currently active one.

        Returns:
            The ``id`` of the new row.
        """
        classes_json = json.dumps(classes) if classes else None
        with self._transaction() as conn:
            cursor = conn.execute(
                "INSERT INTO model_metadata "
                "(model_type, model_name, file_path, accuracy, classes, created_at, is_active) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (model_type, model_name, file_path, accuracy, classes_json, datetime.now(), int(is_active)),
            )
            return cursor.lastrowid  # type: ignore[return-value]

    def get_model_metadata(self, model_id: int) -> Optional[Dict[str, Any]]:
        """Fetch model metadata by ID.

        Args:
            model_id: Primary key.

        Returns:
            The metadata dict (with ``classes`` parsed from JSON), or *None*.
        """
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM model_metadata WHERE id = ?", (model_id,)
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        if record.get("classes"):
            try:
                record["classes"] = json.loads(record["classes"])
            except (json.JSONDecodeError, TypeError):
                pass
        return record

    def get_all_model_metadata(self, model_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return model metadata records, optionally filtered.

        Args:
            model_type: If given, only records of this type are returned.

        Returns:
            List of metadata dicts, newest first.
        """
        conn = self._get_connection()
        if model_type:
            rows = conn.execute(
                "SELECT * FROM model_metadata WHERE model_type = ? ORDER BY created_at DESC",
                (model_type,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM model_metadata ORDER BY created_at DESC"
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            record = dict(r)
            if record.get("classes"):
                try:
                    record["classes"] = json.loads(record["classes"])
                except (json.JSONDecodeError, TypeError):
                    pass
            results.append(record)
        return results

    def get_active_model(self, model_type: str) -> Optional[Dict[str, Any]]:
        """Return the currently active model for a given type.

        Args:
            model_type: Model type (e.g. ``"static"``).

        Returns:
            The active model's metadata dict, or *None*.
        """
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM model_metadata WHERE model_type = ? AND is_active = 1 "
            "ORDER BY created_at DESC LIMIT 1",
            (model_type,),
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        if record.get("classes"):
            try:
                record["classes"] = json.loads(record["classes"])
            except (json.JSONDecodeError, TypeError):
                pass
        return record

    def set_active_model(self, model_id: int, model_type: str) -> bool:
        """Mark a model as active, deactivating others of the same type.

        Args:
            model_id: The model to activate.
            model_type: The model type used to scope deactivation.

        Returns:
            *True* if the model was successfully activated.
        """
        with self._transaction() as conn:
            # Deactivate all of this type
            conn.execute(
                "UPDATE model_metadata SET is_active = 0 WHERE model_type = ?",
                (model_type,),
            )
            # Activate the target
            cursor = conn.execute(
                "UPDATE model_metadata SET is_active = 1 WHERE id = ?",
                (model_id,),
            )
            return cursor.rowcount > 0

    def delete_model_metadata(self, model_id: int) -> bool:
        """Delete a model metadata record.

        Args:
            model_id: Primary key.

        Returns:
            *True* if a row was deleted.
        """
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM model_metadata WHERE id = ?", (model_id,)
            )
            return cursor.rowcount > 0
