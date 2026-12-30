"""SQLite storage: required tables, CRUD, persistence across reopen."""

import sqlite3

from visionsense.storage.database import DatabaseManager


def test_tables_exist(tmp_path):
    p = tmp_path / "v.db"
    DatabaseManager(str(p)).close()
    con = sqlite3.connect(p)
    names = {r[0] for r in con.execute("select name from sqlite_master where type = 'table'")}
    con.close()
    assert {"app_settings", "recognition_history", "translation_history",
            "training_history", "model_metadata"} <= names


def test_settings_roundtrip_and_persistence(tmp_path):
    p = str(tmp_path / "v.db")
    db = DatabaseManager(p)
    db.set_setting("theme", "light")
    db.set_setting("theme", "dark")
    assert db.get_setting("theme") == "dark" and db.get_setting("nope", "d") == "d"
    db.close()
    db2 = DatabaseManager(p)
    assert db2.get_setting("theme") == "dark"
    assert db2.delete_setting("theme") and db2.get_setting("theme") is None
    db2.close()


def test_recognition_history_and_stats(tmp_path):
    db = DatabaseManager(str(tmp_path / "v.db"))
    db.add_recognition_record("dynamic", "Hello", 0.9)
    db.add_recognition_record("static", "I", 0.7)
    db.add_recognition_record("dynamic", "Hello", 0.8)
    assert len(db.get_recent_recognition_records(10)) == 3
    st = db.get_recognition_stats()
    assert st["total_count"] == 3 and st["gesture_counts"]["Hello"] == 2
    assert db.clear_recognition_history() == 3
    db.close()


def test_training_and_model_records(tmp_path):
    db = DatabaseManager(str(tmp_path / "v.db"))
    db.add_training_record("static", "svm", accuracy=0.8, f1_score=0.79, config={"C": 10})
    assert db.get_all_training_records("static")[0]["config"] == {"C": 10}
    a = db.add_model_metadata("static", "svm", "m.joblib", 0.8, ["a", "b"])
    b = db.add_model_metadata("static", "rf", "n.joblib", 0.7, ["a", "b"])
    db.set_active_model(a, "static")
    db.set_active_model(b, "static")
    assert db.get_active_model("static")["model_name"] == "rf"
    db.close()


def test_old_database_with_legacy_table_still_opens(tmp_path):
    p = tmp_path / "old.db"
    con = sqlite3.connect(p)
    con.execute("create table custom_gestures (id integer primary key, name text, label text)")
    con.commit()
    con.close()
    db = DatabaseManager(str(p))
    assert db.get_all_training_records("static") == []
    db.close()
