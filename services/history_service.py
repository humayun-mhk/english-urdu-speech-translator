from __future__ import annotations

import sqlite3
from pathlib import Path

from config import DB_PATH


class HistoryService:
    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._initialize()

    def _connect(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS translation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    input_audio_path TEXT NOT NULL,
                    detected_language TEXT,
                    language_probability REAL,
                    source_language TEXT,
                    target_language TEXT,
                    original_text TEXT,
                    translated_text TEXT,
                    translated_audio_path TEXT,
                    asr_model TEXT,
                    translation_model TEXT,
                    tts_model TEXT,
                    processing_time REAL,
                    status TEXT NOT NULL,
                    error_message TEXT
                )
            """)

    def save(self, record: dict) -> int:
        columns = ", ".join(record)
        placeholders = ", ".join("?" for _ in record)
        with self._connect() as db:
            cursor = db.execute(
                f"INSERT INTO translation_history ({columns}) VALUES ({placeholders})",
                tuple(record.values()),
            )
            return int(cursor.lastrowid)

    def list(self, search: str = "", limit: int = 100) -> list[dict]:
        query = "SELECT * FROM translation_history"
        params: list = []
        if search.strip():
            query += " WHERE original_text LIKE ? OR translated_text LIKE ?"
            term = f"%{search.strip()}%"
            params.extend((term, term))
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as db:
            return [dict(row) for row in db.execute(query, params).fetchall()]

    def delete(self, record_id: int) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM translation_history WHERE id = ?", (record_id,))

