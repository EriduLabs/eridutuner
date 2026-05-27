import sqlite3
import os
import json
import uuid
from typing import Dict, List, Any

DB_PATH = os.path.join(os.getcwd(), "data", "eridutuner.db")

def _get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_db():
    conn = _get_connection()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            filename TEXT,
            row_count INTEGER,
            path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            base_model TEXT,
            status TEXT,
            dataset_id TEXT,
            epochs INTEGER,
            learning_rate REAL,
            rank INTEGER,
            threads INTEGER,
            progress REAL DEFAULT 0,
            meta_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

class Database:
    @staticmethod
    def add_dataset(filename: str, row_count: int, path: str) -> str:
        ds_id = str(uuid.uuid4())
        conn = _get_connection()
        conn.execute("INSERT INTO datasets (id, filename, row_count, path) VALUES (?, ?, ?, ?)",
                     (ds_id, filename, row_count, path))
        conn.commit()
        conn.close()
        return ds_id

    @staticmethod
    def create_job(base_model: str, dataset_id: str, epochs: int, lr: float, rank: int, threads: int) -> str:
        job_id = str(uuid.uuid4())
        conn = _get_connection()
        conn.execute('''
            INSERT INTO jobs (id, base_model, status, dataset_id, epochs, learning_rate, rank, threads, meta_json)
            VALUES (?, ?, 'QUEUED', ?, ?, ?, ?, ?, '{}')
        ''', (job_id, base_model, dataset_id, epochs, lr, rank, threads))
        conn.commit()
        conn.close()
        return job_id

    @staticmethod
    def get_job(job_id: str) -> Dict[str, Any]:
        conn = _get_connection()
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        conn.close()
        if row:
            d = dict(row)
            # Try to read status from local JSON file if running
            status_path = os.path.join(os.getcwd(), "data", "jobs", job_id, "status.json")
            if os.path.exists(status_path):
                try:
                    with open(status_path, 'r') as f:
                        live_status = json.load(f)
                        d['status'] = live_status.get('status', d['status'])
                        d['meta_json'] = json.dumps(live_status.get('meta', {}))
                except Exception:
                    pass
            return d
        return None

    @staticmethod
    def list_jobs() -> List[Dict[str, Any]]:
        conn = _get_connection()
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
        conn.close()
        
        results = []
        for row in rows:
            d = dict(row)
            # Fetch live status
            status_path = os.path.join(os.getcwd(), "data", "jobs", d['id'], "status.json")
            if os.path.exists(status_path):
                try:
                    with open(status_path, 'r') as f:
                        live_status = json.load(f)
                        d['status'] = live_status.get('status', d['status'])
                        d['meta_json'] = json.dumps(live_status.get('meta', {}))
                except Exception:
                    pass
            results.append(d)
        return results

    @staticmethod
    def get_dataset(dataset_id: str) -> Dict[str, Any]:
        conn = _get_connection()
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        conn.close()
        return dict(row) if row else None
        
initialize_db()
