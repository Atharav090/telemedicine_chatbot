import sqlite3
import hashlib
from pathlib import Path
from typing import Optional, Tuple


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def init_db(db_path: str):
    p = Path(db_path)
    conn = sqlite3.connect(str(p))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def register_user(db_path: str, email: str, password: str, name: str) -> Tuple[bool, str]:
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("INSERT INTO users (email, name, password_hash) VALUES (?, ?, ?)",
                    (email, name, _hash_password(password)))
        conn.commit()
        conn.close()
        return True, "Registered"
    except sqlite3.IntegrityError:
        return False, "Email already registered"
    except Exception as e:
        return False, str(e)


def authenticate_user(db_path: str, email: str, password: str) -> Tuple[bool, Optional[str]]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name, password_hash FROM users WHERE email=?", (email,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return False, None
    name, pw_hash = row
    if pw_hash == _hash_password(password):
        return True, name
    return False, None


def get_user_initial(name: str) -> str:
    if not name:
        return "U"
    return name.strip()[0].upper()