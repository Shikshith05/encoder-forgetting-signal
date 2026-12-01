"""Persist anonymous randomized assignments and decisions server-side."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import secrets
import sqlite3
import time

from experiments.diagnostic_decisions.policy import FAMILIES, candidate_ids

TARGET = 180


@dataclass(frozen=True)
class Participant:
    code: str
    pair: int
    arm: str
    playlist: int


class Study:
    def __init__(self, bank_path, store_path, mode):
        if mode not in ("dry-run", "confirmatory"):
            raise ValueError("Unknown study mode.")
        raw = Path(bank_path).read_bytes()
        self.bank = json.loads(raw)
        self.digest = sha256(raw).hexdigest()
        self.store_path = Path(store_path)
        self.mode = mode
        if self.bank["version"] != 1 or len(self.bank["playlists"]) != 15:
            raise ValueError("Invalid frozen case bank.")
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assignments (
                    pairing INTEGER PRIMARY KEY, first_arm TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS participants (
                    code TEXT PRIMARY KEY, pairing INTEGER NOT NULL, arm TEXT NOT NULL,
                    playlist INTEGER NOT NULL, UNIQUE (pairing, arm)
                );
                CREATE TABLE IF NOT EXISTS trials (
                    code TEXT NOT NULL, position INTEGER NOT NULL, case_id TEXT NOT NULL,
                    started REAL NOT NULL, family TEXT, action TEXT, elapsed REAL,
                    PRIMARY KEY (code, position), FOREIGN KEY (code) REFERENCES participants(code)
                );
            """)
            conn.execute("BEGIN IMMEDIATE")
            stored = dict(conn.execute("SELECT key,value FROM metadata"))
            target = {"bank_sha256": self.digest, "mode": mode}
            if stored and stored != target:
                raise ValueError("The database is tied to a different case bank or study mode.")
            if not stored:
                conn.executemany("INSERT INTO metadata VALUES (?, ?)", target.items())

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.store_path, timeout=20)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def enroll(self):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            count = conn.execute("SELECT COUNT(*) FROM participants").fetchone()[0]
            if self.mode == "confirmatory" and count >= TARGET:
                raise ValueError("The locked enrollment target has been reached.")
            pair, slot = divmod(count, 2)
            if not slot:
                first = secrets.choice(("metrics", "diagnostic"))
                conn.execute("INSERT INTO assignments VALUES (?,?)", (pair, first))
            else:
                first = conn.execute("SELECT first_arm FROM assignments WHERE pairing=?", (pair,)).fetchone()[0]
            arm = first if slot == 0 else ("metrics" if first == "diagnostic" else "diagnostic")
            code = secrets.token_hex(16)
            playlist = pair % len(self.bank["playlists"])
            conn.execute("INSERT INTO participants VALUES (?,?,?,?)", (code, pair, arm, playlist))
        return Participant(code, pair, arm, playlist)

    def resume(self, code):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM participants WHERE code=?", (code.strip().lower(),)).fetchone()
        if not row:
            raise ValueError("No session with that code.")
        return Participant(row["code"], row["pairing"], row["arm"], row["playlist"])

    def next_trial(self, person):
        playlist = self.bank["playlists"][person.playlist]
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            pos = conn.execute("SELECT COUNT(*) FROM trials WHERE code=? AND action IS NOT NULL",
                               (person.code,)).fetchone()[0]
            if pos == len(playlist):
                return None
            case = playlist[pos]
            conn.execute("INSERT OR IGNORE INTO trials (code,position,case_id,started) VALUES (?,?,?,?)",
                         (person.code, pos, case, time.time()))
            row = conn.execute("SELECT family FROM trials WHERE code=? AND position=?", (person.code, pos)).fetchone()
        return pos, case, row["family"]

    def set_family(self, person, pos, family):
        if family not in FAMILIES:
            raise ValueError("Choose one of the displayed families.")
        with self.connect() as conn:
            applied = conn.execute("UPDATE trials SET family=? WHERE code=? AND position=? AND family IS NULL",
                                   (family, person.code, pos)).rowcount
        if not applied:
            raise ValueError("A family was already recorded for this decision. Reload to resume.")

    def submit(self, person, pos, action):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT family,started,action FROM trials WHERE code=? AND position=?",
                               (person.code, pos)).fetchone()
            if row is None or row["action"] is not None or not row["family"] or action not in candidate_ids(row["family"]):
                raise ValueError("That action is unavailable for the selected family or already recorded.")
            elapsed = max(0., time.time() - row["started"])
            conn.execute("UPDATE trials SET action=?,elapsed=? WHERE code=? AND position=?",
                         (action, elapsed, person.code, pos))
