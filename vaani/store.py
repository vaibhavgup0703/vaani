"""Milestone 1 stores each call as a JSON file you can open and read.
db/schema.sql is the target shape; a later milestone migrates this to Postgres."""
import json
from pathlib import Path

from .settings import settings
from .tenant import CallState


def save_call(state: CallState, base: Path | None = None) -> Path:
    folder = base or settings.calls_dir
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{state.call_id}.json"
    path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path
