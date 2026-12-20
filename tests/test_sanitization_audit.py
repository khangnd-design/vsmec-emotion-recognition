"""Automated leak-audit gate ensuring zero local paths, secrets, or corrupt notebooks."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LOCAL_PATH_PATTERNS = [
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\k5\\", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Program Files\\", re.IGNORECASE),
]

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]

TEXT_EXTENSIONS = {".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".ipynb", ".csv", ".example"}
IGNORED_DIRS = {".git", ".pytest_cache", "__pycache__", "output", "wandb", ".venv", "venv"}


def _iter_repo_text_files():
    for path in REPO_ROOT.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
            yield path


def test_no_local_paths_or_hardcoded_secrets() -> None:
    violations: list[str] = []
    self_path = Path(__file__).resolve()
    for path in _iter_repo_text_files():
        if path.resolve() == self_path:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT)
        for pat in LOCAL_PATH_PATTERNS:
            if pat.search(content):
                violations.append(f"Local path leaked in {rel}: {pat.pattern}")
        for pat in SECRET_PATTERNS:
            if pat.search(content):
                violations.append(f"Potential secret in {rel}: {pat.pattern}")
    assert not violations, "\n".join(violations)


def test_all_notebooks_are_valid_json() -> None:
    nb_files = list((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_files) == 4
    for nb_path in nb_files:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert "cells" in data and len(data["cells"]) > 0
