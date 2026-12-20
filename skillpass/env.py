"""Secrets for entry points, from a `.env` file at the repository root.

An entry point calls `load_dotenv_from_repo_root()` first, so a person running
an experiment on their own machine can keep `HF_TOKEN` in `<root>/.env`
instead of exporting it. Nothing here runs on import: tests and library use
see the real environment.

Only values read at call time belong in the file, such as `HF_TOKEN`. Hub
settings that `huggingface_hub` freezes when it is
imported (`HF_HOME`, `HF_ENDPOINT`, `HF_HUB_OFFLINE` and the like) are read
before any entry point runs, so a `.env` that sets them changes nothing.
"""

from __future__ import annotations

from pathlib import Path

import dotenv

# Anchored to the repository from this file's location, never the working
# directory: skillpass/env.py -> the repository root is one level up. The
# same anchor as `SUITE_ROOT` in skillpass/eval/suite.py.
REPO_ROOT = Path(__file__).resolve().parents[1]

ENV_FILE = ".env"


def load_dotenv_from_repo_root(root: Path | None = None) -> bool:
    """Load `<root>/.env` into the environment, if the file exists; return whether it did.

    `root` defaults to the module's `REPO_ROOT`, looked up when the function
    is called so that a test can patch it. That root is found from the
    package's location, so it is the repository only in an editable install
    (what `uv sync` gives); from a built wheel no `.env` is found, as with
    `SUITE_ROOT`. A variable already in the environment wins, even when it
    is set to the empty string: the file never overrides one. A missing file
    is not an error. A malformed line is logged by its number only, never
    its contents.
    """
    path = (REPO_ROOT if root is None else root) / ENV_FILE
    if not path.is_file():
        return False
    dotenv.load_dotenv(path, override=False)
    return True
