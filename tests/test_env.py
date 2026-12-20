"""The `.env` loader: what it reads, what it never overrides, and that import reads nothing.

Every test points the loader at a temporary root, never the repository's, so
a developer's real `.env` is never read. A variable the loader may set is
registered with `monkeypatch` first, so it is removed again after the test.
No test opens a network connection or loads a model.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import dotenv
import pytest

import skillpass
import skillpass.env
import skillpass.models
from skillpass.env import load_dotenv_from_repo_root
from skillpass.models import hf

NAME = "SKILLPASS_TEST_ENV_VALUE"
TOKEN_NAMES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def unset(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Remove `names` from the environment and restore their originals after the test.

    `monkeypatch.delenv` records nothing for a name that is absent, so a value
    the loader then sets would outlive the test. Setting it first makes
    `monkeypatch` remember the original state, absent included.
    """
    for name in names:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)


def root_with_env(tmp_path: Path, text: str) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    (root / ".env").write_text(text)
    return root


# loading


def test_a_variable_in_the_file_appears_in_the_environment(tmp_path, monkeypatch) -> None:
    unset(monkeypatch, NAME)
    assert load_dotenv_from_repo_root(root_with_env(tmp_path, f"{NAME}=from-file\n"))
    assert os.environ[NAME] == "from-file"


def test_an_existing_variable_is_not_overridden(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(NAME, "from-environment")
    load_dotenv_from_repo_root(root_with_env(tmp_path, f"{NAME}=from-file\n"))
    assert os.environ[NAME] == "from-environment"


def test_a_variable_set_to_the_empty_string_still_wins(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(NAME, "")
    load_dotenv_from_repo_root(root_with_env(tmp_path, f"{NAME}=from-file\n"))
    assert os.environ[NAME] == ""


def test_a_root_without_the_file_returns_cleanly(tmp_path, monkeypatch) -> None:
    before = dict(os.environ)
    assert load_dotenv_from_repo_root(tmp_path) is False
    assert dict(os.environ) == before


def test_a_malformed_line_is_logged_by_number_never_by_contents(
    tmp_path, monkeypatch, caplog
) -> None:
    sentinel = "hf_SENTINEL_must_not_be_logged"
    unset(monkeypatch, "SKILLPASS_TEST_BEFORE", "SKILLPASS_TEST_AFTER", "HF_TOKEN")
    # Line 2 is an unterminated quote, which the parser rejects.
    text = f'SKILLPASS_TEST_BEFORE=1\nHF_TOKEN="{sentinel}\nSKILLPASS_TEST_AFTER=3\n'
    with caplog.at_level("DEBUG"):
        assert load_dotenv_from_repo_root(root_with_env(tmp_path, text))
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "line 2" in warnings[0]
    assert sentinel not in caplog.text
    assert all(sentinel not in r.getMessage() for r in caplog.records)
    assert "HF_TOKEN" not in os.environ
    assert os.environ["SKILLPASS_TEST_BEFORE"] == "1"
    assert os.environ["SKILLPASS_TEST_AFTER"] == "3"


def test_the_default_root_is_read_when_called_so_a_patch_takes_effect(
    tmp_path, monkeypatch
) -> None:
    unset(monkeypatch, NAME)
    monkeypatch.setattr(skillpass.env, "REPO_ROOT", root_with_env(tmp_path, f"{NAME}=patched\n"))
    assert load_dotenv_from_repo_root()
    assert os.environ[NAME] == "patched"


def test_the_default_root_is_the_repository() -> None:
    assert skillpass.env.REPO_ROOT == Path(__file__).resolve().parents[1]


# importing reads nothing


def test_importing_the_modules_does_not_read_the_file(monkeypatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: calls.append((a, k)))
    # Fresh imports, undone afterwards: the original modules go back into
    # sys.modules and onto their packages, so no other test sees new classes.
    monkeypatch.setattr(skillpass, "env", skillpass.env)
    monkeypatch.setattr(skillpass.models, "hf", sys.modules["skillpass.models.hf"])
    monkeypatch.delitem(sys.modules, "skillpass.env")
    monkeypatch.delitem(sys.modules, "skillpass.models.hf")
    before = dict(os.environ)
    importlib.import_module("skillpass.env")
    importlib.import_module("skillpass.models.hf")
    assert calls == []
    assert dict(os.environ) == before


# the token the readers send


def token_seen(token_root: Path) -> str | None:
    """Load `.env` from `token_root` and return the token a reader would hand to the Hub."""
    load_dotenv_from_repo_root(token_root)
    return hf._token()


def test_a_token_only_in_the_file_reaches_the_readers(tmp_path, monkeypatch) -> None:
    unset(monkeypatch, *TOKEN_NAMES)
    root = root_with_env(tmp_path, "HF_TOKEN=hf_from_file\n")
    assert token_seen(root) == "hf_from_file"


def test_a_token_in_both_places_gives_the_environment_s(tmp_path, monkeypatch) -> None:
    unset(monkeypatch, "HUGGING_FACE_HUB_TOKEN")
    monkeypatch.setenv("HF_TOKEN", "hf_from_environment")
    root = root_with_env(tmp_path, "HF_TOKEN=hf_from_file\n")
    assert token_seen(root) == "hf_from_environment"


def test_no_token_anywhere_gives_none(tmp_path, monkeypatch) -> None:
    unset(monkeypatch, *TOKEN_NAMES)
    assert token_seen(tmp_path) is None


def test_an_empty_token_counts_as_none(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    assert hf._token() is None
