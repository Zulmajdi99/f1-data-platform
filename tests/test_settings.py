"""Tests for the settings. _env_file=None makes them ignore a real .env file."""
import pytest
from pydantic import ValidationError

from f1platform.settings import PROJECT_ROOT, Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ("F1_DATA_DIR", "F1_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_work_without_any_file():
    settings = Settings(_env_file=None)
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.log_level == "INFO"


def test_env_file_changes_the_values(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("F1_DATA_DIR=other_data\nF1_LOG_LEVEL=WARNING\n", encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.data_dir == PROJECT_ROOT / "other_data"
    assert settings.log_level == "WARNING"


def test_a_typing_mistake_is_refused(monkeypatch):
    monkeypatch.setenv("F1_LOG_LEVEL", "LOUD")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
