"""Settings: every value you may want to change without editing code.

Each one can be set in a file named .env in the project folder (or as an environment
variable), with F1_ in front of its name. For example: F1_DATA_DIR=D:/f1-data
"""
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/f1platform/settings.py -> parents[2] is the project folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """The defaults work without any .env file. Only the database needs a password there."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_prefix="F1_", extra="ignore")

    data_dir: Path = PROJECT_ROOT / "data"      # bronze and silver live in here
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # PostgreSQL (the gold layer)
    db_host: str = "localhost"                  # localhost = this computer
    db_port: int = 5432                         # PostgreSQL's usual "door number"
    db_name: str = "f1"
    db_user: str = "f1_user"
    db_password: SecretStr | None = None        # never written in code, only in .env
    
    # Email (a message when the pipeline fails)
    email_address: str = ""                     # your Gmail address: from you, to you
    email_app_password: SecretStr | None = None  # made in your Google account, only in .env

    @field_validator("data_dir")
    @classmethod
    def start_from_project_folder(cls, value: Path) -> Path:
        """A short path like 'data2' means a folder inside the project."""
        return value if value.is_absolute() else PROJECT_ROOT / value


settings = Settings()
