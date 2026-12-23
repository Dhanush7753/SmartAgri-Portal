"""Environment configuration for the local SmartAgri API."""
from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


def directory_from_env(name: str, default: Path) -> Path:
    configured = os.getenv(name)
    path = Path(configured).expanduser() if configured else default
    return path if path.is_absolute() else PROJECT_ROOT / path

MODEL_DIR = directory_from_env("SMARTAGRI_MODEL_DIR", PROJECT_ROOT / "backend" / "models")
RAW_DIR = directory_from_env("SMARTAGRI_RAW_DIR", PROJECT_ROOT / "data" / "raw")
CORS_ORIGINS = [
    value.strip() for value in os.getenv(
        "SMARTAGRI_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",") if value.strip()
]
