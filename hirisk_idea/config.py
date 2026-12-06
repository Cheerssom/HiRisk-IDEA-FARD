"""Configuration and verbal probability scale definitions for HiRisk-IDEA."""

import os
from pathlib import Path
from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
ENV_PATH = PACKAGE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://developer.amd.com.cn/radeon/api/v1").rstrip("/")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen4-35B-A3B")

CACHE_DIR: Path = PACKAGE_DIR / "cache"
DATASET_CACHE_DIR: Path = CACHE_DIR / "datasets"
CACHE_DB_PATH: Path = CACHE_DIR / "llm_cache.sqlite"
OUTPUT_DIR: Path = PACKAGE_DIR / "outputs"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VERBAL_SCALE: list[str] = [
    "Very Unlikely",
    "Unlikely",
    "Slightly Unlikely",
    "Uncertain",
    "Slightly Likely",
    "Likely",
    "Very Likely",
]

VERBAL_PRIOR_CENTERS: list[float] = [0.08, 0.22, 0.36, 0.50, 0.64, 0.78, 0.92]
