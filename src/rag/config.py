"""
config.py — Centralized configuration loader and path manager.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class PathsConfig:
    pdf_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "pdf")
    extracted_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "extracted")
    images_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "images")
    formulas_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "formulas")
    captions: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "captions.json")
    chunks: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chunks.jsonl")
    parents: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "parents.json")
    chroma: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chroma_v2")

    @classmethod
    def from_dict(cls, data: Dict[str, Any], root: Path) -> "PathsConfig":
        return cls(
            pdf_dir=root / data.get("pdf_dir", "data/pdf"),
            extracted_dir=root / data.get("extracted_dir", "data/extracted"),
            images_dir=root / data.get("images_dir", "data/images"),
            formulas_dir=root / data.get("formulas_dir", "data/formulas"),
            captions=root / data.get("captions", "data/captions.json"),
            chunks=root / data.get("chunks", "data/chunks.jsonl"),
            parents=root / data.get("parents", "data/parents.json"),
            chroma=root / data.get("chroma", "data/chroma_v2"),
        )


@dataclass
class Config:
    raw: Dict[str, Any]
    root: Path = PROJECT_ROOT
    paths: PathsConfig = field(default_factory=PathsConfig)

    def __post_init__(self):
        if "PATHS" in self.raw:
            self.paths = PathsConfig.from_dict(self.raw["PATHS"], self.root)

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def __contains__(self, key: str) -> bool:
        return key in self.raw


def load_config(config_path: Optional[str | Path] = None) -> Config:
    """Load configuration from config.yaml relative to project root."""
    if config_path is None:
        p = PROJECT_ROOT / "config.yaml"
    else:
        p = Path(config_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p

    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found at: {p}")

    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return Config(raw=raw, root=PROJECT_ROOT)
