"""
test_config.py — Validate configuration loading and path resolution.
"""

from src.rag.config import Config, load_config


def test_load_config():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert "PATHS" in cfg
    assert "PDF" in cfg
    assert "EMBEDDING_MODEL" in cfg
    assert cfg.paths.pdf_dir.is_absolute()
    assert cfg.paths.extracted_dir.is_absolute()
    assert cfg.paths.chroma.is_absolute()
    print("[PASS] test_load_config passed.")


if __name__ == "__main__":
    test_load_config()
