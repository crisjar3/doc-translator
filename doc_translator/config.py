from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .catalog import PROVIDER_CATALOG


APP_NAME = "doc-translator"


@dataclass(slots=True)
class AppConfig:
    deepseek_api_key: str = ""
    provider_mode: str = "deepseek"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-pro"
    # Unified per-provider stores keyed by catalog provider key (deepseek, glm, qwen, ...).
    api_keys: dict[str, str] = field(default_factory=dict)
    model_overrides: dict[str, str] = field(default_factory=dict)
    base_url_overrides: dict[str, str] = field(default_factory=dict)
    local_base_url: str = "http://localhost:11434/v1"
    local_model: str = "llama3.1"
    offline_model_dir: str = "models/nllb-200-distilled-600M-ct2"
    offline_tokenizer: str = "facebook/nllb-200-distilled-600M"
    source_language: str = "eng_Latn"
    offline_target_language: str = "spa_Latn"
    offline_device: str = "auto"
    offline_compute_type: str = "int8"
    target_language: str = "es"
    max_chars_per_batch: int = 6500
    max_segments_per_batch: int = 40
    cloud_concurrency: int = 2
    local_concurrency: int = 1
    shard_pages: int = 50
    enable_word_qa: bool = True
    max_batch_retries: int = 3
    retry_base_seconds: float = 2.0
    retry_max_seconds: float = 30.0
    retry_jitter_seconds: float = 0.5
    pdf_layout_mode: str = "reflow"

    @classmethod
    def from_env(cls) -> "AppConfig":
        cfg = cls()
        cfg.deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY", cfg.deepseek_api_key)
        cfg.provider_mode = os.environ.get("DOC_TRANSLATOR_PROVIDER", cfg.provider_mode)
        cfg.deepseek_model = os.environ.get("DOC_TRANSLATOR_MODEL", cfg.deepseek_model)
        cfg.local_base_url = os.environ.get("DOC_TRANSLATOR_LOCAL_BASE_URL", cfg.local_base_url)
        cfg.offline_model_dir = os.environ.get("DOC_TRANSLATOR_OFFLINE_MODEL_DIR", cfg.offline_model_dir)
        cfg.offline_tokenizer = os.environ.get("DOC_TRANSLATOR_OFFLINE_TOKENIZER", cfg.offline_tokenizer)
        cfg.source_language = os.environ.get("DOC_TRANSLATOR_SOURCE_LANGUAGE", cfg.source_language)
        cfg.offline_target_language = os.environ.get(
            "DOC_TRANSLATOR_OFFLINE_TARGET_LANGUAGE", cfg.offline_target_language
        )
        cfg.offline_device = os.environ.get("DOC_TRANSLATOR_OFFLINE_DEVICE", cfg.offline_device)
        cfg.offline_compute_type = os.environ.get("DOC_TRANSLATOR_OFFLINE_COMPUTE_TYPE", cfg.offline_compute_type)
        cfg.pdf_layout_mode = os.environ.get("DOC_TRANSLATOR_PDF_LAYOUT", cfg.pdf_layout_mode)
        if os.environ.get("DOC_TRANSLATOR_MAX_BATCH_RETRIES"):
            cfg.max_batch_retries = int(os.environ["DOC_TRANSLATOR_MAX_BATCH_RETRIES"])
        _apply_env_api_keys(cfg)
        return cfg


def _apply_env_api_keys(cfg: "AppConfig") -> None:
    """Pull per-provider API keys from the environment into the unified store."""
    for key, spec in PROVIDER_CATALOG.items():
        env_value = os.environ.get(spec.api_key_env)
        if env_value:
            cfg.api_keys[key] = env_value


def _migrate_legacy_fields(cfg: "AppConfig") -> None:
    """Fold legacy single-vendor DeepSeek fields into the unified stores."""
    if cfg.deepseek_api_key and not cfg.api_keys.get("deepseek"):
        cfg.api_keys["deepseek"] = cfg.deepseek_api_key
    if cfg.deepseek_model and not cfg.model_overrides.get("deepseek"):
        default_model = PROVIDER_CATALOG["deepseek"].default_model
        if cfg.deepseek_model != default_model:
            cfg.model_overrides["deepseek"] = cfg.deepseek_model


def config_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_NAME
    return Path.home() / ".config" / APP_NAME


def load_config(path: Path | None = None) -> AppConfig:
    cfg = AppConfig.from_env()
    path = path or config_dir() / "config.json"
    if not path.exists():
        _migrate_legacy_fields(cfg)
        return cfg
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in data.items():
        if not hasattr(cfg, key):
            continue
        # Merge dict stores instead of replacing so env-provided keys survive.
        if key in {"api_keys", "model_overrides", "base_url_overrides"} and isinstance(value, dict):
            getattr(cfg, key).update(value)
        else:
            setattr(cfg, key, value)
    _migrate_legacy_fields(cfg)
    # Environment always wins at runtime (matches historical DEEPSEEK_API_KEY behavior).
    _apply_env_api_keys(cfg)
    if os.environ.get("DEEPSEEK_API_KEY"):
        cfg.deepseek_api_key = os.environ["DEEPSEEK_API_KEY"]
    return cfg


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    path = path or config_dir() / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return path
