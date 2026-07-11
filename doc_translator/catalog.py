"""Catalog of cloud translation providers.

Every entry here is served over an OpenAI-compatible ``/chat/completions``
endpoint, so a single runtime provider (``OpenAICompatibleProvider``) can serve
all of them. Adding a new model is a matter of adding a row to
``PROVIDER_CATALOG`` — no new class is required.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CloudProviderSpec:
    key: str
    label: str
    base_url: str
    default_model: str
    api_key_env: str
    notes: str = ""


PROVIDER_CATALOG: dict[str, CloudProviderSpec] = {
    "deepseek": CloudProviderSpec(
        key="deepseek",
        label="DeepSeek",
        base_url="https://api.deepseek.com",
        default_model="deepseek-v4-pro",
        api_key_env="DEEPSEEK_API_KEY",
        notes="Natural prose, very cheap. Baseline cloud provider.",
    ),
    "glm": CloudProviderSpec(
        key="glm",
        label="GLM (Z.ai / Zhipu)",
        base_url="https://api.z.ai/api/paas/v4",
        default_model="glm-4.6",
        api_key_env="GLM_API_KEY",
        notes="Strong open-weight model (MIT). Use glm-4-flash for a free tier.",
    ),
    "qwen": CloudProviderSpec(
        key="qwen",
        label="Qwen (Alibaba DashScope)",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-plus",
        api_key_env="QWEN_API_KEY",
        notes="100+ languages (Apache 2.0). Use qwen-turbo for cheaper runs.",
    ),
}

# Non-catalog modes handled directly by the provider factory.
SPECIAL_PROVIDER_MODES = ("local", "offline_mt", "auto", "fake")


def catalog_keys() -> list[str]:
    return list(PROVIDER_CATALOG)


def all_provider_modes() -> list[str]:
    return catalog_keys() + list(SPECIAL_PROVIDER_MODES)


def is_catalog_provider(mode: str) -> bool:
    return mode.lower() in PROVIDER_CATALOG


def get_spec(mode: str) -> CloudProviderSpec | None:
    return PROVIDER_CATALOG.get(mode.lower())
