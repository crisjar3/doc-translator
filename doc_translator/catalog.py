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
    available_models: tuple[str, ...] = ()


PROVIDER_CATALOG: dict[str, CloudProviderSpec] = {
    "deepseek": CloudProviderSpec(
        key="deepseek",
        label="DeepSeek",
        base_url="https://api.deepseek.com",
        default_model="deepseek-v4-pro",
        api_key_env="DEEPSEEK_API_KEY",
        notes="Natural prose, very cheap. Baseline cloud provider.",
        available_models=("deepseek-v4-pro", "deepseek-v4-flash", "deepseek-chat"),
    ),
    "glm": CloudProviderSpec(
        key="glm",
        label="GLM (Z.ai / Zhipu)",
        base_url="https://api.z.ai/api/paas/v4",
        default_model="glm-4.6",
        api_key_env="GLM_API_KEY",
        notes="Strong open-weight model (MIT). Use glm-4-flash for a free tier.",
        available_models=("glm-4.6", "glm-4-flash", "glm-4-plus"),
    ),
    "qwen": CloudProviderSpec(
        key="qwen",
        label="Qwen (Alibaba DashScope)",
        base_url="https://ws-7nqqixxir4uecxwj.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        default_model="qwen3.7-max",
        api_key_env="QWEN_API_KEY",
        notes="100+ languages (Apache 2.0). Use qwen-turbo for cheaper runs.",
        available_models=("qwen3.7-max", "qwen-turbo", "qwen-max", "qwen-mt-turbo"),
    ),
    "nvidia": CloudProviderSpec(
        key="nvidia",
        label="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        default_model="meta/llama-3.3-70b-instruct",
        api_key_env="NVIDIA_API_KEY",
        notes="Free credits on build.nvidia.com. Best for Spanish: deepseek-ai/deepseek-v4-pro.",
        available_models=(
            "meta/llama-3.3-70b-instruct",
            "deepseek-ai/deepseek-v4-pro",
            "qwen/qwen3-32b",
            "zhipuai/glm-4.7",
            "z-ai/glm-5.2",
        ),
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
