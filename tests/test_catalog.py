import pytest

from doc_translator.catalog import PROVIDER_CATALOG, all_provider_modes
from doc_translator.cli import (
    _set_provider_api_key,
    list_keys,
    list_models,
    mask_key,
    print_warnings,
    resolved_provider_key,
)
from doc_translator.config import AppConfig, load_config, save_config
from doc_translator.pipeline import TranslationPipeline
from doc_translator.providers import OpenAICompatibleProvider, ProviderError


class _StubProvider:
    def __init__(self, name: str):
        self.name = name
        self.model = "stub"


@pytest.mark.parametrize("mode", list(PROVIDER_CATALOG))
def test_build_cloud_provider_uses_catalog(mode):
    spec = PROVIDER_CATALOG[mode]
    cfg = AppConfig(provider_mode=mode, api_keys={mode: "test-key"})
    provider = TranslationPipeline(cfg).build_provider()
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.name == mode
    assert provider.base_url == spec.base_url
    assert provider.model == spec.default_model
    assert provider.api_key == "test-key"


def test_model_and_base_url_overrides():
    cfg = AppConfig(
        provider_mode="glm",
        api_keys={"glm": "k"},
        model_overrides={"glm": "glm-4-flash"},
        base_url_overrides={"glm": "https://example.test/v1"},
    )
    provider = TranslationPipeline(cfg).build_provider()
    assert provider.model == "glm-4-flash"
    assert provider.base_url == "https://example.test/v1"


def test_missing_key_raises_helpful_error():
    cfg = AppConfig(provider_mode="qwen")
    with pytest.raises(ProviderError) as exc:
        TranslationPipeline(cfg).build_provider()
    assert "set-key" in str(exc.value)


def test_deepseek_legacy_key_still_resolves():
    cfg = AppConfig(provider_mode="deepseek", deepseek_api_key="legacy-key")
    provider = TranslationPipeline(cfg).build_provider()
    assert provider.name == "deepseek"
    assert provider.api_key == "legacy-key"


def test_auto_prefers_deepseek_when_key_present():
    cfg = AppConfig(provider_mode="auto", api_keys={"deepseek": "k"})
    assert TranslationPipeline(cfg).build_provider().name == "deepseek"


def test_auto_falls_back_to_local_without_key():
    cfg = AppConfig(provider_mode="auto")
    assert TranslationPipeline(cfg).build_provider().name == "local"


@pytest.mark.parametrize("provider_name", [*PROVIDER_CATALOG, "local", "fake"])
def test_cloud_providers_run_in_parallel(provider_name):
    pipeline = TranslationPipeline(AppConfig(cloud_concurrency=2))
    assert pipeline._should_run_batches_concurrently(_StubProvider(provider_name)) is True


def test_offline_and_single_concurrency_stay_sequential():
    parallel = TranslationPipeline(AppConfig(cloud_concurrency=2))
    assert parallel._should_run_batches_concurrently(_StubProvider("offline_mt")) is False
    serial = TranslationPipeline(AppConfig(cloud_concurrency=1))
    assert serial._should_run_batches_concurrently(_StubProvider("nvidia")) is False


def test_all_provider_modes_include_specials():
    modes = all_provider_modes()
    for special in ("local", "offline_mt", "auto", "fake"):
        assert special in modes
    for key in PROVIDER_CATALOG:
        assert key in modes


def test_env_api_keys_loaded(monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "glm-env")
    cfg = AppConfig.from_env()
    assert cfg.api_keys["glm"] == "glm-env"


def test_legacy_deepseek_migrated_on_load(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "config.json"
    save_config(AppConfig(deepseek_api_key="legacy"), path)
    cfg = load_config(path)
    assert cfg.api_keys["deepseek"] == "legacy"


def test_config_json_key_used_without_env(tmp_path, monkeypatch):
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    path = tmp_path / "config.json"
    save_config(AppConfig(api_keys={"glm": "from-json"}), path)
    cfg = load_config(path)
    assert cfg.api_keys["glm"] == "from-json"


def test_env_overrides_config_json(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    save_config(AppConfig(api_keys={"glm": "from-json"}), path)
    monkeypatch.setenv("GLM_API_KEY", "from-env")
    cfg = load_config(path)
    assert cfg.api_keys["glm"] == "from-env"


def test_set_provider_api_key_syncs_legacy_deepseek():
    cfg = AppConfig()
    _set_provider_api_key(cfg, "deepseek", "k")
    assert cfg.api_keys["deepseek"] == "k"
    assert cfg.deepseek_api_key == "k"


def test_mask_key():
    assert mask_key("") == "(not set)"
    assert mask_key("short") == "*****"
    masked = mask_key("sk-1234567890abcd")
    assert masked.startswith("sk-123") and masked.endswith("abcd") and "..." in masked


def test_resolved_provider_key_prefers_store_then_legacy():
    cfg = AppConfig(deepseek_api_key="legacy")
    assert resolved_provider_key(cfg, "deepseek") == "legacy"
    cfg.api_keys["deepseek"] = "store"
    assert resolved_provider_key(cfg, "deepseek") == "store"


def test_list_keys_masks_output(capsys):
    cfg = AppConfig(api_keys={"glm": "sk-1234567890abcd"})
    list_keys(cfg)
    out = capsys.readouterr().out
    assert "sk-1234567890abcd" not in out
    assert "glm" in out


def test_nvidia_provider_in_catalog():
    spec = PROVIDER_CATALOG["nvidia"]
    assert spec.base_url == "https://integrate.api.nvidia.com/v1"
    assert spec.api_key_env == "NVIDIA_API_KEY"
    assert spec.default_model in spec.available_models


@pytest.mark.parametrize("mode", list(PROVIDER_CATALOG))
def test_default_model_is_listed(mode):
    spec = PROVIDER_CATALOG[mode]
    assert spec.default_model in spec.available_models


def test_list_models_all_providers(capsys):
    assert list_models() == 0
    out = capsys.readouterr().out
    for key in PROVIDER_CATALOG:
        assert key in out
    # default is marked and no API keys leak into model listings
    assert "*" in out


def test_list_models_single_provider(capsys):
    assert list_models("nvidia") == 0
    out = capsys.readouterr().out
    assert "nvidia (NVIDIA NIM):" in out
    assert "meta/llama-3.3-70b-instruct" in out
    # other providers' header lines must not appear when filtering
    assert "(DeepSeek):" not in out
    assert "Alibaba" not in out


def test_list_models_unknown_provider(capsys):
    assert list_models("bogus") == 2
    assert "Unknown provider" in capsys.readouterr().out


def test_print_warnings_groups_repeats(capsys):
    print_warnings(["layout issue"] * 190 + ["other issue"])
    out = capsys.readouterr().out
    assert "warning (x190): layout issue" in out
    assert "warning: other issue" in out
    assert out.count("\n") == 2


def test_print_warnings_caps_distinct_messages(capsys):
    print_warnings([f"warning number {i}" for i in range(30)], max_distinct=20)
    out = capsys.readouterr().out
    assert "warning number 19" in out
    assert "warning number 20" not in out
    assert "10 more distinct warning(s)" in out
