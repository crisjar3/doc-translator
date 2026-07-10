from __future__ import annotations

import json
from pathlib import Path
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .models import Segment, TranslationResult


class ProviderError(RuntimeError):
    retryable: bool

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class TranslatorProvider(Protocol):
    name: str
    model: str

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        ...


SYSTEM_PROMPT = """You are a professional document translator.
Translate from the source language into neutral Latin American Spanish.
Preserve numbers, URLs, citations, placeholders, product names, code, and proper nouns.
Return only valid JSON with this shape:
{"translations":[{"id":"segment id","text":"translated text"}]}
Do not add explanations."""


@dataclass(slots=True)
class OpenAICompatibleProvider:
    name: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: int = 90
    max_retries: int = 1

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        payload = self._payload(segments)
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                content = self._post_chat_completion(payload)
                return parse_translation_response(content, segments)
            except ProviderError as exc:
                last_error = exc
                if not exc.retryable:
                    raise
            except Exception as exc:  # pragma: no cover - defensive network boundary
                last_error = exc
        raise ProviderError(f"{self.name} failed after retries: {last_error}", retryable=True)

    def _payload(self, segments: list[Segment]) -> dict:
        user_payload = {
            "segments": [
                {
                    "id": segment.id,
                    "text": segment.text,
                    "context": segment.context,
                    "location": segment.location,
                }
                for segment in segments
            ]
        }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "stream": False,
            "temperature": 0.2,
        }

    def _post_chat_completion(self, payload: dict) -> str:
        if not self.api_key and self.name == "deepseek":
            raise ProviderError("DEEPSEEK_API_KEY is required for DeepSeek.", retryable=False)

        url = self.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {408, 409, 425, 429, 500, 502, 503, 504}
            raise ProviderError(f"{self.name} HTTP {exc.code}: {exc.reason}", retryable=retryable)
        except urllib.error.URLError as exc:
            raise ProviderError(f"{self.name} connection error: {exc.reason}", retryable=True)

        parsed = json.loads(raw)
        try:
            return parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name} returned an unexpected response shape.", retryable=True) from exc


class DeepSeekProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4-pro",
        base_url: str = "https://api.deepseek.com",
    ):
        super().__init__(name="deepseek", base_url=base_url, api_key=api_key, model=model)


class LocalOpenAIProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.1",
        api_key: str = "local",
    ):
        super().__init__(name="local", base_url=base_url, api_key=api_key, model=model, timeout_seconds=120)


class OfflineNllbProvider:
    name = "offline_mt"

    def __init__(
        self,
        model_dir: str | Path = "models/nllb-200-distilled-600M-ct2",
        tokenizer_name: str = "facebook/nllb-200-distilled-600M",
        source_language: str = "eng_Latn",
        target_language: str = "spa_Latn",
        device: str = "auto",
        compute_type: str = "int8",
    ):
        self.model_dir = Path(model_dir)
        self.tokenizer_name = tokenizer_name
        self.source_language = source_language
        self.target_language = target_language
        self.device = device
        self.compute_type = compute_type
        self.model = (
            f"nllb-ct2:{self.model_dir.resolve()}:{self.tokenizer_name}:"
            f"{self.source_language}->{self.target_language}:{self.device}:{self.compute_type}"
        )
        self._translator = None
        self._tokenizer = None
        self._actual_device = None

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        if not segments:
            return []

        translator = self._get_translator()
        tokenizer = self._get_tokenizer()
        tokenized_sources = [
            tokenizer.convert_ids_to_tokens(tokenizer.encode(segment.text))
            for segment in segments
        ]
        target_prefix = [[self.target_language] for _ in segments]
        try:
            results = translator.translate_batch(tokenized_sources, target_prefix=target_prefix)
        except RuntimeError as exc:
            if self._can_retry_on_cpu(exc):
                self._translator = None
                self.device = "cpu"
                translator = self._get_translator()
                results = translator.translate_batch(tokenized_sources, target_prefix=target_prefix)
            else:
                raise

        translations: list[TranslationResult] = []
        for segment, result in zip(segments, results):
            tokens = result.hypotheses[0]
            if tokens and tokens[0] == self.target_language:
                tokens = tokens[1:]
            translated = tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True)
            translated = translated.strip()
            if not translated:
                translated = segment.text
            translations.append(TranslationResult(segment_id=segment.id, translated_text=translated))
        return translations

    def _get_translator(self):
        if self._translator is not None:
            return self._translator
        if not self.model_dir.exists():
            raise ProviderError(
                f"Offline model directory does not exist: {self.model_dir}. "
                "Run scripts/download_offline_model.ps1 first.",
                retryable=False,
            )
        try:
            import ctranslate2  # type: ignore
        except ImportError as exc:
            raise ProviderError(
                "ctranslate2 is not installed. Install offline dependencies first.",
                retryable=False,
            ) from exc

        device_candidates = self._device_candidates()
        last_error: Exception | None = None
        for device in device_candidates:
            try:
                self._translator = ctranslate2.Translator(
                    str(self.model_dir),
                    device=device,
                    compute_type=self.compute_type,
                )
                self._actual_device = device
                return self._translator
            except Exception as exc:  # pragma: no cover - hardware dependent
                last_error = exc
        raise ProviderError(f"Could not load offline NLLB model: {last_error}", retryable=False)

    def _get_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        try:
            from transformers import AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ProviderError(
                "transformers and sentencepiece are required for offline NLLB translation.",
                retryable=False,
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(
            self._tokenizer_source(),
            src_lang=self.source_language,
            fix_mistral_regex=True,
        )
        return self._tokenizer

    def _device_candidates(self) -> list[str]:
        if self.device == "auto":
            return ["cuda", "cpu"]
        if self.device == "cuda":
            return ["cuda", "cpu"]
        return [self.device]

    def _can_retry_on_cpu(self, exc: RuntimeError) -> bool:
        message = str(exc).lower()
        return self._actual_device == "cuda" and any(
            marker in message for marker in ["cuda", "cublas", "cudnn", "library"]
        )

    def _tokenizer_source(self) -> str:
        explicit = Path(self.tokenizer_name)
        if explicit.exists():
            return str(explicit)
        local_tokenizer_config = self.model_dir / "tokenizer_config.json"
        if self.tokenizer_name == "facebook/nllb-200-distilled-600M" and local_tokenizer_config.exists():
            return str(self.model_dir)
        return self.tokenizer_name


@dataclass(slots=True)
class FakeProvider:
    prefix: str = "ES: "
    name: str = "fake"
    model: str = "fake-model"

    def translate_segments(self, segments: list[Segment]) -> list[TranslationResult]:
        return [
            TranslationResult(segment_id=segment.id, translated_text=f"{self.prefix}{segment.text}")
            for segment in segments
        ]


def parse_translation_response(content: str, segments: list[Segment]) -> list[TranslationResult]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end < start:
            raise ProviderError("Provider did not return JSON.", retryable=True)
        try:
            data = json.loads(content[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ProviderError("Provider returned invalid JSON.", retryable=True) from exc

    translations = data.get("translations")
    if not isinstance(translations, list):
        raise ProviderError("Provider JSON is missing translations list.", retryable=True)

    expected = {segment.id for segment in segments}
    results: list[TranslationResult] = []
    seen: set[str] = set()
    for item in translations:
        if not isinstance(item, dict):
            continue
        segment_id = str(item.get("id", ""))
        text = item.get("text")
        if segment_id in expected and isinstance(text, str):
            seen.add(segment_id)
            results.append(TranslationResult(segment_id=segment_id, translated_text=text))

    missing = expected - seen
    if missing:
        raise ProviderError(f"Provider response missing {len(missing)} segment(s).", retryable=True)
    return results
